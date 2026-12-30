#!/usr/bin/env python3
"""Experimento 5 — Prova Definitiva do Híbrido BitNet b1.58 + BTc 1.5-SSM (8 camadas com RoPE):
  Parte A: MQAR (Multi-Query Associative Recall / Needle-in-a-Haystack)
           Recuperação exata de 12 pares (chave -> valor) separados por ruído em 192 tokens.
  Parte B: Language Modeling com Tokenizador BPE Subword real (SmolLM2 BPE em cache).

Compara 4 arquiteturas (8 camadas, dim=128, heads=4, RoPE nas camadas de atenção):
  1. FP32 Transformer (8x Attn)                     -> 0% economia KV
  2. BitNet b1.58 puro (8x Attn)                    -> 0% economia KV
  3. BitNet + BTc 1.5-SSM 3:1 (6x BTc1.5 + 2x Attn) -> -75% KV Cache
  4. BitNet + BTc 1.5-SSM 100% (8x BTc1.5, 0 Attn)  -> -100% KV Cache (O(1) puro)
"""
import os
import glob
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


# ---- RoPE ----
def precompute_rope(head_dim: int, max_seq: int = 512, theta: float = 10000.0):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_seq).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    T = x.shape[2]
    c = cos[:T].unsqueeze(0).unsqueeze(0)
    s = sin[:T].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., ::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out


# ---- BitNet b1.58 + BTc 1.5-SSM ----
class BitLinear158(nn.Module):
    def __init__(self, in_f: int, out_f: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        x_scale = x_norm.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        xq = torch.clamp(torch.round(x_norm * (127.0 / x_scale)), -128, 127) * (x_scale / 127.0)
        x_ste = x_norm + (xq - x_norm).detach()

        gamma = self.weight.abs().mean().clamp(min=1e-5)
        wq = torch.clamp(torch.round(self.weight / gamma), -1.0, 1.0) * gamma
        w_ste = self.weight + (wq - self.weight).detach()
        return F.linear(x_ste, w_ste)


class BTc15SSMLayer(nn.Module):
    """Recorrência BTc 1.5-SSM (Roman Black):
    u_t ∈ {-1, +1}; se u_t == u_{t-1} passo 2^-k, se inverteu passo 2^-(k+1).
    Zero multiplicação na recorrência, zero KV Cache!
    """
    def __init__(self, dim: int):
        super().__init__()
        self.in_proj = BitLinear158(dim, dim)
        self.out_proj = BitLinear158(dim, dim)
        self.k_raw = nn.Parameter(torch.linspace(-1.8, 2.2, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        u_pre = self.in_proj(x)
        u_hard = torch.where(u_pre >= 0, torch.ones_like(u_pre), -torch.ones_like(u_pre))
        u_soft = torch.tanh(u_pre)
        u = u_soft + (u_hard - u_soft).detach()

        k_cont = 1.0 + 5.0 * torch.sigmoid(self.k_raw)
        k_int = torch.round(k_cont)
        alpha = torch.pow(2.0, -(k_cont + (k_int - k_cont).detach()))

        v = torch.zeros(B, D, device=x.device)
        last_u = -torch.ones(B, D, device=x.device)
        outs = []
        for t in range(T):
            ut = u[:, t, :]
            same = (ut * last_u + 1.0) * 0.5
            eff_a = alpha * (0.5 + 0.5 * same)
            v = v + (ut - v) * eff_a
            last_u = ut
            outs.append(v)
        return self.out_proj(torch.stack(outs, dim=1))


class Block8(nn.Module):
    def __init__(self, dim: int, heads: int, bitnet: bool, is_btc: bool):
        super().__init__()
        self.ln1 = nn.RMSNorm(dim)
        self.ln2 = nn.RMSNorm(dim)
        self.is_btc = is_btc
        Lin = BitLinear158 if bitnet else (lambda a, b: nn.Linear(a, b, bias=False))
        if is_btc:
            self.mixer = BTc15SSMLayer(dim)
        else:
            self.heads = heads
            self.hd = dim // heads
            self.qkv = Lin(dim, 3 * dim)
            self.proj = Lin(dim, dim)
        self.w1 = Lin(dim, dim * 3)
        self.w2 = Lin(dim * 3, dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        if self.is_btc:
            x = x + self.mixer(h)
        else:
            B, T, D = h.shape
            qkv = self.qkv(h).view(B, T, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
            q, k, v = apply_rope(qkv[0], cos, sin), apply_rope(qkv[1], cos, sin), qkv[2]
            att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.proj(att.transpose(1, 2).contiguous().view(B, T, D))
        x = x + self.w2(F.silu(self.w1(self.ln2(x))))
        return x


class HybridRoPELM(nn.Module):
    def __init__(self, vocab: int, layout: list[str], dim: int = 128, heads: int = 4, bitnet: bool = False, max_seq: int = 256):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList([Block8(dim, heads, bitnet=bitnet, is_btc=(m == "btc")) for m in layout])
        self.ln = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        cos, sin = precompute_rope(dim // heads, max_seq=max_seq)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
        return self.head(self.ln(x))


# =========================================================================
# PARTE A: MQAR (Multi-Query Associative Recall / Needle-in-a-Haystack)
# =========================================================================
def make_mqar_batch(bs: int, seq_len: int, n_pairs: int, vocab_size: int, rng: np.random.Generator):
    """Formato: [K1 V1 K2 V2 ... Kn Vn] + [ruído/distratores] + [consultas aleatórias Ki -> ?]
    Só calcula loss/acurácia nas posições de resposta das consultas (mask != -100)!
    """
    # Tokens: 0 = PAD/NOISE, 1..V/2 = KEYS, V/2+1..V-1 = VALUES
    n_keys = vocab_size // 2 - 1
    val_off = vocab_size // 2
    X = np.zeros((bs, seq_len), dtype=np.int64)
    Y = np.full((bs, seq_len), -100, dtype=np.int64)

    for b in range(bs):
        keys = rng.choice(np.arange(1, 1 + n_keys), size=n_pairs, replace=False)
        vals = rng.integers(val_off, vocab_size, size=n_pairs)
        # Escreve os pares KV no início da sequência (com pequenos espaços aleatórios)
        pos = 0
        for i in range(n_pairs):
            X[b, pos] = keys[i]
            X[b, pos + 1] = vals[i]
            pos += 2
        # Preenche o meio com distratores aleatórios (distância longa entre escrita e consulta!)
        q_start = seq_len - n_pairs * 2
        if q_start > pos:
            # Distratores do próprio espaço de valores/ruído (nunca repetindo as chaves ativas)
            X[b, pos:q_start] = rng.integers(val_off, vocab_size, size=q_start - pos)
        # Consultas embaralhadas no final: [K_j] -> modelo deve prever [V_j] no mesmo índice!
        order = rng.permutation(n_pairs)
        for idx_q, i in enumerate(order):
            qp = q_start + idx_q * 2
            X[b, qp] = keys[i]
            Y[b, qp] = vals[i]
            if qp + 1 < seq_len:
                X[b, qp + 1] = 0  # separador
    return torch.from_numpy(X), torch.from_numpy(Y)


def run_mqar_suite(configs):
    print("\n================ EXP 5A: MQAR (Needle-in-a-Haystack, 12 pares KV em 192 tokens) ================", flush=True)
    vocab = 256
    seq_len = 192
    n_pairs = 12
    steps = 360
    results = {}

    # Conjunto fixo de validação (256 sequências = 3.072 consultas de chave-valor!)
    val_rng = np.random.default_rng(999)
    val_batches = [make_mqar_batch(32, seq_len, n_pairs, vocab, val_rng) for _ in range(8)]

    for name, layout, bitnet in configs:
        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        model = HybridRoPELM(vocab, layout=layout, dim=128, heads=4, bitnet=bitnet, max_seq=256)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        t0 = time.time()
        for _ in range(steps):
            model.train()
            xb, yb = make_mqar_batch(32, seq_len, n_pairs, vocab, rng)
            logits = model(xb)
            loss = F.cross_entropy(logits.view(-1, vocab), yb.view(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        dt = time.time() - t0

        model.eval()
        correct = total = 0
        vlosses = []
        with torch.no_grad():
            for xb, yb in val_batches:
                lg = model(xb)
                vlosses.append(float(F.cross_entropy(lg.view(-1, vocab), yb.view(-1), ignore_index=-100).item()))
                mask = yb != -100
                preds = lg.argmax(dim=-1)
                correct += int((preds[mask] == yb[mask]).sum().item())
                total += int(mask.sum().item())
        acc = 100.0 * correct / total
        vloss = float(np.mean(vlosses))
        print(f"[{name:32s}] MQAR_acc={acc:6.2f}% ({correct}/{total}) | val_loss={vloss:.4f} | t={dt:5.1f}s", flush=True)
        results[name] = {"mqar_acc_pct": round(acc, 2), "val_loss": round(vloss, 4), "time_s": round(dt, 1)}
    return results


# =========================================================================
# PARTE B: Language Modeling com Tokenizador BPE Subword Real (SmolLM2)
# =========================================================================
def load_bpe_corpus():
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M", local_files_only=True)
    chunks = []
    for pat in [os.environ.get("BTC_CORPUS_GLOB", str(Path(__file__).resolve().parent.parent / "experiments" / "*.py"))]:
        for p in sorted(glob.glob(pat)):
            try:
                chunks.append(Path(p).read_text(encoding="utf-8", errors="ignore")[:45000])
            except Exception:
                pass
    text = "\n\n".join(chunks)[:700000]
    raw_ids = tok.encode(text, add_special_tokens=False)
    # Compacta para os top 2.048 subwords BPE mais frequentes (+ <UNK>=0) para embedding enxuto em CPU
    from collections import Counter
    top_toks = [t for t, _ in Counter(raw_ids).most_common(2047)]
    remap = {t: i + 1 for i, t in enumerate(top_toks)}
    compact = np.array([remap.get(t, 0) for t in raw_ids], dtype=np.int64)
    unk_rate = float(np.mean(compact == 0) * 100)
    data = torch.from_numpy(compact)
    split = int(len(data) * 0.88)
    print(f"\n================ EXP 5B: BPE Subword LM (SmolLM2 BPE, vocab=2048, UNK={unk_rate:.1f}%) ================", flush=True)
    print(f"Tokens BPE: treino={split} | val={len(data)-split} | seq=128 tokens BPE (~450 chars)", flush=True)
    return data[:split], data[split:], 2048


def get_lm_batch(data, bs=24, seq=128, rng=None):
    ix = torch.randint(0, len(data) - seq - 1, (bs,), generator=rng)
    x = torch.stack([data[i:i + seq] for i in ix])
    y = torch.stack([data[i + 1:i + seq + 1] for i in ix])
    return x, y


def run_bpe_suite(configs):
    tr, va, vocab = load_bpe_corpus()
    steps = 340
    results = {}
    for name, layout, bitnet in configs:
        torch.manual_seed(42)
        g = torch.Generator().manual_seed(42)
        model = HybridRoPELM(vocab, layout=layout, dim=128, heads=4, bitnet=bitnet, max_seq=256)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        t0 = time.time()
        for _ in range(steps):
            model.train()
            xb, yb = get_lm_batch(tr, bs=24, seq=128, rng=g)
            lg = model(xb)
            loss = F.cross_entropy(lg.view(-1, vocab), yb.view(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        dt = time.time() - t0

        model.eval()
        vg = torch.Generator().manual_seed(777)
        vlosses = []
        with torch.no_grad():
            for _ in range(20):
                xb, yb = get_lm_batch(va, bs=24, seq=128, rng=vg)
                lg = model(xb)
                vlosses.append(float(F.cross_entropy(lg.view(-1, vocab), yb.view(-1)).item()))
        vloss = float(np.mean(vlosses))
        vppl = math.exp(vloss)
        print(f"[{name:32s}] BPE_val_loss={vloss:.4f} | BPE_val_PPL={vppl:7.2f} | t={dt:5.1f}s", flush=True)
        results[name] = {"bpe_val_loss": round(vloss, 4), "bpe_val_ppl": round(vppl, 2), "time_s": round(dt, 1)}
    return results


def main():
    configs = [
        ("FP32 Transformer (8x Attn)",        ["attn"] * 8,                                                       False),
        ("BitNet b1.58 puro (8x Attn)",       ["attn"] * 8,                                                       True),
        ("BitNet + BTc1.5 3:1 (-75% KV)",     ["btc", "btc", "btc", "attn", "btc", "btc", "btc", "attn"],         True),
        ("BitNet + BTc1.5 100% (-100% KV)",   ["btc"] * 8,                                                        True),
    ]
    r_mqar = run_mqar_suite(configs)
    r_bpe = run_bpe_suite(configs)
    out = {"mqar": r_mqar, "bpe_lm": r_bpe}
    (OUT / "exp5_bpe_mqar.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSalvo em:", OUT / "exp5_bpe_mqar.json", flush=True)


if __name__ == "__main__":
    main()
