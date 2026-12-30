#!/usr/bin/env python3
"""Experimento 4 — Estudo de Escala & Ablação do Híbrido BitNet b1.58 + BTc-SSM (8 camadas).
Testa sistematicamente a proporção de camadas BTc-SSM (zero-mult, zero KV Cache) vs Atenção:
  1. FP32 Transformer (8x Atenção)                      -> 100% KV Cache (teto FP32)
  2. BitNet b1.58 puro (8x Atenção)                     -> 100% KV Cache (Microsoft b1.58)
  3. BitNet + BTc 1.0-SSM 1:1 (4x BTc + 4x Atenção)     -> -50% KV Cache
  4. BitNet + BTc 1.0-SSM 3:1 (6x BTc + 2x Atenção)     -> -75% KV Cache (layout Qwen4!)
  5. BitNet + BTc 1.5-SSM 3:1 (6x BTc1.5 + 2x Atenção)  -> -75% KV Cache (freio inversão 1.5)
  6. BitNet + BTc 1.0-SSM 100% (8x BTc, 0 Atenção)      -> -100% KV Cache (O(1) puro!)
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

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


def load_corpus() -> tuple[torch.Tensor, torch.Tensor, int]:
    """Corpus real maior (~420 KB) em pt-BR + código/docs locais."""
    chunks = []
    for pat in [os.environ.get("BTC_CORPUS_GLOB", str(Path(__file__).resolve().parent.parent / "experiments" / "*.py"))]:
        for p in sorted(glob.glob(pat)):
            try:
                txt = Path(p).read_text(encoding="utf-8", errors="ignore")
                chunks.append(txt[:35000])
            except Exception:
                pass
    text = "\n\n".join(chunks)[:420000]
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    split = int(len(data) * 0.88)
    return data[:split], data[split:], len(chars)


class BitLinear158(nn.Module):
    """Projeção BitNet b1.58: pesos {-1, 0, +1} * gamma + ativações INT8 simuladas via STE."""
    def __init__(self, in_f, out_f):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x):
        x_norm = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        x_scale = x_norm.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        xq = torch.clamp(torch.round(x_norm * (127.0 / x_scale)), -128, 127) * (x_scale / 127.0)
        x_ste = x_norm + (xq - x_norm).detach()

        gamma = self.weight.abs().mean().clamp(min=1e-5)
        wq = torch.clamp(torch.round(self.weight / gamma), -1.0, 1.0) * gamma
        w_ste = self.weight + (wq - self.weight).detach()
        return F.linear(x_ste, w_ste)


class BTcSSMLayer(nn.Module):
    """Recorrência causal BTc-SSM (1.0 ou 1.5):
    v_t = v_{t-1} + ((u_t - v_{t-1}) >> k_j), u_t ∈ {-1, +1} (1 bit), k_j ∈ {1..6}.
    Zero multiplicação na recorrência; estado O(1) de tamanho D (zero KV cache!).
    """
    def __init__(self, dim: int, btc_mode: str = "1.0"):
        super().__init__()
        self.dim = dim
        self.btc_mode = btc_mode
        self.in_proj = BitLinear158(dim, dim)
        self.out_proj = BitLinear158(dim, dim)
        self.k_raw = nn.Parameter(torch.linspace(-1.8, 2.2, dim))

    def get_k_int(self):
        k_cont = 1.0 + 5.0 * torch.sigmoid(self.k_raw)
        return torch.round(k_cont).to(torch.int32)

    def forward(self, x):
        B, T, D = x.shape
        u_pre = self.in_proj(x)
        u_hard = torch.where(u_pre >= 0, torch.ones_like(u_pre), -torch.ones_like(u_pre))
        u_soft = torch.tanh(u_pre)
        u = u_soft + (u_hard - u_soft).detach()

        k_cont = 1.0 + 5.0 * torch.sigmoid(self.k_raw)
        k_int = torch.round(k_cont)
        alpha = torch.pow(2.0, -(k_cont + (k_int - k_cont).detach()))  # (D,)

        v = torch.zeros(B, D, device=x.device)
        last_u = -torch.ones(B, D, device=x.device)
        outs = []
        is15 = (self.btc_mode == "1.5")

        for t in range(T):
            ut = u[:, t, :]
            if is15:
                same = (ut * last_u + 1.0) * 0.5
                eff_a = alpha * (0.5 + 0.5 * same)
            else:
                eff_a = alpha
            v = v + (ut - v) * eff_a
            last_u = ut
            outs.append(v)

        S = torch.stack(outs, dim=1)
        return self.out_proj(S)


class HybridBlock(nn.Module):
    def __init__(self, dim, heads, bitnet=False, mixer_type="attn"):
        super().__init__()
        self.ln1 = nn.RMSNorm(dim)
        self.ln2 = nn.RMSNorm(dim)
        self.mixer_type = mixer_type
        Lin = BitLinear158 if bitnet else (lambda a, b: nn.Linear(a, b, bias=False))

        if mixer_type in ("btc1.0", "btc1.5"):
            self.mixer = BTcSSMLayer(dim, btc_mode=("1.5" if mixer_type == "btc1.5" else "1.0"))
        else:
            self.heads = heads
            self.hd = dim // heads
            self.qkv = Lin(dim, 3 * dim)
            self.proj = Lin(dim, dim)

        self.w1 = Lin(dim, dim * 3)
        self.w2 = Lin(dim * 3, dim)

    def forward(self, x):
        h = self.ln1(x)
        if self.mixer_type in ("btc1.0", "btc1.5"):
            x = x + self.mixer(h)
        else:
            B, T, D = h.shape
            qkv = self.qkv(h).view(B, T, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.proj(att.transpose(1, 2).contiguous().view(B, T, D))
        x = x + self.w2(F.silu(self.w1(self.ln2(x))))
        return x


class ScaledMiniLM(nn.Module):
    def __init__(self, vocab, layout: list[str], dim=160, heads=4, bitnet=False, max_seq=128):
        super().__init__()
        self.layout = layout
        self.emb = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(max_seq, dim)
        self.blocks = nn.ModuleList([
            HybridBlock(dim, heads, bitnet=bitnet, mixer_type=mtype)
            for mtype in layout
        ])
        self.ln = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln(x))


def get_batch(data, bs=24, seq=128, rng=None):
    ix = torch.randint(0, len(data) - seq - 1, (bs,), generator=rng)
    x = torch.stack([data[i:i + seq] for i in ix])
    y = torch.stack([data[i + 1:i + seq + 1] for i in ix])
    return x, y


@torch.no_grad()
def eval_val(model, val_data, seq=128):
    model.eval()
    g = torch.Generator().manual_seed(777)
    losses = []
    for _ in range(24):
        x, y = get_batch(val_data, bs=24, seq=seq, rng=g)
        logits = model(x)
        losses.append(float(F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)).item()))
    loss = float(np.mean(losses))
    return loss, math.exp(loss)


def run_config(name, layout, bitnet, tr, va, vocab, steps=420):
    torch.manual_seed(42)
    g = torch.Generator().manual_seed(42)
    dim = 160
    model = ScaledMiniLM(vocab, layout=layout, dim=dim, heads=4, bitnet=bitnet, max_seq=128)
    n_params = sum(p.numel() for p in model.parameters())
    n_attn = sum(1 for m in layout if m == "attn")
    n_btc = len(layout) - n_attn

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    t0 = time.time()
    for step in range(1, steps + 1):
        model.train()
        x, y = get_batch(tr, bs=24, seq=128, rng=g)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    dt = time.time() - t0
    val_loss, val_ppl = eval_val(model, va, seq=128)

    # Analisa distribuição de constantes binárias k aprendidas por camada BTc-SSM
    layer_k_means = []
    k_all = []
    for i, blk in enumerate(model.blocks):
        if blk.mixer_type in ("btc1.0", "btc1.5"):
            ks = blk.mixer.get_k_int().cpu().numpy().tolist()
            layer_k_means.append((i, round(float(np.mean(ks)), 2)))
            k_all.extend(ks)
    k_hist = {str(k): k_all.count(k) for k in sorted(set(k_all))} if k_all else {}

    # Memória de KV Cache projetada para 100K tokens em FP16 (2 * n_attn * dim * 2 bytes * 100K) + estado BTc O(1)
    kv_100k_mb = (n_attn * 2 * dim * 2 * 100000) / (1024 * 1024) + (n_btc * dim * 2) / (1024 * 1024)
    kv_save_pct = round(100.0 * (1.0 - n_attn / len(layout)), 1)

    print(
        f"[{name:32s}] params={n_params/1e6:.2f}M | val_loss={val_loss:.4f} | val_PPL={val_ppl:6.2f} | KV_save={kv_save_pct:5.1f}% ({kv_100k_mb:5.1f} MB@100K) | t={dt:5.1f}s",
        flush=True,
    )
    if layer_k_means:
        print(f"    k médio por camada BTc: {layer_k_means} | hist={k_hist}", flush=True)

    return {
        "name": name,
        "layout": layout,
        "params": n_params,
        "attn_layers": n_attn,
        "btc_layers": n_btc,
        "kv_save_pct": kv_save_pct,
        "kv_100k_mb": round(kv_100k_mb, 2),
        "val_loss": round(val_loss, 4),
        "val_ppl": round(val_ppl, 2),
        "time_s": round(dt, 1),
        "layer_k_means": layer_k_means,
        "k_hist": k_hist,
    }


def main():
    tr, va, vocab = load_corpus()
    print(f"Corpus 8-layer ablation: treino={len(tr)} chars | val={len(va)} chars | vocab={vocab}\n", flush=True)

    configs = [
        ("FP32 Transformer (8x Attn)",        ["attn"] * 8,                                                                          False),
        ("BitNet b1.58 (8x Attn)",            ["attn"] * 8,                                                                          True),
        ("BitNet + BTc1.0 1:1 (-50% KV)",     ["btc1.0", "attn", "btc1.0", "attn", "btc1.0", "attn", "btc1.0", "attn"],              True),
        ("BitNet + BTc1.0 3:1 (-75% KV)",     ["btc1.0", "btc1.0", "btc1.0", "attn", "btc1.0", "btc1.0", "btc1.0", "attn"],          True),
        ("BitNet + BTc1.5 3:1 (-75% KV)",     ["btc1.5", "btc1.5", "btc1.5", "attn", "btc1.5", "btc1.5", "btc1.5", "attn"],          True),
        ("BitNet + BTc1.0 100% (-100% KV)",   ["btc1.0"] * 8,                                                                        True),
    ]

    all_res = []
    for name, layout, bitnet in configs:
        all_res.append(run_config(name, layout, bitnet, tr, va, vocab, steps=420))

    (OUT / "exp4_ablation_8L.json").write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSalvo em:", OUT / "exp4_ablation_8L.json", flush=True)


if __name__ == "__main__":
    main()
