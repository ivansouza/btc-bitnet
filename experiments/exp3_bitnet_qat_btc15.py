#!/usr/bin/env python3
"""Experimento 3: BitNet b1.58 QAT (treino real de mini-LM causal em texto pt-BR)
Comparando:
  1. FP32 Transformer (teto)
  2. BitNet b1.58 (STE padrão)
  3. BitNet b1.58 + BTc 1.5 Trit-Flip Damper (meio passo no peso latente quando o trit oscila!)
  4. Híbrido BitNet b1.58 + BTc-SSM (metade das camadas de atenção trocadas por recorrência BTc zero-mult!)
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


def load_pt_corpus() -> tuple[torch.Tensor, torch.Tensor, int]:
    """Carrega textos reais em português dos projetos/memórias locais (~250 KB)."""
    chunks = []
    for pat in [os.environ.get("BTC_CORPUS_GLOB", str(Path(__file__).resolve().parent.parent / "experiments" / "*.py"))]:
        for p in sorted(glob.glob(pat)):
            try:
                txt = Path(p).read_text(encoding="utf-8", errors="ignore")
                chunks.append(txt[:25000])
            except Exception:
                pass
    text = "\n\n".join(chunks)[:220000]
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    split = int(len(data) * 0.88)
    return data[:split], data[split:], len(chars)


class BitLinear158(nn.Module):
    """BitNet b1.58 linear layer: weights quantized to {-1, 0, +1} * gamma via STE."""
    def __init__(self, in_f, out_f):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.register_buffer("prev_trit", torch.zeros(out_f, in_f, dtype=torch.int8))
        self.last_flip_rate = 0.0

    def get_trit(self):
        gamma = self.weight.abs().mean().clamp(min=1e-5)
        return torch.clamp(torch.round(self.weight / gamma), -1.0, 1.0), gamma

    def forward(self, x):
        # Ativações RMSNorm + absmax INT8 simulada (padrão BitNet b1.58)
        x_norm = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        x_scale = x_norm.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        xq = torch.clamp(torch.round(x_norm * (127.0 / x_scale)), -128, 127) * (x_scale / 127.0)
        x_ste = x_norm + (xq - x_norm).detach()

        trit, gamma = self.get_trit()
        wq = trit * gamma
        w_ste = self.weight + (wq - self.weight).detach()
        return F.linear(x_ste, w_ste)


class BTcSSMLayer(nn.Module):
    """Camada recorrente causal BTc-SSM (zero multiplicação na recorrência) para sequência de tokens."""
    def __init__(self, dim: int):
        super().__init__()
        self.in_proj = BitLinear158(dim, dim)
        self.out_proj = BitLinear158(dim, dim)
        self.k_raw = nn.Parameter(torch.linspace(-1.5, 2.0, dim))

    def forward(self, x):
        B, T, D = x.shape
        u_pre = self.in_proj(x)
        # Binariza/suaviza alvo em {-1, +1} com STE
        u_hard = torch.where(u_pre >= 0, torch.ones_like(u_pre), -torch.ones_like(u_pre))
        u_soft = torch.tanh(u_pre)
        u = u_soft + (u_hard - u_soft).detach()

        k_cont = 1.0 + 4.0 * torch.sigmoid(self.k_raw)
        k_int = torch.round(k_cont)
        alpha = torch.pow(2.0, -(k_cont + (k_int - k_cont).detach()))  # (D,)

        v = torch.zeros(B, D, device=x.device)
        outs = []
        for t in range(T):
            v = v + (u[:, t, :] - v) * alpha
            outs.append(v)
        S = torch.stack(outs, dim=1)
        return self.out_proj(S)


class CausalBlock(nn.Module):
    def __init__(self, dim, heads, bitnet=False, use_btc_ssm=False):
        super().__init__()
        self.ln1 = nn.RMSNorm(dim)
        self.ln2 = nn.RMSNorm(dim)
        self.use_btc_ssm = use_btc_ssm
        Lin = BitLinear158 if bitnet else (lambda a, b: nn.Linear(a, b, bias=False))

        if use_btc_ssm:
            self.mixer = BTcSSMLayer(dim)
        else:
            self.heads = heads
            self.hd = dim // heads
            self.qkv = Lin(dim, 3 * dim)
            self.proj = Lin(dim, dim)

        self.w1 = Lin(dim, dim * 3)
        self.w2 = Lin(dim * 3, dim)

    def forward(self, x):
        h = self.ln1(x)
        if self.use_btc_ssm:
            x = x + self.mixer(h)
        else:
            B, T, D = h.shape
            qkv = self.qkv(h).view(B, T, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.proj(att.transpose(1, 2).contiguous().view(B, T, D))
        x = x + self.w2(F.silu(self.w1(self.ln2(x))))
        return x


class MiniLM(nn.Module):
    def __init__(self, vocab, dim=128, layers=4, heads=4, bitnet=False, hybrid_btc_ssm=False):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(128, dim)
        self.blocks = nn.ModuleList([
            CausalBlock(dim, heads, bitnet=bitnet, use_btc_ssm=(hybrid_btc_ssm and (i % 2 == 0)))
            for i in range(layers)
        ])
        self.ln = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        x = self.emb(idx) + self.pos(torch.arange(T, device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln(x))


def get_batch(data, bs=24, seq=96, rng=None):
    ix = torch.randint(0, len(data) - seq - 1, (bs,), generator=rng)
    x = torch.stack([data[i:i + seq] for i in ix])
    y = torch.stack([data[i + 1:i + seq + 1] for i in ix])
    return x, y


@torch.no_grad()
def eval_val(model, val_data, seq=96):
    model.eval()
    g = torch.Generator().manual_seed(123)
    losses = []
    for _ in range(18):
        x, y = get_batch(val_data, bs=24, seq=seq, rng=g)
        logits = model(x)
        losses.append(float(F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)).item()))
    loss = float(np.mean(losses))
    return loss, math.exp(loss)


def train_variant(name, train_data, val_data, vocab, bitnet=False, btc15_damper=False, hybrid_btc_ssm=False, steps=320):
    torch.manual_seed(42)
    g = torch.Generator().manual_seed(42)
    model = MiniLM(vocab, dim=128, layers=4, heads=4, bitnet=bitnet, hybrid_btc_ssm=hybrid_btc_ssm)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    bit_layers = [m for m in model.modules() if isinstance(m, BitLinear158)]
    late_flips = []
    t0 = time.time()

    for step in range(1, steps + 1):
        model.train()
        x, y = get_batch(train_data, bs=24, seq=96, rng=g)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        # Guarda pesos latentes antes do step para aplicar o freio BTc 1.5 na inversão de trit!
        if btc15_damper and bit_layers:
            prev_w = [m.weight.detach().clone() for m in bit_layers]
        opt.step()
        sched.step()

        # Mede oscilação de trits (e aplica freio BTc 1.5: se o trit mudou de bucket, corta o passo pela metade!)
        if bit_layers:
            flips = total = 0
            with torch.no_grad():
                for idx_l, m in enumerate(bit_layers):
                    trit, _ = m.get_trit()
                    trit_i8 = trit.to(torch.int8)
                    changed = (trit_i8 != m.prev_trit)
                    if step > 1:
                        flips += int(changed.sum().item())
                        total += trit_i8.numel()
                        if btc15_damper:
                            # Regra BTc 1.5 do Roman Black: inverteu -> meio passo! (>> 1 no delta)
                            delta = m.weight - prev_w[idx_l]
                            m.weight.copy_(torch.where(changed, prev_w[idx_l] + 0.5 * delta, m.weight))
                            # Recalcula trit pós-freio
                            trit_i8 = m.get_trit()[0].to(torch.int8)
                    m.prev_trit.copy_(trit_i8)
            if step > steps * 0.6 and total > 0:
                late_flips.append(100.0 * flips / total)

    val_loss, val_ppl = eval_val(model, val_data)
    dt = time.time() - t0
    avg_flip = float(np.mean(late_flips)) if late_flips else 0.0
    print(f"[{name:30s}] val_loss={val_loss:.4f} | val_PPL={val_ppl:6.2f} | late_trit_flip={avg_flip:.3f}% | time={dt:.1f}s", flush=True)
    return {"val_loss": round(val_loss, 4), "val_ppl": round(val_ppl, 2), "late_trit_flip_pct": round(avg_flip, 3), "time_s": round(dt, 1)}


def main():
    tr, va, vocab = load_pt_corpus()
    print(f"Corpus real pt-BR/código: treino={len(tr)} chars | val={len(va)} chars | vocab={vocab}", flush=True)
    res = {}
    res["FP32 Transformer"] = train_variant("FP32 Transformer (baseline)", tr, va, vocab, bitnet=False)
    res["BitNet b1.58 (STE padrão)"] = train_variant("BitNet b1.58 (STE padrão)", tr, va, vocab, bitnet=True, btc15_damper=False)
    res["BitNet b1.58 + BTc 1.5 damper"] = train_variant("BitNet b1.58 + BTc 1.5 damper", tr, va, vocab, bitnet=True, btc15_damper=True)
    res["Híbrido BitNet + BTc-SSM"] = train_variant("Híbrido BitNet + BTc-SSM", tr, va, vocab, bitnet=True, btc15_damper=True, hybrid_btc_ssm=True)
    (OUT / "exp3_bitnet_qat.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
