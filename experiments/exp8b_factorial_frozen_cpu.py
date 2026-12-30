#!/usr/bin/env python3
"""Experimento 8b — Matriz Fatorial Completa (Mesmo banco multiescala congelado linspace(-1.8, 2.2), 3 seeds)
Completa o Exp. 8 no mesmo setup exato do Exp. 7 (WikiText-2 oficial, 8 camadas, layout 3:1, 3 seeds 42/123/777):
  1. BTc 1.0 · Frozen multiscale linspace      (1-bit input, shift diádico 2^-k, sem branch)
  2. EMA Continuous · Frozen multiscale        (FP32 tanh input, decay contínuo 2^-k_cont, 1 mul/ch)
  3. Dyadic EMA · Frozen multiscale            (FP32 tanh input, shift diádico 2^-k_int, isola entrada 1-bit vs contínua)
Combinado com BTc 1.5 · Frozen multiscale (45.96 ± 0.15, já medido no Exp. 8), forma a matriz fatorial 2x2 exata!
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp5_bpe_and_mqar import BitLinear158, apply_rope, get_lm_batch, precompute_rope
from exp7_wikitext2_3seeds import eval_deterministic, load_wikitext2_bpe

OUT_PATH = Path(__file__).resolve().parent.parent / "results" / "exp8b_factorial_frozen_cpu.json"


class FrozenFactorialMixer(nn.Module):
    """Todos usam o EXATO mesmo linspace(-1.8, 2.2) congelado (sem treino de k)."""
    def __init__(self, dim: int, mode: str):
        super().__init__()
        self.mode = mode
        self.in_proj = BitLinear158(dim, dim)
        self.out_proj = BitLinear158(dim, dim)
        k_raw = torch.linspace(-1.8, 2.2, dim)
        k_cont = 1.0 + 5.0 * torch.sigmoid(k_raw)
        k_int = torch.round(k_cont)
        if mode == "ema_cont_frozen":
            self.register_buffer("alpha", torch.pow(2.0, -k_cont))
        else:
            self.register_buffer("alpha", torch.pow(2.0, -k_int))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        u_pre = self.in_proj(x)
        if self.mode == "btc10_frozen":
            u_hard = torch.where(u_pre >= 0, torch.ones_like(u_pre), -torch.ones_like(u_pre))
            u_soft = torch.tanh(u_pre)
            u = u_soft + (u_hard - u_soft).detach()
        else:
            # ema_cont_frozen ou dyadic_ema_frozen: entrada contínua tanh
            u = torch.tanh(u_pre)

        v = torch.zeros(B, D, device=x.device)
        outs = []
        for t in range(T):
            v = v + (u[:, t, :] - v) * self.alpha
            outs.append(v)
        return self.out_proj(torch.stack(outs, dim=1))


class Block8b(nn.Module):
    def __init__(self, dim: int, heads: int, is_mixer: bool, mode: str):
        super().__init__()
        self.ln1 = nn.RMSNorm(dim)
        self.ln2 = nn.RMSNorm(dim)
        self.is_mixer = is_mixer
        if is_mixer:
            self.mixer = FrozenFactorialMixer(dim, mode)
        else:
            self.heads = heads
            self.hd = dim // heads
            self.qkv = BitLinear158(dim, 3 * dim)
            self.proj = BitLinear158(dim, dim)
        self.w1 = BitLinear158(dim, dim * 3)
        self.w2 = BitLinear158(dim * 3, dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        if self.is_mixer:
            x = x + self.mixer(h)
        else:
            B, T, D = h.shape
            qkv = self.qkv(h).view(B, T, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
            q, k, v = apply_rope(qkv[0], cos, sin), apply_rope(qkv[1], cos, sin), qkv[2]
            att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.proj(att.transpose(1, 2).contiguous().view(B, T, D))
        x = x + self.w2(F.silu(self.w1(self.ln2(x))))
        return x


class Hybrid8b(nn.Module):
    def __init__(self, vocab: int, layout: list[str], mode: str, dim: int = 128, heads: int = 4, max_seq: int = 256):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList([Block8b(dim, heads, is_mixer=(m == "mix"), mode=mode) for m in layout])
        self.ln = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        cos, sin = precompute_rope(dim // heads, max_seq=max_seq)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
        return self.head(self.ln(x))


def main():
    torch.set_num_threads(16)
    vocab = 2048
    tr, va, meta = load_wikitext2_bpe(vocab)

    seeds = [42, 123, 777]
    steps = 220
    bs = 24
    seq = 128
    layout = ["mix", "mix", "mix", "attn", "mix", "mix", "mix", "attn"]

    configs = [
        ("BTc 1.0 · Frozen multiscale linspace",     "btc10_frozen"),
        ("Dyadic EMA · Frozen multiscale (tanh)",    "dyadic_ema_frozen"),
        ("Continuous EMA · Frozen multiscale (FP32)","ema_cont_frozen"),
    ]

    summary = {}
    t_all = time.time()
    for name, mode in configs:
        runs = []
        params = 0
        for sd in seeds:
            torch.manual_seed(sd)
            g = torch.Generator().manual_seed(sd)
            model = Hybrid8b(vocab, layout, mode, dim=128, heads=4, max_seq=256)
            params = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
            t0 = time.time()
            for _ in range(steps):
                model.train()
                xb, yb = get_lm_batch(tr, bs=bs, seq=seq, rng=g)
                lg = model(xb)
                loss = F.cross_entropy(lg.view(-1, vocab), yb.view(-1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            dt = time.time() - t0
            vloss, vppl = eval_deterministic(model, va, vocab, seq=seq, bs=bs)
            print(f"  [{name:42s} | seed={sd:3d}] loss={vloss:.4f} | PPL={vppl:6.2f} | t={dt:5.1f}s", flush=True)
            runs.append({"seed": sd, "val_loss": round(vloss, 4), "val_ppl": round(vppl, 2), "time_s": round(dt, 1)})
        losses = [r["val_loss"] for r in runs]
        ppls = [r["val_ppl"] for r in runs]
        summary[name] = {
            "params": params,
            "val_loss_mean": round(float(np.mean(losses)), 4),
            "val_loss_std": round(float(np.std(losses, ddof=1)), 4),
            "val_ppl_mean": round(float(np.mean(ppls)), 2),
            "val_ppl_std": round(float(np.std(ppls, ddof=1)), 2),
            "runs": runs,
        }
        print(f"==> {name}: loss={summary[name]['val_loss_mean']:.4f} ± {summary[name]['val_loss_std']:.4f} | PPL={summary[name]['val_ppl_mean']:.2f} ± {summary[name]['val_ppl_std']:.2f}\n", flush=True)

    out = {
        "dataset": "Salesforce/wikitext (wikitext-2-raw-v1)",
        "layout": "3:1 frozen linspace(-1.8, 2.2)",
        "seeds": seeds,
        "total_time_s": round(time.time() - t_all, 1),
        "results": summary,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Concluído em {out['total_time_s']}s! Salvo em {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
