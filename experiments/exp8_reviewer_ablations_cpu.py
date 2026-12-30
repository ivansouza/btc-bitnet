#!/usr/bin/env python3
"""Experimento 8 — Ablações Científicas no WikiText-2 Oficial (3 Seeds: 42, 123, 777)
Responde diretamente às questões de revisão paritária no mesmo setup exato do Exp. 7
(8 camadas, layout 3:1 = 6 mixers + 2 RoPE Attn, dim=128, heads=4, seq=128, bs=24, 220 steps):
  1. BTc 1.5 (init uniforme k_raw=0, k aprendível)  -> verifica se especialização emerge sem viés de init (0/25/50/100%)
  2. BTc 1.5 (k congelado em linspace(-1.8, 2.2))   -> isola ganho de aprender k vs. multiescala fixa
  3. BTc 1.5 (k congelado uniforme k=3)             -> isola ganho de multiescala vs. constante única
  4. BTc 1.0 (init uniforme k_raw=0, k aprendível)  -> compara BTc 1.5 vs. BTc 1.0 no WikiText-2 público
  5. EMA contínua (FP32 tanh + alpha contínuo)      -> compara BTc 1-bit sem mult vs. EMA multiplicativa FP32
"""
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp5_bpe_and_mqar import BitLinear158, apply_rope, get_lm_batch, precompute_rope
from exp7_wikitext2_3seeds import eval_deterministic, load_wikitext2_bpe

OUT_PATH = Path(__file__).resolve().parent.parent / "results" / "exp8_reviewer_ablations_cpu.json"


class AblationMixer(nn.Module):
    """Mixer recorrente unificado suportando:
      - mode='btc15': BTc 1.5 (entrada 1-bit STE + passo 2^-k / 2^-(k+1) na inversão)
      - mode='btc10': BTc 1.0 (entrada 1-bit STE + passo fixo 2^-k sem amortecimento na inversão)
      - mode='ema':   EMA contínua FP32 (entrada contínua tanh + decaimento contínuo sigmoid(alpha_raw) com mult)
    """
    def __init__(self, dim: int, mode: str = "btc15", k_init: str = "uniform0", freeze_k: bool = False):
        super().__init__()
        self.mode = mode
        self.in_proj = BitLinear158(dim, dim)
        self.out_proj = BitLinear158(dim, dim)

        if k_init == "linspace":
            init_t = torch.linspace(-1.8, 2.2, dim)
        elif k_init == "uniform0":
            # sigmoid(0) = 0.5 -> k_cont = 3.5 -> todos canais começam no centro (sem formato em U!)
            init_t = torch.zeros(dim)
        elif k_init == "fixed_k3":
            # 1 + 5*sigmoid(x) = 3.0 -> sigmoid(x)=0.4 -> x = ln(0.4/0.6) = -0.405465
            init_t = torch.full((dim,), math.log(0.4 / 0.6))
        else:
            raise ValueError(f"k_init desconhecido: {k_init}")

        if freeze_k:
            self.register_buffer("k_raw", init_t)
        else:
            self.k_raw = nn.Parameter(init_t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        u_pre = self.in_proj(x)

        if self.mode == "ema":
            # EMA convencional contínua com multiplicação em FP32: alpha em (0.0156, 0.5)
            u = torch.tanh(u_pre)
            k_cont = 1.0 + 5.0 * torch.sigmoid(self.k_raw)
            alpha = torch.pow(2.0, -k_cont)
            v = torch.zeros(B, D, device=x.device)
            outs = []
            for t in range(T):
                v = v + (u[:, t, :] - v) * alpha
                outs.append(v)
            return self.out_proj(torch.stack(outs, dim=1))

        # BTc 1.0 ou BTc 1.5 (entrada binarizada 1-bit STE + shift diádico 2^-k)
        u_hard = torch.where(u_pre >= 0, torch.ones_like(u_pre), -torch.ones_like(u_pre))
        u_soft = torch.tanh(u_pre)
        u = u_soft + (u_hard - u_soft).detach()

        k_cont = 1.0 + 5.0 * torch.sigmoid(self.k_raw)
        k_int = torch.round(k_cont)
        alpha = torch.pow(2.0, -(k_cont + (k_int - k_cont).detach()))

        v = torch.zeros(B, D, device=x.device)
        last_u = -torch.ones(B, D, device=x.device)
        outs = []
        if self.mode == "btc10":
            for t in range(T):
                v = v + (u[:, t, :] - v) * alpha
                outs.append(v)
        else:
            for t in range(T):
                ut = u[:, t, :]
                same = (ut * last_u + 1.0) * 0.5
                eff_a = alpha * (0.5 + 0.5 * same)
                v = v + (ut - v) * eff_a
                last_u = ut
                outs.append(v)
        return self.out_proj(torch.stack(outs, dim=1))


class AblationBlock(nn.Module):
    def __init__(self, dim: int, heads: int, is_mixer: bool, mixer_kwargs: dict):
        super().__init__()
        self.ln1 = nn.RMSNorm(dim)
        self.ln2 = nn.RMSNorm(dim)
        self.is_mixer = is_mixer
        if is_mixer:
            self.mixer = AblationMixer(dim, **mixer_kwargs)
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


class AblationHybridLM(nn.Module):
    def __init__(self, vocab: int, layout: list[str], mixer_kwargs: dict, dim: int = 128, heads: int = 4, max_seq: int = 256):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList([AblationBlock(dim, heads, is_mixer=(m == "mix"), mixer_kwargs=mixer_kwargs) for m in layout])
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


@torch.no_grad()
def collect_k_hist(model) -> dict[str, int]:
    counts: Counter = Counter()
    for m in model.modules():
        if isinstance(m, AblationMixer):
            ks = torch.round(1.0 + 5.0 * torch.sigmoid(m.k_raw)).to(torch.int32).tolist()
            counts.update(ks)
    return {str(k): int(counts[k]) for k in sorted(counts)}


def main():
    torch.set_num_threads(16)
    vocab = 2048
    tr, va, meta = load_wikitext2_bpe(vocab)

    seeds = [42, 123, 777]
    steps = 220
    bs = 24
    seq = 128
    layout_3to1 = ["mix", "mix", "mix", "attn", "mix", "mix", "mix", "attn"]

    # Registra distribuição exata do passo 0 do Exp. 7 (linspace(-1.8, 2.2) em D=128 x 6 camadas)
    ls = torch.linspace(-1.8, 2.2, 128)
    ks_ls = torch.round(1.0 + 5.0 * torch.sigmoid(ls)).to(torch.int32).tolist()
    exp7_step0_hist = {str(k): int(ks_ls.count(k) * 6) for k in sorted(set(ks_ls))}
    print("Exp7 linspace(-1.8, 2.2) step-0 exact histogram (6x128=768ch):", exp7_step0_hist, flush=True)

    configs = [
        ("BTc 1.5 · 3:1 (uniform init k_raw=0, learned)", {"mode": "btc15", "k_init": "uniform0", "freeze_k": False}),
        ("BTc 1.5 · 3:1 (frozen linspace init)",          {"mode": "btc15", "k_init": "linspace", "freeze_k": True}),
        ("BTc 1.5 · 3:1 (frozen single k=3)",             {"mode": "btc15", "k_init": "fixed_k3", "freeze_k": True}),
        ("BTc 1.0 · 3:1 (uniform init k_raw=0, learned)", {"mode": "btc10", "k_init": "uniform0", "freeze_k": False}),
        ("EMA FP32 · 3:1 (uniform init, continuous)",     {"mode": "ema",   "k_init": "uniform0", "freeze_k": False}),
    ]

    summary = {}
    t_all = time.time()
    for name, mkw in configs:
        seed_runs = []
        params = 0
        for sd in seeds:
            torch.manual_seed(sd)
            g = torch.Generator().manual_seed(sd)
            model = AblationHybridLM(vocab, layout_3to1, mkw, dim=128, heads=4, max_seq=256)
            params = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

            k_traj = {"0%": collect_k_hist(model)}
            t0 = time.time()
            for step in range(1, steps + 1):
                model.train()
                xb, yb = get_lm_batch(tr, bs=bs, seq=seq, rng=g)
                lg = model(xb)
                loss = F.cross_entropy(lg.view(-1, vocab), yb.view(-1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                if step == steps // 4:
                    k_traj["25%"] = collect_k_hist(model)
                elif step == steps // 2:
                    k_traj["50%"] = collect_k_hist(model)
            k_traj["100%"] = collect_k_hist(model)
            dt = time.time() - t0
            vloss, vppl = eval_deterministic(model, va, vocab, seq=seq, bs=bs)
            print(f"  [{name:46s} | seed={sd:3d}] loss={vloss:.4f} | PPL={vppl:6.2f} | t={dt:5.1f}s | k@100%={k_traj['100%']}", flush=True)
            seed_runs.append({"seed": sd, "val_loss": round(vloss, 4), "val_ppl": round(vppl, 2), "time_s": round(dt, 1), "k_trajectory": k_traj})

        losses = [r["val_loss"] for r in seed_runs]
        ppls = [r["val_ppl"] for r in seed_runs]
        summary[name] = {
            "params": params,
            "val_loss_mean": round(float(np.mean(losses)), 4),
            "val_loss_std": round(float(np.std(losses, ddof=1)), 4),
            "val_ppl_mean": round(float(np.mean(ppls)), 2),
            "val_ppl_std": round(float(np.std(ppls, ddof=1)), 2),
            "runs": seed_runs,
        }
        print(
            f"==> {name}: loss={summary[name]['val_loss_mean']:.4f} ± {summary[name]['val_loss_std']:.4f} | "
            f"PPL={summary[name]['val_ppl_mean']:.2f} ± {summary[name]['val_ppl_std']:.2f}\n",
            flush=True,
        )

    out = {
        "dataset": "Salesforce/wikitext (wikitext-2-raw-v1)",
        "layout": "3:1 (6 recurrent mixers + 2 RoPE Attn, BitLinear158 weights)",
        "hyperparams": {"layers": 8, "dim": 128, "heads": 4, "seq": seq, "bs": bs, "steps": steps, "seeds": seeds},
        "exp7_linspace_step0_hist": exp7_step0_hist,
        "corpus": meta,
        "total_time_s": round(time.time() - t_all, 1),
        "results": summary,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Concluído em {out['total_time_s']}s! Salvo em {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
