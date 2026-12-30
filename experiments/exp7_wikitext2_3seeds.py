#!/usr/bin/env python3
"""Experimento 7 — Validação Reprodutível em Corpus Público (WikiText-2-raw-v1, 3 Seeds)
Compara 4 arquiteturas de 8 camadas com RoPE em 3 seeds independentes (42, 123, 777):
  1. FP32 Transformer (8x Attn, RoPE)             -> 0% economia KV
  2. BitNet b1.58 Pure (8x Attn, RoPE)            -> 0% economia KV
  3. BTc-BitNet 1.5 · 1:1 (4 BTc1.5 + 4 Attn)     -> -50% KV Cache
  4. BTc-BitNet 1.5 · 3:1 (6 BTc1.5 + 2 Attn)     -> -75% KV Cache

Split oficial Salesforce/wikitext (wikitext-2-raw-v1):
  - Vocab BPE (top-2.048 do SmolLM2 BPE ajustado EXCLUSIVAMENTE no split train.txt — zero leakage)
  - Avaliação determinística em 122.880 tokens BPE não sobrepostos do split oficial val.txt
"""
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp5_bpe_and_mqar import BTc15SSMLayer, HybridRoPELM, get_lm_batch

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "wikitext2"
OUT_PATH = Path(__file__).resolve().parent.parent / "results" / "exp7_wikitext2_3seeds.json"


def load_wikitext2_bpe(vocab_size: int = 2048):
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M", local_files_only=True)
    # Tokeniza em blocos para evitar aviso de sequência longa e manter fidelidade exata
    def encode_file(p: Path) -> list[int]:
        ids = []
        lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        chunk = []
        for ln in lines:
            chunk.append(ln)
            if len(chunk) >= 64:
                ids.extend(tok.encode("\n".join(chunk) + "\n", add_special_tokens=False))
                chunk = []
        if chunk:
            ids.extend(tok.encode("\n".join(chunk) + "\n", add_special_tokens=False))
        return ids

    tr_raw = encode_file(DATA_DIR / "train.txt")
    va_raw = encode_file(DATA_DIR / "val.txt")

    # Vocab aprendido SOMENTE no treino (zero vazamento)
    top_toks = [t for t, _ in Counter(tr_raw).most_common(vocab_size - 1)]
    remap = {t: i + 1 for i, t in enumerate(top_toks)}

    tr_arr = np.array([remap.get(t, 0) for t in tr_raw], dtype=np.int64)
    va_arr = np.array([remap.get(t, 0) for t in va_raw], dtype=np.int64)
    unk_tr = float(np.mean(tr_arr == 0) * 100.0)
    unk_va = float(np.mean(va_arr == 0) * 100.0)
    print(
        f"WikiText-2 BPE pronto: train={len(tr_arr):,} tok (UNK={unk_tr:.1f}%), "
        f"val={len(va_arr):,} tok (UNK={unk_va:.1f}%), vocab={vocab_size}",
        flush=True,
    )
    return torch.from_numpy(tr_arr), torch.from_numpy(va_arr), {"train_tokens": len(tr_arr), "val_tokens": len(va_arr), "unk_train_pct": round(unk_tr, 2), "unk_val_pct": round(unk_va, 2)}


@torch.no_grad()
def eval_deterministic(model, va_data: torch.Tensor, vocab: int, seq: int = 128, bs: int = 24, max_batches: int = 40) -> tuple[float, float]:
    model.eval()
    stride = seq
    total_seqs = (len(va_data) - seq - 1) // stride
    n_seqs = min(total_seqs, max_batches * bs)
    losses = []
    for start in range(0, n_seqs, bs):
        end = min(start + bs, n_seqs)
        xs = [va_data[i * stride : i * stride + seq] for i in range(start, end)]
        ys = [va_data[i * stride + 1 : i * stride + seq + 1] for i in range(start, end)]
        xb = torch.stack(xs)
        yb = torch.stack(ys)
        lg = model(xb)
        losses.append(float(F.cross_entropy(lg.view(-1, vocab), yb.view(-1)).item()))
    m = float(np.mean(losses))
    return m, math.exp(m)


@torch.no_grad()
def collect_k_hist(model) -> dict[str, int]:
    counts: Counter = Counter()
    for m in model.modules():
        if isinstance(m, BTc15SSMLayer):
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
    configs = [
        ("FP32 Transformer (8x Attn, RoPE)", ["attn"] * 8, False, 0),
        ("BitNet b1.58 Pure (8x Attn, RoPE)", ["attn"] * 8, True, 0),
        ("BTc-BitNet 1.5 · 1:1 (-50% KV)", ["btc", "attn"] * 4, True, 50),
        ("BTc-BitNet 1.5 · 3:1 (-75% KV)", ["btc", "btc", "btc", "attn", "btc", "btc", "btc", "attn"], True, 75),
    ]

    summary = {}
    t_all = time.time()
    for name, layout, bitnet, kv_saved in configs:
        seed_runs = []
        k_agg: Counter = Counter()
        params = 0
        for sd in seeds:
            torch.manual_seed(sd)
            g = torch.Generator().manual_seed(sd)
            model = HybridRoPELM(vocab, layout=layout, dim=128, heads=4, bitnet=bitnet, max_seq=256)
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
            kh = collect_k_hist(model)
            for k, v in kh.items():
                k_agg[int(k)] += v
            print(f"  [{name:34s} | seed={sd:3d}] val_loss={vloss:.4f} | val_PPL={vppl:6.2f} | t={dt:5.1f}s", flush=True)
            seed_runs.append({"seed": sd, "val_loss": round(vloss, 4), "val_ppl": round(vppl, 2), "time_s": round(dt, 1), "k_hist": kh})

        losses = [r["val_loss"] for r in seed_runs]
        ppls = [r["val_ppl"] for r in seed_runs]
        summary[name] = {
            "params": params,
            "kv_saved_pct": kv_saved,
            "val_loss_mean": round(float(np.mean(losses)), 4),
            "val_loss_std": round(float(np.std(losses, ddof=1)), 4),
            "val_ppl_mean": round(float(np.mean(ppls)), 2),
            "val_ppl_std": round(float(np.std(ppls, ddof=1)), 2),
            "k_hist_sum_3seeds": {str(k): int(k_agg[k]) for k in sorted(k_agg)},
            "runs": seed_runs,
        }
        print(
            f"==> {name}: loss={summary[name]['val_loss_mean']:.4f} ± {summary[name]['val_loss_std']:.4f} | "
            f"PPL={summary[name]['val_ppl_mean']:.2f} ± {summary[name]['val_ppl_std']:.2f} | params={params:,}\n",
            flush=True,
        )

    out = {
        "dataset": "Salesforce/wikitext (wikitext-2-raw-v1)",
        "tokenizer": "HuggingFaceTB/SmolLM2-135M BPE (top-2048 fit on train only)",
        "hyperparams": {"layers": 8, "dim": 128, "heads": 4, "seq": seq, "bs": bs, "steps": steps, "tokens_per_seed": steps * bs * seq, "seeds": seeds},
        "corpus": meta,
        "total_time_s": round(time.time() - t_all, 1),
        "results": summary,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Concluído em {out['total_time_s']}s! Salvo em {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
