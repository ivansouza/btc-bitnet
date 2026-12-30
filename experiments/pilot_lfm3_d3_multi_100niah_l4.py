#!/usr/bin/env python3
"""Rodada v0.6 na GPU NVIDIA L4:
  1. D3-Multi (camadas globais 6, 14, 18 · 3/6 = -49,4% KV real @ 16K) destilado em corpus
     multilíngue (43,5% EN FineWeb-Edu + 46,7% PT Wikipedia disjunto + 9,8% código)
     + validação robusta de recuperação Needle-in-a-Haystack (até 50 testes em 4K + 50 testes em 16K = 100 testes!)
     + PPL em FineWeb-Edu (EN), WikiText-2 (EN OOD) e Wikipedia PT (PT OOD intocado)
  2. D1-LowLR (camada global 14 · 1/6) com lr=1.5e-4 para esclarecer a oscilação do D1 anterior.
"""
import argparse
import copy
import gc
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_lfm3_fullattn_l4 import (
    Lfm3BTc15Operator,
    encode_text_file,
    eval_ppl,
    measure_kv_cache_bytes,
    sample_generation,
)


@torch.no_grad()
def run_niah_suite(model, tokenizer, device: str, haystack_text: str, ctx: int, n_trials: int, use_cache: bool, seed: int = 2026, progress_file: Path | None = None) -> dict:
    """Executa n_trials testes independentes de Needle-in-a-Haystack com retomada incremental por trial."""
    model.eval()
    rng = random.Random(seed + ctx)
    hay_ids = tokenizer.encode(haystack_text, add_special_tokens=False)
    while len(hay_ids) < ctx * 3 + 2048:
        hay_ids = hay_ids + hay_ids
    max_off = max(1, len(hay_ids) - ctx - 256)

    bos_ids = tokenizer.encode(f"{tokenizer.bos_token or '<|startoftext|>'}<|im_start|>user\n", add_special_tokens=False)
    eos_ids = tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n<think></think>", add_special_tokens=False)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # Pré-gera os n_trials deterministicamente para permitir retomada exata
    specs = []
    for i in range(n_trials):
        depth = 0.05 + 0.90 * (i / max(1, n_trials - 1)) if n_trials > 1 else 0.50
        code = f"{rng.randint(100000, 999999)}"
        off = rng.randint(0, max_off)
        specs.append((i, depth, code, off))

    done_records = []
    if progress_file and progress_file.is_file():
        try:
            saved = json.loads(progress_file.read_text(encoding="utf-8"))
            if saved.get("ctx") == ctx and saved.get("n_trials") == n_trials:
                done_records = saved.get("records", [])
                print(f"    [NIAH {ctx}] Retomando a partir de {len(done_records)}/{n_trials} trials salvos!", flush=True)
        except Exception:
            done_records = []

    t0 = time.time()
    for i, depth, code, off in specs[len(done_records):]:
        tag = f"V{ctx}-{i+1:03d}"
        needle = f"\n\n[ARCHIVAL RECORD] The secret 6-digit verification passcode for vault {tag} is {code}. Remember this exact code: {code}.\n\n"
        question = f"\n\nBased strictly on the archival record above, what is the 6-digit verification passcode for vault {tag}? Reply with ONLY the 6 digits."
        needle_ids = tokenizer.encode(needle, add_special_tokens=False)
        q_ids = tokenizer.encode(question, add_special_tokens=False)

        budget = ctx - len(bos_ids) - len(needle_ids) - len(q_ids) - len(eos_ids)
        pre_len = max(16, int(budget * depth))
        post_len = max(16, budget - pre_len)
        full_ids = bos_ids + hay_ids[off : off + pre_len] + needle_ids + hay_ids[off + pre_len : off + pre_len + post_len] + q_ids + eos_ids

        for m in model.modules():
            if isinstance(m, Lfm3BTc15Operator):
                m.reset_gen_state()

        inp = torch.tensor([full_ids], dtype=torch.long, device=device)
        gen_out = model.generate(
            inp,
            max_new_tokens=6,
            do_sample=False,
            repetition_penalty=1.05,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=pad_id,
            use_cache=use_cache,
        )
        ans = tokenizer.decode(gen_out[0][inp.shape[1]:], skip_special_tokens=True).strip()
        ok = code in ans
        done_records.append({"trial": i + 1, "depth": round(depth, 3), "expected": code, "answer": ans[:60], "hit": ok})
        del inp, gen_out
        if progress_file:
            tmp = progress_file.with_suffix(".tmp")
            tmp.write_text(json.dumps({"ctx": ctx, "n_trials": n_trials, "records": done_records}), encoding="utf-8")
            tmp.replace(progress_file)
        if len(done_records) % 5 == 0 or len(done_records) == n_trials:
            torch.cuda.empty_cache()
            hits_now = sum(1 for r in done_records if r["hit"])
            print(f"    [NIAH {ctx} · {len(done_records):2d}/{n_trials}] hits={hits_now}/{len(done_records)} ({100*hits_now/len(done_records):.1f}%) | t={time.time()-t0:.1f}s", flush=True)

    hits = sum(1 for r in done_records if r["hit"])
    by_bucket = {"early(5-35%)": [0, 0], "mid(35-65%)": [0, 0], "late(65-95%)": [0, 0]}
    sample_failures = []
    for r in done_records:
        bkey = "early(5-35%)" if r["depth"] < 0.35 else ("mid(35-65%)" if r["depth"] < 0.65 else "late(65-95%)")
        by_bucket[bkey][0] += int(r["hit"])
        by_bucket[bkey][1] += 1
        if not r["hit"] and len(sample_failures) < 5:
            sample_failures.append(r)

    z = 1.95996
    p = hits / n_trials
    denom = 1.0 + z * z / n_trials
    center = (p + z * z / (2 * n_trials)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n_trials)) / n_trials)) / denom
    ci_low = max(0.0, (center - half) * 100.0)
    ci_high = min(100.0, (center + half) * 100.0)

    return {
        "ctx": ctx,
        "use_cache": use_cache,
        "hits": hits,
        "total": n_trials,
        "acc_pct": round(100.0 * p, 2),
        "wilson_95_ci_pct": [round(ci_low, 1), round(ci_high, 1)],
        "by_depth_bucket": {k: f"{v[0]}/{v[1]}" for k, v in by_bucket.items()},
        "elapsed_sec": round(time.time() - t0, 1),
        "sample_failures": sample_failures,
    }


def run_experiment(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    t_global = time.time()
    print(f"=== v0.6 L4 ({args.tag}) | layers={args.target_layers} | lr={args.stage2_lr} | steps={args.stage2_steps} ===", flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    hf_tok = os.environ.get("HF_TOKEN") or None
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, token=hf_tok)
    if tok.eos_token_id is None:
        tok.eos_token_id = tok.pad_token_id or 0

    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, trust_remote_code=True, token=hf_tok).to(device)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, trust_remote_code=True, token=hf_tok).to(device)
    model.eval()

    target_layers = [int(x.strip()) for x in args.target_layers.split(",") if x.strip()]
    need_train_chunks = max(args.stage2_steps * args.s2_batch_size, args.cap_batches * args.s1_batch_size)
    train_chunks, unique_train_tok = encode_text_file(tok, Path(args.train_file), args.seq_len, need_train_chunks)
    fw_val_chunks, _ = encode_text_file(tok, Path(args.fw_val_file), args.seq_len, args.n_val)
    wt_val_chunks, _ = encode_text_file(tok, Path(args.wt_val_file), args.seq_len, args.n_val)
    pt_val_chunks, _ = encode_text_file(tok, Path(args.pt_val_file), args.seq_len, args.n_val)
    haystack_text = Path(args.fw_val_file).read_text(encoding="utf-8")

    # Baseline PPL (rápido, ~5s)
    _, b_fw_p = eval_ppl(model, fw_val_chunks, device, bs=args.s1_batch_size)
    _, b_wt_p = eval_ppl(model, wt_val_chunks, device, bs=args.s1_batch_size)
    _, b_pt_p = eval_ppl(model, pt_val_chunks, device, bs=args.s1_batch_size)
    print(f"[BASELINE] FW={b_fw_p:.3f} | WT2={b_wt_p:.3f} | PT={b_pt_p:.3f} | unique_train_tok={unique_train_tok:,}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_pt = out_dir / "stage2_swapped_ops.pt"
    ckpt_meta = out_dir / "stage2_meta.json"
    s2_tokens = args.stage2_steps * args.s2_batch_size * args.seq_len

    if ckpt_pt.is_file() and ckpt_meta.is_file():
        print(f"=== Retomando checkpoint Estágio 2 salvo em {ckpt_pt}! ===", flush=True)
        sd_all = torch.load(ckpt_pt, map_location=device)
        for idx in target_layers:
            layer = model.model.layers[idx]
            btc_op = Lfm3BTc15Operator(hidden_size=model.config.hidden_size, is_attention_slot=True, use_bitnet=True, use_gate=True).to(device=device, dtype=dtype)
            btc_op.load_state_dict(sd_all["ops"][str(idx)])
            btc_op.eval()
            layer.self_attn = btc_op
            if hasattr(layer, "post_operator_norm") and str(idx) in sd_all.get("norms", {}):
                layer.post_operator_norm.load_state_dict(sd_all["norms"][str(idx)])
        meta_s2 = json.loads(ckpt_meta.read_text(encoding="utf-8"))
        s1_fw_p, s1_wt_p, s1_pt_p = meta_s2["s1_fw_p"], meta_s2["s1_wt_p"], meta_s2["s1_pt_p"]
        s2_fw_p, s2_wt_p, s2_pt_p = meta_s2["s2_fw_p"], meta_s2["s2_wt_p"], meta_s2["s2_pt_p"]
    else:
        # Estágio 1: MSE + Cosine
        captured_in = {idx: [] for idx in target_layers}
        captured_out = {idx: [] for idx in target_layers}
        hooks = []
        def make_cap(layer_idx):
            def hook(module, inputs, kwargs, output):
                hs = inputs[0] if inputs else kwargs["hidden_states"]
                act = output[0] if isinstance(output, tuple) else output
                captured_in[layer_idx].append(hs.detach().cpu())
                captured_out[layer_idx].append(act.detach().cpu())
            return hook
        try:
            for idx in target_layers:
                hooks.append(model.model.layers[idx].self_attn.register_forward_hook(make_cap(idx), with_kwargs=True))
            n_cap = min(len(train_chunks) // args.s1_batch_size, args.cap_batches)
            with torch.no_grad():
                for b in range(n_cap):
                    x = train_chunks[b * args.s1_batch_size:(b + 1) * args.s1_batch_size, :-1].to(device)
                    model(input_ids=x, use_cache=False)
        finally:
            for h in hooks:
                h.remove()

        teacher = copy.deepcopy(model).to(device=device, dtype=dtype)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

        new_ops = {}
        for idx in target_layers:
            layer = model.model.layers[idx]
            btc_op = Lfm3BTc15Operator(hidden_size=model.config.hidden_size, is_attention_slot=True, use_bitnet=True, use_gate=True).to(device=device, dtype=dtype)
            X_list, Y_list = captured_in[idx], captured_out[idx]
            opt1 = torch.optim.AdamW(btc_op.parameters(), lr=args.stage1_lr, weight_decay=0.01)
            sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=args.stage1_steps)
            t0 = time.time()
            btc_op.train()
            for step in range(1, args.stage1_steps + 1):
                bi = (step - 1) % len(X_list)
                xb = X_list[bi].to(device=device, dtype=dtype)
                yb = Y_list[bi].to(device=device, dtype=dtype)
                pred = btc_op(xb)[0]
                mse = F.mse_loss(pred.float(), yb.float())
                cos = F.cosine_similarity(pred.float(), yb.float(), dim=-1).mean()
                loss1 = mse + 0.25 * (1.0 - cos)
                opt1.zero_grad()
                loss1.backward()
                torch.nn.utils.clip_grad_norm_(btc_op.parameters(), 1.0)
                opt1.step()
                sched1.step()
                if step in (1, args.stage1_steps // 2, args.stage1_steps):
                    print(f"  [L{idx:02d} S1 {step:3d}/{args.stage1_steps}] mse={mse.item():.5f} | cos={cos.item():.4f} | t={time.time()-t0:.1f}s", flush=True)
            btc_op.eval()
            layer.self_attn = btc_op
            new_ops[idx] = btc_op
            captured_in[idx].clear()
            captured_out[idx].clear()

        _, s1_fw_p = eval_ppl(model, fw_val_chunks, device, bs=args.s1_batch_size)
        _, s1_wt_p = eval_ppl(model, wt_val_chunks, device, bs=args.s1_batch_size)
        _, s1_pt_p = eval_ppl(model, pt_val_chunks, device, bs=args.s1_batch_size)
        print(f"[PÓS-S1 {args.tag}] FW={s1_fw_p:.3f} | WT2={s1_wt_p:.3f} | PT={s1_pt_p:.3f}", flush=True)

        # Estágio 2: Online Top-64 KL Multilíngue
        for p in model.parameters():
            p.requires_grad_(False)
        train_params = []
        for idx in target_layers:
            layer = model.model.layers[idx]
            for p in new_ops[idx].parameters():
                p.requires_grad_(True)
                train_params.append(p)
            if hasattr(layer, "post_operator_norm"):
                for p in layer.post_operator_norm.parameters():
                    p.requires_grad_(True)
                    train_params.append(p)

        opt2 = torch.optim.AdamW(train_params, lr=args.stage2_lr, weight_decay=0.01)
        warmup = min(20, max(5, args.stage2_steps // 10))
        def lr_lambda(st):
            if st < warmup:
                return float(st + 1) / float(warmup)
            prog = float(st - warmup) / float(max(1, args.stage2_steps - warmup))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lr_lambda)

        n_s2_avail = len(train_chunks) // args.s2_batch_size
        t0 = time.time()
        for step in range(1, args.stage2_steps + 1):
            model.train()
            bi = (step - 1) % n_s2_avail
            xb = train_chunks[bi * args.s2_batch_size:(bi + 1) * args.s2_batch_size, :-1].to(device)
            with torch.no_grad():
                t_lg = teacher(input_ids=xb, use_cache=False).logits.float()
                t_vals, t_idxs = torch.topk(t_lg, k=64, dim=-1)
                t_prob = F.softmax(t_vals, dim=-1)
                del t_lg
            s_lg = model(input_ids=xb, use_cache=False).logits.float()
            s_top = torch.gather(F.log_softmax(s_lg, dim=-1), -1, t_idxs)
            kl = F.kl_div(s_top, t_prob, reduction="batchmean")
            opt2.zero_grad()
            kl.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt2.step()
            sched2.step()
            if step in (1, args.stage2_steps // 2, args.stage2_steps) or step % 50 == 0:
                print(f"  [{args.tag} S2 {step:3d}/{args.stage2_steps}] top64_KL={kl.item():.4f} | t={time.time()-t0:.1f}s", flush=True)

        del teacher, opt2, sched2
        gc.collect()
        torch.cuda.empty_cache()

        _, s2_fw_p = eval_ppl(model, fw_val_chunks, device, bs=args.s1_batch_size)
        _, s2_wt_p = eval_ppl(model, wt_val_chunks, device, bs=args.s1_batch_size)
        _, s2_pt_p = eval_ppl(model, pt_val_chunks, device, bs=args.s1_batch_size)
        print(f"\n[PÓS-S2 {args.tag}] FW={s2_fw_p:.3f} ({(s2_fw_p/b_fw_p-1)*100:+.2f}%) | WT2={s2_wt_p:.3f} ({(s2_wt_p/b_wt_p-1)*100:+.2f}%) | PT={s2_pt_p:.3f} ({(s2_pt_p/b_pt_p-1)*100:+.2f}%)", flush=True)

        # Salva checkpoint atômico IMEDIATAMENTE antes da bateria NIAH (100% à prova de Spot!)
        tmp_pt = ckpt_pt.with_suffix(".pt.tmp")
        torch.save({
            "ops": {str(idx): new_ops[idx].state_dict() for idx in target_layers},
            "norms": {str(idx): model.model.layers[idx].post_operator_norm.state_dict() for idx in target_layers if hasattr(model.model.layers[idx], "post_operator_norm")},
        }, tmp_pt)
        tmp_pt.replace(ckpt_pt)
        ckpt_meta.write_text(json.dumps({
            "s1_fw_p": s1_fw_p, "s1_wt_p": s1_wt_p, "s1_pt_p": s1_pt_p,
            "s2_fw_p": s2_fw_p, "s2_wt_p": s2_wt_p, "s2_pt_p": s2_pt_p,
        }, indent=2), encoding="utf-8")
        print(f"Checkpoint S2 salvo em {ckpt_pt}", flush=True)

    # Medição real de KV Cache em 16K
    hay_ids = tok.encode(haystack_text, add_special_tokens=False)
    while len(hay_ids) < 16384:
        hay_ids = hay_ids + hay_ids
    for m in model.modules():
        if isinstance(m, Lfm3BTc15Operator):
            m.reset_gen_state()
    x16 = torch.tensor([hay_ids[:16384]], dtype=torch.long, device=device)
    with torch.no_grad():
        o16 = model(input_ids=x16, use_cache=True)
    kv16 = measure_kv_cache_bytes(o16.past_key_values)
    del o16, x16
    torch.cuda.empty_cache()

    niah = {}
    if args.niah_4k > 0 or args.niah_16k > 0:
        print("\n=== Sondando use_cache=True para NIAH rápido ===", flush=True)
        probe = run_niah_suite(model, tok, device, haystack_text, ctx=4096, n_trials=3, use_cache=True, seed=999)
        fast_cache_ok = (probe["hits"] == 3)
        print(f"Probe use_cache=True: {probe['hits']}/3 -> usando use_cache={fast_cache_ok}", flush=True)

        n4 = args.niah_4k if fast_cache_ok else min(args.niah_4k, 30)
        n16 = args.niah_16k if fast_cache_ok else min(args.niah_16k, 20)
        if n4 > 0:
            print(f"\n=== Rodando NIAH 4K ({n4} trials, use_cache={fast_cache_ok}) ===", flush=True)
            niah["4096"] = run_niah_suite(model, tok, device, haystack_text, ctx=4096, n_trials=n4, use_cache=fast_cache_ok, seed=2026, progress_file=out_dir / "niah_4k_progress.json")
        if n16 > 0:
            print(f"\n=== Rodando NIAH 16K ({n16} trials, use_cache={fast_cache_ok}) ===", flush=True)
            niah["16384"] = run_niah_suite(model, tok, device, haystack_text, ctx=16384, n_trials=n16, use_cache=fast_cache_ok, seed=2026, progress_file=out_dir / "niah_16k_progress.json")

    prompt_en = "In two short sentences, explain why KV-cache memory grows with context length in Transformers."
    prompt_pt = "Explique em duas frases simples o que é quantização de modelos de linguagem."
    gen_en = sample_generation(model, tok, device, prompt_en, max_new=96, use_cache=False)
    gen_pt = sample_generation(model, tok, device, prompt_pt, max_new=96, use_cache=False)

    report = {
        "tag": args.tag,
        "model": args.model,
        "target_global_layers": target_layers,
        "global_replaced": f"{len(target_layers)}/6",
        "train_file": args.train_file,
        "elapsed_sec": round(time.time() - t_global, 1),
        "config_run": {
            "stage1_steps": args.stage1_steps,
            "stage2_steps": args.stage2_steps,
            "stage2_lr": args.stage2_lr,
            "stage2_tokens_seen": s2_tokens,
        },
        "baseline_ppl": {"fineweb_en": round(b_fw_p, 3), "wikitext2_ood": round(b_wt_p, 3), "wikipedia_pt_ood": round(b_pt_p, 3)},
        "post_stage1_ppl": {"fineweb_en": round(s1_fw_p, 3), "wikitext2_ood": round(s1_wt_p, 3), "wikipedia_pt_ood": round(s1_pt_p, 3)},
        "post_stage2": {
            "fineweb_en": round(s2_fw_p, 3),
            "fineweb_delta_pct": round((s2_fw_p / b_fw_p - 1.0) * 100.0, 2),
            "wikitext2_ood": round(s2_wt_p, 3),
            "wikitext2_delta_pct": round((s2_wt_p / b_wt_p - 1.0) * 100.0, 2),
            "wikipedia_pt_ood": round(s2_pt_p, 3),
            "wikipedia_pt_delta_pct": round((s2_pt_p / b_pt_p - 1.0) * 100.0, 2),
            "kv16_mib": kv16["kv_mib"],
            "kv16_layers": kv16["kv_layers_populated"],
            "niah": niah,
            "gen_en": gen_en,
            "gen_pt": gen_pt,
        },
    }
    (out_dir / "pilot_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Salvo em {out_dir / 'pilot_report.json'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="D3_Multi")
    ap.add_argument("--model", default="LiquidAI/LFM3-1.7B")
    ap.add_argument("--target-layers", default="6,14,18")
    ap.add_argument("--train-file", default="wikitext2/multilingual_train.txt")
    ap.add_argument("--fw-val-file", default="wikitext2/ood_val.txt")
    ap.add_argument("--wt-val-file", default="wikitext2/val.txt")
    ap.add_argument("--pt-val-file", default="wikitext2/pt_val.txt")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--s1-batch-size", type=int, default=8)
    ap.add_argument("--cap-batches", type=int, default=48)
    ap.add_argument("--stage1-steps", type=int, default=400)
    ap.add_argument("--stage1-lr", type=float, default=3e-3)
    ap.add_argument("--s2-batch-size", type=int, default=12)
    ap.add_argument("--stage2-steps", type=int, default=250)
    ap.add_argument("--stage2-lr", type=float, default=5e-4)
    ap.add_argument("--n-val", type=int, default=32)
    ap.add_argument("--niah-4k", type=int, default=50)
    ap.add_argument("--niah-16k", type=int, default=50)
    ap.add_argument("--out-dir", default="out_l4_v06/D3_Multi")
    args = ap.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
