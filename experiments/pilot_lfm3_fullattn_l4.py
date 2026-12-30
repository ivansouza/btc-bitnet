#!/usr/bin/env python3
"""Bloco 2 (Decisivo para v0.5) na GPU NVIDIA L4:
Substitui camadas de FULL ATTENTION (Global) do LiquidAI/LFM3-1.7B mantendo todas as
5 camadas Sliding Attention (window=256) e 13 ShortConv intactas:
  - D1: 1/6 global substituída ([14])        -> -16,64% KV real em 128K
  - D3: 3/6 globais substituídas ([6,14,18]) -> -49,92% KV real em 128K (âncoras globais preservadas em 2, 10, 22)

Usa K_SHIFT multiescala CONGELADO (linspace(-1.8, 2.2), justificado pelo Exp. 8) + BitLinear158 + BTc 1.5-SSM.
Mede para Baseline vs. D1/D3:
  1. Perplexidade em 3 splits: FineWeb-Edu (EN in-domain), WikiText-2 (EN OOD), Wikipedia PT (PT OOD)
  2. Bytes REAIS medidos do past_key_values na GPU + latência de prefill em 4K e 16K tokens
  3. Recuperação Needle-in-a-Haystack (código de 6 dígitos) em 3 profundidades (15%, 50%, 85%) em 4K e 16K tokens
  4. Geração coerente ChatML em EN e PT
"""
import argparse
import copy
import gc
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.jit.script
def btc15_scan(u: torch.Tensor, alpha: torch.Tensor, v0: torch.Tensor, last_u0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, D = u.shape
    v = v0
    last_u = last_u0
    outs = torch.empty((B, T, D), device=u.device, dtype=torch.float32)
    for t in range(T):
        ut = u[:, t, :]
        same = (ut * last_u + 1.0) * 0.5
        eff_a = alpha * (0.5 + 0.5 * same)
        v = v + (ut - v) * eff_a
        last_u = ut
        outs[:, t, :] = v
    return outs, v, last_u


class BitLinear158(nn.Module):
    def __init__(self, in_f: int, out_f: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        x_norm = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        x_scale = x_norm.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        xq = torch.clamp(torch.round(x_norm * (127.0 / x_scale)), -128.0, 127.0) * (x_scale / 127.0)
        x_ste = x_norm + (xq - x_norm).detach()

        wf = self.weight.float()
        gamma = wf.abs().mean().clamp(min=1e-5)
        wq = torch.clamp(torch.round(wf / gamma), -1.0, 1.0) * gamma
        w_ste = wf + (wq - wf).detach()
        return F.linear(x_ste, w_ste).to(orig_dtype)


class Lfm3BTc15Operator(nn.Module):
    """Drop-in replacement para Lfm3Attention com K_SHIFT multiescala fixo (Exp. 8) e estado O(1)."""
    def __init__(self, hidden_size: int, is_attention_slot: bool = True, use_bitnet: bool = True, use_gate: bool = True):
        super().__init__()
        self.hidden_size = hidden_size
        self.is_attention_slot = is_attention_slot
        self.use_bitnet = use_bitnet
        self.use_gate = use_gate

        Lin = BitLinear158 if use_bitnet else (lambda a, b: nn.Linear(a, b, bias=False))
        self.in_proj = Lin(hidden_size, hidden_size)
        self.out_proj = Lin(hidden_size, hidden_size)
        if use_gate:
            self.gate_proj = Lin(hidden_size, hidden_size)

        # Banco multiescala fixo (constante de tempo em ROM — melhor resultado no Exp. 8)
        k_raw = torch.linspace(-1.8, 2.2, hidden_size)
        k_int = torch.round(1.0 + 5.0 * torch.sigmoid(k_raw))
        self.register_buffer("k_int", k_int.to(torch.int32))
        self.register_buffer("alpha", torch.pow(2.0, -k_int).float())
        self.out_scale = nn.Parameter(torch.ones(hidden_size) * 0.5)

        self._gen_v = None
        self._gen_last_u = None

    def reset_gen_state(self):
        self._gen_v = None
        self._gen_last_u = None

    def state_bytes(self) -> int:
        # Layout C99 auditado: int32 state (4B) + int8 last_u (1B) + uint8 k_shift (1B) = 6B/canal
        return self.hidden_size * 6

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        seq_idx=None,
        cache=None,
        **kwargs,
    ):
        B, T, D = hidden_states.shape
        orig_dtype = hidden_states.dtype

        u_pre = self.in_proj(hidden_states).float()
        u_hard = torch.where(u_pre >= -1e-5, torch.ones_like(u_pre), -torch.ones_like(u_pre))
        u_soft = torch.tanh(u_pre)
        u = u_soft + (u_hard - u_soft).detach()

        use_state = not self.training and (cache is not None or past_key_values is not None)
        if use_state and T == 1 and self._gen_v is not None and self._gen_v.shape[0] == B:
            v0 = self._gen_v.to(u.device)
            last_u0 = self._gen_last_u.to(u.device)
        else:
            v0 = torch.zeros(B, D, device=u.device, dtype=torch.float32)
            last_u0 = -torch.ones(B, D, device=u.device, dtype=torch.float32)

        S_f32, v_end, last_u_end = btc15_scan(u, self.alpha, v0, last_u0)
        if use_state:
            self._gen_v = v_end.detach()
            self._gen_last_u = last_u_end.detach()

        S = S_f32.to(orig_dtype)
        if self.use_gate:
            S = S * F.silu(self.gate_proj(hidden_states))
        out = self.out_proj(S) * self.out_scale.to(orig_dtype)

        if self.is_attention_slot:
            return out, None
        return out


def encode_text_file(tokenizer, path: Path, seq_len: int, need_chunks: int) -> tuple[torch.Tensor, int]:
    ids = []
    need_ids = need_chunks * (seq_len + 1)
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    buf = []
    for ln in lines:
        buf.append(ln)
        if len(buf) >= 64:
            ids.extend(tokenizer.encode("\n".join(buf) + "\n", add_special_tokens=False))
            buf = []
            if len(ids) >= need_ids:
                break
    if buf and len(ids) < need_ids:
        ids.extend(tokenizer.encode("\n".join(buf) + "\n", add_special_tokens=False))
    unique_tokens = len(ids)
    while len(ids) < need_ids:
        ids.extend(ids[:need_ids - len(ids)])
    return torch.tensor(ids[:need_ids], dtype=torch.long).view(need_chunks, seq_len + 1), unique_tokens


@torch.no_grad()
def eval_ppl(model, val_chunks: torch.Tensor, device: str, bs: int = 8) -> tuple[float, float]:
    model.eval()
    losses = []
    for i in range(0, len(val_chunks), bs):
        batch = val_chunks[i:i + bs].to(device)
        x, y = batch[:, :-1], batch[:, 1:]
        out = model(input_ids=x, use_cache=False)
        loss = F.cross_entropy(out.logits.float().reshape(-1, out.logits.size(-1)), y.reshape(-1))
        losses.append(float(loss.item()))
    m_loss = sum(losses) / len(losses)
    return m_loss, math.exp(m_loss)


def format_lfm3_chat(tokenizer, prompt: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        msgs = [{"role": "user", "content": prompt}]
        try:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    bos = tokenizer.bos_token or "<|startoftext|>"
    return f"{bos}<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>"


@torch.no_grad()
def sample_generation(model, tokenizer, device: str, prompt: str, max_new: int = 96, use_cache: bool = False) -> str:
    model.eval()
    for m in model.modules():
        if isinstance(m, Lfm3BTc15Operator):
            m.reset_gen_state()
    formatted = format_lfm3_chat(tokenizer, prompt)
    ids = tokenizer(formatted, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    out = model.generate(
        ids,
        max_new_tokens=max_new,
        do_sample=False,
        repetition_penalty=1.1,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=pad_id,
        use_cache=use_cache,
    )
    return tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()


def measure_kv_cache_bytes(past_key_values) -> dict:
    """Inspeciona tensores reais de past_key_values na GPU (compatível com Lfm3HybridCache e DynamicCache)."""
    seen = set()
    kv_bytes = 0
    conv_bytes = 0
    kv_layers_populated = 0

    def add_tensor(t, is_conv=False):
        nonlocal kv_bytes, conv_bytes
        if isinstance(t, torch.Tensor) and t.numel() > 0:
            pid = t.data_ptr()
            if pid not in seen:
                seen.add(pid)
                nb = t.numel() * t.element_size()
                if is_conv:
                    conv_bytes += nb
                else:
                    kv_bytes += nb
                return True
        return False

    if hasattr(past_key_values, "layers"):
        for lyr in past_key_values.layers:
            got_kv = False
            for attr in ("keys", "values", "key_cache", "value_cache"):
                v = getattr(lyr, attr, None)
                if isinstance(v, torch.Tensor):
                    if add_tensor(v, is_conv=False):
                        got_kv = True
                elif isinstance(v, (list, tuple)):
                    for item in v:
                        if add_tensor(item, is_conv=False):
                            got_kv = True
            if got_kv:
                kv_layers_populated += 1
            for attr in ("conv_states", "conv_state"):
                v = getattr(lyr, attr, None)
                if isinstance(v, torch.Tensor):
                    add_tensor(v, is_conv=True)
                elif isinstance(v, (list, tuple)):
                    for item in v:
                        add_tensor(item, is_conv=True)
    elif hasattr(past_key_values, "key_cache"):
        for k, v in zip(past_key_values.key_cache, past_key_values.value_cache):
            got = add_tensor(k, False) | add_tensor(v, False)
            if got:
                kv_layers_populated += 1
    elif isinstance(past_key_values, (list, tuple)):
        for item in past_key_values:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                got = add_tensor(item[0], False) | add_tensor(item[1], False)
                if got:
                    kv_layers_populated += 1

    return {
        "kv_bytes": kv_bytes,
        "kv_mib": round(kv_bytes / (1024 * 1024), 3),
        "conv_bytes": conv_bytes,
        "kv_layers_populated": kv_layers_populated,
    }


@torch.no_grad()
def benchmark_long_context(model, tokenizer, device: str, haystack_text: str, ctx_lens: list[int] = [4096, 16384]) -> dict:
    """Mede em 4K e 16K tokens:
      - bytes reais de past_key_values + latência de prefill (use_cache=True)
      - recuperação exata Needle-in-a-Haystack em 3 profundidades (15%, 50%, 85%)
    """
    model.eval()
    hay_ids = tokenizer.encode(haystack_text, add_special_tokens=False)
    while len(hay_ids) < max(ctx_lens) + 512:
        hay_ids = hay_ids + hay_ids

    btc_state_bytes = sum(m.state_bytes() for m in model.modules() if isinstance(m, Lfm3BTc15Operator))
    results = {}

    for ctx in ctx_lens:
        # 1) Medição real de KV Cache e prefill em ctx tokens
        for m in model.modules():
            if isinstance(m, Lfm3BTc15Operator):
                m.reset_gen_state()
        x_prefill = torch.tensor([hay_ids[:ctx]], dtype=torch.long, device=device)
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(input_ids=x_prefill, use_cache=True)
        torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t0) * 1000.0
        kv_info = measure_kv_cache_bytes(out.past_key_values)
        del out, x_prefill
        torch.cuda.empty_cache()

        # 2) Needle-in-a-Haystack em 3 profundidades (15%, 50%, 85%)
        depths = [0.15, 0.50, 0.85]
        codes = ["847291", "395164", "620483"] if ctx == 4096 else ["518394", "742906", "286157"]
        hits = 0
        trials = []
        for idx_d, (depth, code) in enumerate(zip(depths, codes)):
            tag = f"ORION-{ctx}-{idx_d+1}"
            needle = f"\n\n[ARCHIVAL RECORD] The secret 6-digit verification passcode for vault {tag} is {code}. Remember this exact code: {code}.\n\n"
            needle_ids = tokenizer.encode(needle, add_special_tokens=False)
            question = f"\n\nBased strictly on the archival record above, what is the 6-digit verification passcode for vault {tag}? Reply with ONLY the 6 digits."
            q_ids = tokenizer.encode(question, add_special_tokens=False)

            bos_str = f"{tokenizer.bos_token or '<|startoftext|>'}<|im_start|>user\n"
            eos_str = "<|im_end|>\n<|im_start|>assistant\n<think></think>"
            bos_ids = tokenizer.encode(bos_str, add_special_tokens=False)
            eos_ids = tokenizer.encode(eos_str, add_special_tokens=False)

            budget = ctx - len(bos_ids) - len(needle_ids) - len(q_ids) - len(eos_ids)
            pre_len = max(16, int(budget * depth))
            post_len = max(16, budget - pre_len)
            start_off = idx_d * 500
            pre_ids = hay_ids[start_off : start_off + pre_len]
            post_ids = hay_ids[start_off + pre_len : start_off + pre_len + post_len]
            full_ids = bos_ids + pre_ids + needle_ids + post_ids + q_ids + eos_ids

            for m in model.modules():
                if isinstance(m, Lfm3BTc15Operator):
                    m.reset_gen_state()
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            gen_out = model.generate(
                inp,
                max_new_tokens=14,
                do_sample=False,
                repetition_penalty=1.05,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=pad_id,
                use_cache=False,
            )
            ans = tokenizer.decode(gen_out[0][inp.shape[1]:], skip_special_tokens=True).strip()
            ok = code in ans
            hits += int(ok)
            trials.append({"depth": depth, "expected": code, "answer": ans[:80], "hit": ok})
            del inp, gen_out
            torch.cuda.empty_cache()

        results[str(ctx)] = {
            "prefill_ms": round(prefill_ms, 1),
            "kv_mib": kv_info["kv_mib"],
            "kv_bytes": kv_info["kv_bytes"],
            "kv_layers_populated": kv_info["kv_layers_populated"],
            "btc_state_kib": round(btc_state_bytes / 1024.0, 2),
            "needle_hits": hits,
            "needle_total": len(depths),
            "needle_acc_pct": round(100.0 * hits / len(depths), 1),
            "trials": trials,
        }
        print(
            f"  [LongCtx {ctx:5d}] prefill={prefill_ms:6.1f}ms | KV={kv_info['kv_mib']:6.2f} MiB "
            f"({kv_info['kv_layers_populated']} KV layers) | BTc_state={btc_state_bytes/1024:.1f} KiB | "
            f"Needle={hits}/{len(depths)} ({100*hits/len(depths):.1f}%)",
            flush=True,
        )
    return results


def run_experiment(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    t_global = time.time()
    print(f"=== Bloco 2 ({args.tag}) | layers={args.target_layers} | device={device} | dtype={dtype} ===", flush=True)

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
    layer_types = model.config.layer_types
    print(f"Target layers: {[(i, layer_types[i]) for i in target_layers]}", flush=True)
    for i in target_layers:
        assert layer_types[i] == "full_attention", f"Layer {i} is {layer_types[i]}, expected full_attention!"

    need_train_chunks = max(args.stage2_steps * args.s2_batch_size, args.cap_batches * args.s1_batch_size)
    train_chunks, unique_train_tok = encode_text_file(tok, Path(args.train_file), args.seq_len, need_train_chunks)
    fw_val_chunks, _ = encode_text_file(tok, Path(args.fw_val_file), args.seq_len, args.n_val)
    wt_val_chunks, _ = encode_text_file(tok, Path(args.wt_val_file), args.seq_len, args.n_val)
    pt_val_chunks, _ = encode_text_file(tok, Path(args.pt_val_file), args.seq_len, args.n_val)
    haystack_text = Path(args.fw_val_file).read_text(encoding="utf-8")

    # ---- Baseline (ou reaproveita baseline já medido no mesmo run/arquivo para economizar tempo!) ----
    baseline_cache = Path(args.baseline_cache) if args.baseline_cache else None
    if baseline_cache and baseline_cache.is_file():
        print(f"Reaproveitando baseline salvo em {baseline_cache}", flush=True)
        baseline = json.loads(baseline_cache.read_text(encoding="utf-8"))
    else:
        print("\n=== Medindo BASELINE intacto (PPL EN/OOD/PT + LongCtx 4K/16K + ChatML) ===", flush=True)
        b_fw_l, b_fw_p = eval_ppl(model, fw_val_chunks, device, bs=args.s1_batch_size)
        b_wt_l, b_wt_p = eval_ppl(model, wt_val_chunks, device, bs=args.s1_batch_size)
        b_pt_l, b_pt_p = eval_ppl(model, pt_val_chunks, device, bs=args.s1_batch_size)
        b_long = benchmark_long_context(model, tok, device, haystack_text, ctx_lens=[4096, 16384])
        prompt_en = "In two short sentences, explain why KV-cache memory grows with context length in Transformers."
        prompt_pt = "Explique em duas frases simples o que é quantização de modelos de linguagem."
        b_gen_en = sample_generation(model, tok, device, prompt_en, max_new=96, use_cache=False)
        b_gen_pt = sample_generation(model, tok, device, prompt_pt, max_new=96, use_cache=False)
        baseline = {
            "fineweb_val_ppl": round(b_fw_p, 3),
            "wikitext2_ood_ppl": round(b_wt_p, 3),
            "pt_wiki_ood_ppl": round(b_pt_p, 3),
            "long_context": b_long,
            "gen_en": b_gen_en,
            "gen_pt": b_gen_pt,
        }
        if baseline_cache:
            baseline_cache.parent.mkdir(parents=True, exist_ok=True)
            baseline_cache.write_text(json.dumps(baseline, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[BASELINE] FW={b_fw_p:.3f} | WT2={b_wt_p:.3f} | PT={b_pt_p:.3f}", flush=True)

    # ---- Estágio 1: MSE + Cosine isolado por camada global ----
    print(f"\n=== ESTÁGIO 1 ({args.tag}): MSE + Cosine ({args.stage1_steps} steps/layer) ===", flush=True)
    captured_in = {idx: [] for idx in target_layers}
    captured_out = {idx: [] for idx in target_layers}
    hooks = []

    def make_cap(layer_idx):
        def hook(module, inputs, kwargs, output):
            hidden_states = inputs[0] if inputs else kwargs["hidden_states"]
            activations = output[0] if isinstance(output, tuple) else output
            captured_in[layer_idx].append(hidden_states.detach().cpu())
            captured_out[layer_idx].append(activations.detach().cpu())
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
                print(f"  [Global L{idx:02d} · step {step:3d}/{args.stage1_steps}] mse={mse.item():.5f} | cos={cos.item():.4f} | t={time.time()-t0:.1f}s", flush=True)
        btc_op.eval()
        layer.self_attn = btc_op
        new_ops[idx] = btc_op
        captured_in[idx].clear()
        captured_out[idx].clear()

    _, s1_fw_p = eval_ppl(model, fw_val_chunks, device, bs=args.s1_batch_size)
    _, s1_wt_p = eval_ppl(model, wt_val_chunks, device, bs=args.s1_batch_size)
    _, s1_pt_p = eval_ppl(model, pt_val_chunks, device, bs=args.s1_batch_size)
    print(f"[PÓS-S1 {args.tag}] FW={s1_fw_p:.3f} | WT2={s1_wt_p:.3f} | PT={s1_pt_p:.3f}", flush=True)

    # ---- Estágio 2: Destilação Online Top-64 KL ----
    s2_tokens = args.stage2_steps * args.s2_batch_size * args.seq_len
    print(f"\n=== ESTÁGIO 2 ({args.tag}): Online Top-64 KL ({s2_tokens:,} tokens únicos FineWeb-Edu) ===", flush=True)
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
            print(f"  [{args.tag} S2 step {step:3d}/{args.stage2_steps}] top64_KL={kl.item():.4f} | t={time.time()-t0:.1f}s", flush=True)

    # Libera teacher ANTES de medir 4K/16K para máxima folga de VRAM!
    del teacher, opt2, sched2
    gc.collect()
    torch.cuda.empty_cache()

    _, s2_fw_p = eval_ppl(model, fw_val_chunks, device, bs=args.s1_batch_size)
    _, s2_wt_p = eval_ppl(model, wt_val_chunks, device, bs=args.s1_batch_size)
    _, s2_pt_p = eval_ppl(model, pt_val_chunks, device, bs=args.s1_batch_size)
    print(f"\n[PÓS-S2 {args.tag}] FW={s2_fw_p:.3f} | WT2={s2_wt_p:.3f} | PT={s2_pt_p:.3f}", flush=True)

    s2_long = benchmark_long_context(model, tok, device, haystack_text, ctx_lens=[4096, 16384])

    prompt_en = "In two short sentences, explain why KV-cache memory grows with context length in Transformers."
    prompt_pt = "Explique em duas frases simples o que é quantização de modelos de linguagem."
    s2_gen_en = sample_generation(model, tok, device, prompt_en, max_new=96, use_cache=False)
    s2_gen_pt = sample_generation(model, tok, device, prompt_pt, max_new=96, use_cache=False)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "tag": args.tag,
        "model": args.model,
        "target_global_layers": target_layers,
        "global_replaced": f"{len(target_layers)}/6",
        "frozen_k_multiscale": True,
        "elapsed_sec": round(time.time() - t_global, 1),
        "config_run": {
            "seq_len": args.seq_len,
            "stage1_steps": args.stage1_steps,
            "stage2_steps": args.stage2_steps,
            "stage2_tokens_seen": s2_tokens,
            "n_val_chunks": args.n_val,
        },
        "baseline": baseline,
        "post_stage1_mse": {
            "fineweb_val_ppl": round(s1_fw_p, 3),
            "fineweb_delta_pct": round((s1_fw_p / baseline["fineweb_val_ppl"] - 1.0) * 100.0, 2),
            "wikitext2_ood_ppl": round(s1_wt_p, 3),
            "wikitext2_ood_delta_pct": round((s1_wt_p / baseline["wikitext2_ood_ppl"] - 1.0) * 100.0, 2),
            "pt_wiki_ood_ppl": round(s1_pt_p, 3),
            "pt_wiki_ood_delta_pct": round((s1_pt_p / baseline["pt_wiki_ood_ppl"] - 1.0) * 100.0, 2),
        },
        "post_stage2_kl": {
            "fineweb_val_ppl": round(s2_fw_p, 3),
            "fineweb_delta_pct": round((s2_fw_p / baseline["fineweb_val_ppl"] - 1.0) * 100.0, 2),
            "wikitext2_ood_ppl": round(s2_wt_p, 3),
            "wikitext2_ood_delta_pct": round((s2_wt_p / baseline["wikitext2_ood_ppl"] - 1.0) * 100.0, 2),
            "pt_wiki_ood_ppl": round(s2_pt_p, 3),
            "pt_wiki_ood_delta_pct": round((s2_pt_p / baseline["pt_wiki_ood_ppl"] - 1.0) * 100.0, 2),
            "long_context": s2_long,
            "gen_en": s2_gen_en,
            "gen_pt": s2_gen_pt,
        },
    }
    (out_dir / "pilot_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Relatório salvo em {out_dir / 'pilot_report.json'}", flush=True)


def run_smoke_test():
    torch.manual_seed(0)
    op = Lfm3BTc15Operator(hidden_size=128, is_attention_slot=True, use_bitnet=True, use_gate=True)
    x = torch.randn(2, 32, 128, requires_grad=True)
    y, _ = op(x)
    assert y.shape == (2, 32, 128)
    y.pow(2).mean().backward()
    assert op.in_proj.weight.grad is not None and op.out_proj.weight.grad is not None
    # Parity check: TorchScript prefill vs step-by-step O(1) decode
    op.eval()
    op.reset_gen_state()
    xe = torch.randn(1, 16, 128)
    with torch.no_grad():
        yf, _ = op(xe)
        op.reset_gen_state()
        p0, _ = op(xe[:, :8, :], past_key_values=object())
        steps = [p0]
        for t in range(8, 16):
            st, _ = op(xe[:, t:t+1, :], past_key_values=object())
            steps.append(st)
        ys = torch.cat(steps, dim=1)
    err = float((yf - ys).abs().max().item())
    assert err < 1e-5, f"Parity mismatch: {err}"
    print(f"SMOKE_TEST_FULLATTN_OK (TorchScript scan + O(1) parity max_err={err:.2e})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--tag", default="D1")
    ap.add_argument("--model", default="LiquidAI/LFM3-1.7B")
    ap.add_argument("--target-layers", default="14")
    ap.add_argument("--train-file", default="wikitext2/fineweb_train.txt")
    ap.add_argument("--fw-val-file", default="wikitext2/ood_val.txt")
    ap.add_argument("--wt-val-file", default="wikitext2/val.txt")
    ap.add_argument("--pt-val-file", default="wikitext2/pt_val.txt")
    ap.add_argument("--baseline-cache", default="out_l4_fullattn/baseline_cache.json")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--s1-batch-size", type=int, default=8)
    ap.add_argument("--cap-batches", type=int, default=48)
    ap.add_argument("--stage1-steps", type=int, default=400)
    ap.add_argument("--stage1-lr", type=float, default=3e-3)
    ap.add_argument("--s2-batch-size", type=int, default=12)
    ap.add_argument("--stage2-steps", type=int, default=200)
    ap.add_argument("--stage2-lr", type=float, default=5e-4)
    ap.add_argument("--n-val", type=int, default=32)
    ap.add_argument("--out-dir", default="out_l4_fullattn/D1")
    args = ap.parse_args()
    if args.smoke_test:
        run_smoke_test()
    else:
        run_experiment(args)


if __name__ == "__main__":
    main()
