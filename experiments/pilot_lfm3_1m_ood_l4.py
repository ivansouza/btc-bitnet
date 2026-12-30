#!/usr/bin/env python3
"""Experimento decisivo (~1M tokens online KL) na GPU NVIDIA L4 (24 GB VRAM):
Substitui TODAS as 5 camadas Sliding Attention (4, 8, 12, 16, 20 — 45,5% da atenção/KV Cache)
do LiquidAI/LFM3-1.7B por BTc 1.5-SSM + BitNet 1.58:
  - Treino/Destilação: ~1,07M de tokens ÚNICOS e diversos do FineWeb-Edu (online KL sem repetição)
  - Validação in-domain: FineWeb-Edu (artigos 100% disjuntos)
  - Validação OOD estrita: WikiText-2 (100% intocado no Estágio 1 e Estágio 2)
  - Curva de aprendizado registrada em 0, 307k, 614k e 1,075M tokens
  - Geração PT e EN corrigida com ChatML oficial do LFM3 (+ fallback automático se use_cache falhar no baseline)
"""
import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class BitLinear158(nn.Module):
    """Projeção linear ternária BitNet b1.58 ({-1, 0, +1} * gamma + INT8 act via STE)."""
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
    """Drop-in replacement para Lfm3Attention (retorna (tensor, None)) com estado O(1)."""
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
        self.k_raw = nn.Parameter(torch.linspace(-2.0, 2.0, hidden_size))
        self.out_scale = nn.Parameter(torch.ones(hidden_size) * 0.5)

        self._gen_v = None
        self._gen_last_u = None

    def reset_gen_state(self):
        self._gen_v = None
        self._gen_last_u = None

    @torch.no_grad()
    def k_histogram(self) -> dict:
        k_cont = 1.0 + 5.0 * torch.sigmoid(self.k_raw.float())
        ks = torch.round(k_cont).to(torch.int32).cpu().tolist()
        return {str(k): ks.count(k) for k in sorted(set(ks))}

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

        k_cont = 1.0 + 5.0 * torch.sigmoid(self.k_raw.float())
        k_int = torch.round(k_cont)
        alpha = torch.pow(2.0, -(k_cont + (k_int - k_cont).detach()))

        use_state = not self.training and (cache is not None or past_key_values is not None)
        if use_state and T == 1 and self._gen_v is not None and self._gen_v.shape[0] == B:
            v = self._gen_v.to(u.device)
            last_u = self._gen_last_u.to(u.device)
        else:
            v = torch.zeros(B, D, device=u.device, dtype=torch.float32)
            last_u = -torch.ones(B, D, device=u.device, dtype=torch.float32)

        outs = []
        for t in range(T):
            ut = u[:, t, :]
            same = (ut * last_u + 1.0) * 0.5
            eff_a = alpha * (0.5 + 0.5 * same)
            v = v + (ut - v) * eff_a
            last_u = ut
            outs.append(v)

        if use_state:
            self._gen_v = v.detach()
            self._gen_last_u = last_u.detach()

        S = torch.stack(outs, dim=1).to(orig_dtype)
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
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    bos = tokenizer.bos_token or "<|startoftext|>"
    return f"{bos}<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>"


@torch.no_grad()
def sample_generation(model, tokenizer, device: str, prompt: str, max_new: int = 96, use_cache: bool = True) -> str:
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


def run_experiment(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    t_global = time.time()
    print(f"Device={device} | dtype={dtype} | model={args.model} | target_layers={args.target_layers}", flush=True)

    import safetensors
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"Versions: torch={torch.__version__} | transformers={transformers.__version__} | safetensors={safetensors.__version__}", flush=True)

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

    # Quantidade de chunks necessários para ~1.07M tokens únicos no Estágio 2 + Estágio 1
    need_train_chunks = max(args.stage2_steps * args.s2_batch_size, args.cap_batches * args.s1_batch_size)
    train_chunks, unique_train_tok = encode_text_file(tok, Path(args.train_file), args.seq_len, need_train_chunks)
    indomain_chunks, _ = encode_text_file(tok, Path(args.indomain_val_file), args.seq_len, args.n_val)
    ood_chunks, _ = encode_text_file(tok, Path(args.ood_val_file), args.seq_len, args.n_val)

    total_s2_tokens = args.stage2_steps * args.s2_batch_size * args.seq_len
    print(
        f"Datasets prontos:\n"
        f"  train (FineWeb-Edu): {tuple(train_chunks.shape)} | tokens únicos disponíveis={unique_train_tok:,} | planejados S2={total_s2_tokens:,}\n"
        f"  in-domain val (FineWeb-Edu disjunto): {tuple(indomain_chunks.shape)}\n"
        f"  OOD val estrito (WikiText-2 intocado): {tuple(ood_chunks.shape)}",
        flush=True,
    )

    # ---- Baseline intocado ----
    base_in_loss, base_in_ppl = eval_ppl(model, indomain_chunks, device, bs=args.s1_batch_size)
    base_ood_loss, base_ood_ppl = eval_ppl(model, ood_chunks, device, bs=args.s1_batch_size)

    prompt_pt = "Explique em duas frases simples o que é quantização de modelos de linguagem."
    prompt_en = "In two short sentences, explain why KV-cache memory grows with context length in Transformers."

    gen_use_cache = True
    gen_base_pt = sample_generation(model, tok, device, prompt_pt, max_new=96, use_cache=True)
    if "######" in gen_base_pt or len(gen_base_pt) < 8:
        print("Aviso: generate(use_cache=True) apresentou repetição no baseline; testando use_cache=False...", flush=True)
        gen_base_pt_nc = sample_generation(model, tok, device, prompt_pt, max_new=96, use_cache=False)
        if "######" not in gen_base_pt_nc:
            gen_use_cache = False
            gen_base_pt = gen_base_pt_nc
    gen_base_en = sample_generation(model, tok, device, prompt_en, max_new=96, use_cache=gen_use_cache)

    print(
        f"\n[BASELINE LFM3-1.7B] FineWeb_val_PPL={base_in_ppl:.3f} | WikiText2_OOD_PPL={base_ood_ppl:.3f} | gen_use_cache={gen_use_cache}",
        flush=True,
    )
    print(f"  Base PT: {gen_base_pt[:260]!r}", flush=True)
    print(f"  Base EN: {gen_base_en[:260]!r}\n", flush=True)

    # ---- Estágio 1: MSE + Cosine isolado por camada em FineWeb-Edu ----
    print("=== ESTÁGIO 1: Alinhamento camada-a-camada (MSE + Cosine em FineWeb-Edu) ===", flush=True)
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
            layer = model.model.layers[idx]
            op = layer.self_attn if layer.is_attention_layer else layer.conv
            hooks.append(op.register_forward_hook(make_cap(idx), with_kwargs=True))

        n_cap = min(len(train_chunks) // args.s1_batch_size, args.cap_batches)
        with torch.no_grad():
            for b in range(n_cap):
                x = train_chunks[b * args.s1_batch_size:(b + 1) * args.s1_batch_size, :-1].to(device)
                model(input_ids=x, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    # Clona o professor congelado na GPU (~3.4 GB bf16) ANTES de trocar as 5 camadas no student!
    teacher = copy.deepcopy(model).to(device=device, dtype=dtype)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(f"Teacher congelado na GPU pronto. VRAM alocada: {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    new_ops = {}
    for idx in target_layers:
        layer = model.model.layers[idx]
        is_attn = layer.is_attention_layer
        btc_op = Lfm3BTc15Operator(
            hidden_size=model.config.hidden_size,
            is_attention_slot=is_attn,
            use_bitnet=True,
            use_gate=True,
        ).to(device=device, dtype=dtype)

        X_list = captured_in[idx]
        Y_list = captured_out[idx]
        opt1 = torch.optim.AdamW(btc_op.parameters(), lr=args.stage1_lr, weight_decay=0.01)
        sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=args.stage1_steps)
        t0 = time.time()
        btc_op.train()
        for step in range(1, args.stage1_steps + 1):
            bi = (step - 1) % len(X_list)
            xb = X_list[bi].to(device=device, dtype=dtype)
            yb = Y_list[bi].to(device=device, dtype=dtype)
            pred = btc_op(xb)[0] if is_attn else btc_op(xb)
            mse = F.mse_loss(pred.float(), yb.float())
            cos = F.cosine_similarity(pred.float(), yb.float(), dim=-1).mean()
            loss1 = mse + 0.25 * (1.0 - cos)
            opt1.zero_grad()
            loss1.backward()
            torch.nn.utils.clip_grad_norm_(btc_op.parameters(), 1.0)
            opt1.step()
            sched1.step()
            if step in (1, args.stage1_steps // 2, args.stage1_steps):
                print(f"  [Camada {idx:02d} · step {step:3d}/{args.stage1_steps}] mse={mse.item():.5f} | cos={cos.item():.4f} | t={time.time()-t0:.1f}s", flush=True)

        btc_op.eval()
        if is_attn:
            layer.self_attn = btc_op
        else:
            layer.conv = btc_op
        new_ops[idx] = btc_op
        # Libera RAM das ativações desta camada imediatamente
        captured_in[idx].clear()
        captured_out[idx].clear()

    s1_in_loss, s1_in_ppl = eval_ppl(model, indomain_chunks, device, bs=args.s1_batch_size)
    s1_ood_loss, s1_ood_ppl = eval_ppl(model, ood_chunks, device, bs=args.s1_batch_size)
    print(
        f"\n[PÓS-ESTÁGIO 1 (MSE)] FineWeb_val_PPL={s1_in_ppl:.3f} (Δ={s1_in_ppl-base_in_ppl:+.3f}) | "
        f"WikiText2_OOD_PPL={s1_ood_ppl:.3f} (Δ={s1_ood_ppl-base_ood_ppl:+.3f})",
        flush=True,
    )

    curve = [{
        "step": 0,
        "tokens_seen": 0,
        "fineweb_val_ppl": round(s1_in_ppl, 3),
        "fineweb_delta_pct": round((s1_in_ppl / base_in_ppl - 1.0) * 100.0, 2),
        "wikitext2_ood_ppl": round(s1_ood_ppl, 3),
        "wikitext2_ood_delta_pct": round((s1_ood_ppl / base_ood_ppl - 1.0) * 100.0, 2),
    }]

    # ---- Estágio 2: Destilação ONLINE Top-64 KL em ~1.07M tokens únicos ----
    print(f"\n=== ESTÁGIO 2: Destilação ONLINE KL em {total_s2_tokens:,} tokens únicos do FineWeb-Edu ===", flush=True)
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
    warmup = min(25, max(5, args.stage2_steps // 14))
    def lr_lambda(st):
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, args.stage2_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lr_lambda)

    eval_steps = sorted(set([
        max(1, args.stage2_steps // 4),
        max(1, args.stage2_steps // 2),
        max(1, (3 * args.stage2_steps) // 4),
        args.stage2_steps,
    ]))

    t0 = time.time()
    n_s2_avail = len(train_chunks) // args.s2_batch_size
    s2_in_loss, s2_in_ppl = s1_in_loss, s1_in_ppl
    s2_ood_loss, s2_ood_ppl = s1_ood_loss, s1_ood_ppl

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

        if step == 1 or step % 50 == 0 or step in eval_steps:
            tok_seen = step * args.s2_batch_size * args.seq_len
            lr_now = sched2.get_last_lr()[0]
            print(f"  [S2 step {step:3d}/{args.stage2_steps} | {tok_seen/1e3:6.1f}k tok] top64_KL={kl.item():.4f} | lr={lr_now:.2e} | t={time.time()-t0:.1f}s", flush=True)

        if step in eval_steps:
            s2_in_loss, s2_in_ppl = eval_ppl(model, indomain_chunks, device, bs=args.s1_batch_size)
            s2_ood_loss, s2_ood_ppl = eval_ppl(model, ood_chunks, device, bs=args.s1_batch_size)
            tok_seen = step * args.s2_batch_size * args.seq_len
            rec = {
                "step": step,
                "tokens_seen": tok_seen,
                "fineweb_val_ppl": round(s2_in_ppl, 3),
                "fineweb_delta_pct": round((s2_in_ppl / base_in_ppl - 1.0) * 100.0, 2),
                "wikitext2_ood_ppl": round(s2_ood_ppl, 3),
                "wikitext2_ood_delta_pct": round((s2_ood_ppl / base_ood_ppl - 1.0) * 100.0, 2),
            }
            curve.append(rec)
            print(
                f"  >>> [CURVA @ {tok_seen/1e3:.0f}k tok] FineWeb_val={s2_in_ppl:.3f} ({rec['fineweb_delta_pct']:+.2f}%) | "
                f"WikiText2_OOD={s2_ood_ppl:.3f} ({rec['wikitext2_ood_delta_pct']:+.2f}%)",
                flush=True,
            )

    # Libera teacher da VRAM antes da geração final
    del teacher
    torch.cuda.empty_cache()

    gen_btc_pt = sample_generation(model, tok, device, prompt_pt, max_new=96, use_cache=gen_use_cache)
    gen_btc_en = sample_generation(model, tok, device, prompt_en, max_new=96, use_cache=gen_use_cache)
    print(f"\n  BTc-1M PT: {gen_btc_pt[:260]!r}", flush=True)
    print(f"  BTc-1M EN: {gen_btc_en[:260]!r}\n", flush=True)

    n_attn_total = sum(1 for lt in layer_types if "attention" in lt)
    n_attn_swapped = sum(1 for i in target_layers if "attention" in layer_types[i])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "model": args.model,
        "experiment": "all5_sliding_1M_fineweb_online_kl_wikitext2_ood",
        "target_layers": target_layers,
        "target_types": [layer_types[i] for i in target_layers],
        "attn_layers_replaced": f"{n_attn_swapped}/{n_attn_total}",
        "bitnet_158": True,
        "elapsed_sec": round(time.time() - t_global, 1),
        "config_run": {
            "seq_len": args.seq_len,
            "s1_batch_size": args.s1_batch_size,
            "cap_batches": args.cap_batches,
            "stage1_steps": args.stage1_steps,
            "stage1_lr": args.stage1_lr,
            "s2_batch_size": args.s2_batch_size,
            "stage2_steps": args.stage2_steps,
            "stage2_lr": args.stage2_lr,
            "stage2_tokens_seen": total_s2_tokens,
            "unique_train_tokens_available": unique_train_tok,
            "n_val_chunks": args.n_val,
            "gen_use_cache": gen_use_cache,
        },
        "baseline": {
            "fineweb_val_loss": round(base_in_loss, 4),
            "fineweb_val_ppl": round(base_in_ppl, 3),
            "wikitext2_ood_loss": round(base_ood_loss, 4),
            "wikitext2_ood_ppl": round(base_ood_ppl, 3),
            "gen_pt": gen_base_pt,
            "gen_en": gen_base_en,
        },
        "post_stage1_mse": {
            "fineweb_val_loss": round(s1_in_loss, 4),
            "fineweb_val_ppl": round(s1_in_ppl, 3),
            "fineweb_delta_pct": round((s1_in_ppl / base_in_ppl - 1.0) * 100.0, 2),
            "wikitext2_ood_loss": round(s1_ood_loss, 4),
            "wikitext2_ood_ppl": round(s1_ood_ppl, 3),
            "wikitext2_ood_delta_pct": round((s1_ood_ppl / base_ood_ppl - 1.0) * 100.0, 2),
        },
        "post_stage2_kl": {
            "fineweb_val_loss": round(s2_in_loss, 4),
            "fineweb_val_ppl": round(s2_in_ppl, 3),
            "fineweb_delta_pct": round((s2_in_ppl / base_in_ppl - 1.0) * 100.0, 2),
            "wikitext2_ood_loss": round(s2_ood_loss, 4),
            "wikitext2_ood_ppl": round(s2_ood_ppl, 3),
            "wikitext2_ood_delta_pct": round((s2_ood_ppl / base_ood_ppl - 1.0) * 100.0, 2),
            "gen_pt": gen_btc_pt,
            "gen_en": gen_btc_en,
        },
        "learning_curve": curve,
        "k_histograms": {str(idx): new_ops[idx].k_histogram() for idx in target_layers},
    }
    (out_dir / "pilot_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.save({str(idx): new_ops[idx].state_dict() for idx in target_layers}, out_dir / "btc15_swapped_ops.pt")
    print("Relatório salvo em:", out_dir / "pilot_report.json", flush=True)


def run_smoke_test():
    torch.manual_seed(0)
    op = Lfm3BTc15Operator(hidden_size=128, is_attention_slot=True, use_bitnet=True, use_gate=True)
    x = torch.randn(2, 16, 128, requires_grad=True)
    y, _ = op(x)
    assert y.shape == (2, 16, 128)
    y.pow(2).mean().backward()
    assert op.k_raw.grad is not None and op.in_proj.weight.grad is not None
    print("SMOKE_TEST_1M_OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--model", default="LiquidAI/LFM3-1.7B")
    ap.add_argument("--target-layers", default="4,8,12,16,20")
    ap.add_argument("--train-file", default="wikitext2/fineweb_train.txt")
    ap.add_argument("--indomain-val-file", default="wikitext2/ood_val.txt")
    ap.add_argument("--ood-val-file", default="wikitext2/val.txt")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--s1-batch-size", type=int, default=8)
    ap.add_argument("--cap-batches", type=int, default=48)
    ap.add_argument("--stage1-steps", type=int, default=500)
    ap.add_argument("--stage1-lr", type=float, default=3e-3)
    ap.add_argument("--s2-batch-size", type=int, default=12)
    ap.add_argument("--stage2-steps", type=int, default=350)
    ap.add_argument("--stage2-lr", type=float, default=5e-4)
    ap.add_argument("--n-val", type=int, default=32)
    ap.add_argument("--out-dir", default="out_l4_1m_ood")
    args = ap.parse_args()
    if args.smoke_test:
        run_smoke_test()
    else:
        run_experiment(args)


if __name__ == "__main__":
    main()
