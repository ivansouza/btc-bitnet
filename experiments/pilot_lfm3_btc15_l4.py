#!/usr/bin/env python3
"""Piloto na GPU NVIDIA L4 (24 GB VRAM): Cirurgia + Destilação de Camada no LiquidAI/LFM3-1.7B
Substitui 1 ou mais camadas do LFM3-1.7B real (ShortConv, Sliding Attention ou Full Attention)
pelo operador BTc 1.5-SSM (inspirado no algoritmo BTc 1.5 de Roman Black, zero mult na recorrência,
com projeções BitLinear 1.58 opcionais), em 2 estágios estilo Mohawk:
  - Estágio 1: Alinhamento camada-a-camada (MSE + 1 - Cosine contra a saída exata da camada original)
  - Estágio 2: Destilação ponta-a-ponta por KL-Divergence contra os logits do LFM3-1.7B congelado

Exemplos de uso na L4 (24 GB VRAM):
  # Piloto rápido (~10-15 min): trocar 1 camada ShortConv (camada 7) com pesos BitNet 1.58
  python3 pilot_lfm3_btc15_l4.py --target-layers 7 --bitnet

  # Piloto de atenção (~15 min): trocar 1 camada Sliding Attention (camada 4)
  python3 pilot_lfm3_btc15_l4.py --target-layers 4 --bitnet

  # Trocar todas as 5 camadas Sliding Attention (4,8,12,16,20)
  python3 pilot_lfm3_btc15_l4.py --target-layers 4,8,12,16,20 --bitnet --stage1-steps 400 --stage2-steps 400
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


# =========================================================================
# 1. Operador BitLinear 1.58 + BTc 1.5-SSM compatível com Lfm3DecoderLayer
# =========================================================================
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
    """Drop-in replacement para Lfm3ShortConv (retorna tensor) ou Lfm3Attention (retorna (tensor, None)).

    Recorrência BTc 1.5-SSM (Roman Black):
      - Entrada binarizada por canal u_t ∈ {-1, +1} via STE
      - Decaimento binário aprendível k_j ∈ {1..6} -> alpha = 2^-k_j
      - BTc 1.5: se u_t == u_{t-1}, passo cheio 2^-k_j; se inverteu, meio passo 2^-(k_j+1)
      - Mistura de canais com projeção de entrada + saída (+ porta residual opcional para alinhamento suave)
      - Suporta inferência stateful O(1) quando T == 1 com past_key_values != None!
    """
    def __init__(self, hidden_size: int, is_attention_slot: bool = False, use_bitnet: bool = True, use_gate: bool = True):
        super().__init__()
        self.hidden_size = hidden_size
        self.is_attention_slot = is_attention_slot
        self.use_bitnet = use_bitnet
        self.use_gate = use_gate

        Lin = BitLinear158 if use_bitnet else (lambda a, b: nn.Linear(a, b, bias=False))
        self.in_proj = Lin(hidden_size, hidden_size)
        self.out_proj = Lin(hidden_size, hidden_size)
        if use_gate:
            # Porta leve estilo ShortConv/Gated-SSM para facilitar imitação exata do professor
            self.gate_proj = Lin(hidden_size, hidden_size)
        # Constantes binárias distribuídas de k=1 (rápido) até k=6 (longo prazo)
        self.k_raw = nn.Parameter(torch.linspace(-2.0, 2.0, hidden_size))
        # Escala de saída inicial pequena para não desestabilizar a rede no passo 0
        self.out_scale = nn.Parameter(torch.ones(hidden_size) * 0.5)

        # Estado O(1) para geração autoregressiva passo-a-passo (não usa KV Cache!)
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
        # Snap determinístico para zero exato em BitLinear158 (evita flip por ±1e-8 do sgemm entre prefill e decode)
        u_hard = torch.where(u_pre >= -1e-5, torch.ones_like(u_pre), -torch.ones_like(u_pre))
        u_soft = torch.tanh(u_pre)
        u = u_soft + (u_hard - u_soft).detach()

        k_cont = 1.0 + 5.0 * torch.sigmoid(self.k_raw.float())
        k_int = torch.round(k_cont)
        alpha = torch.pow(2.0, -(k_cont + (k_int - k_cont).detach()))  # (D,)

        # Modo stateful durante model.generate() (use_cache=True)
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


# =========================================================================
# 2. Dados de treino/validação (FineWeb-Edu streaming ou fallback embutido)
# =========================================================================
def encode_text_file(tokenizer, path: Path, seq_len: int, need_chunks: int) -> torch.Tensor:
    ids = []
    need_ids = need_chunks * (seq_len + 1)
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    buf = []
    for ln in lines:
        buf.append(ln)
        if len(buf) >= 32:
            ids.extend(tokenizer.encode("\n".join(buf) + "\n", add_special_tokens=False))
            buf = []
            if len(ids) >= need_ids:
                break
    if buf and len(ids) < need_ids:
        ids.extend(tokenizer.encode("\n".join(buf) + "\n", add_special_tokens=False))
    while len(ids) < need_ids:
        ids.extend(ids[:need_ids - len(ids)])
    return torch.tensor(ids[:need_ids], dtype=torch.long).view(need_chunks, seq_len + 1)


def build_token_chunks(tokenizer, seq_len: int, n_train: int, n_val: int, dataset_name: str):
    if dataset_name == "wikitext2_local":
        wt_dir = Path("wikitext2")
        tr_file = wt_dir / "train.txt"
        va_file = wt_dir / "val.txt"
        if tr_file.exists() and va_file.exists():
            print(f"Carregando WikiText-2 local de {wt_dir} ...", flush=True)
            return (
                encode_text_file(tokenizer, tr_file, seq_len, n_train),
                encode_text_file(tokenizer, va_file, seq_len, n_val),
            )
        print("Aviso: wikitext2/train.txt ausente, caindo para fallback.", flush=True)

    texts = []
    if dataset_name not in ("builtin", "wikitext2_local"):
        try:
            from datasets import load_dataset
            print(f"Baixando amostra streaming de {dataset_name} ...", flush=True)
            ds = load_dataset(dataset_name, name="sample-10BT" if "fineweb-edu" in dataset_name else None, split="train", streaming=True)
            for idx, row in enumerate(ds):
                txt = row.get("text") or ""
                if len(txt) > 300:
                    texts.append(txt)
                if len(texts) >= 450:
                    break
        except Exception as e:
            print(f"Aviso: falha ao carregar {dataset_name} ({e}); usando textos locais/fallback.", flush=True)

    if len(texts) < 20:
        # Fallback auto-contido para teste rápido offline
        base = (
            "A arquitetura hibrida combinando pesos ternarios BitNet b1.58 com camadas recorrentes BTc 1.5-SSM "
            "permite reduzir drasticamente o consumo de memoria do KV Cache em contextos longos, mantendo "
            "excelente desempenho em recuperacao associativa e velocidade em CPU. "
            "Meanwhile, binary time-constant (BTc) integrators invented by Roman Black update recurrent states "
            "using only additions, subtractions, and power-of-two bit shifts without floating-point multiplications.\n\n"
        )
        texts = [base * 40 for _ in range(40)]

    all_ids = []
    for txt in texts:
        all_ids.extend(tokenizer.encode(txt, add_special_tokens=False))
        all_ids.append(tokenizer.eos_token_id)

    total_needed = (n_train + n_val) * (seq_len + 1)
    while len(all_ids) < total_needed:
        all_ids.extend(all_ids[:total_needed - len(all_ids)])

    t_all = torch.tensor(all_ids[:total_needed], dtype=torch.long).view(n_train + n_val, seq_len + 1)
    return t_all[:n_train], t_all[n_train:]


@torch.no_grad()
def eval_ppl(model, val_chunks: torch.Tensor, device: str, bs: int = 4) -> tuple[float, float]:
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


@torch.no_grad()
def sample_generation(model, tokenizer, device: str, prompt: str, max_new: int = 96) -> str:
    model.eval()
    for m in model.modules():
        if isinstance(m, Lfm3BTc15Operator):
            m.reset_gen_state()

    formatted = prompt
    if getattr(tokenizer, "chat_template", None):
        msgs = [{"role": "user", "content": prompt}]
        try:
            formatted = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            formatted = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        ids = tokenizer(formatted, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    else:
        ids = tokenizer(formatted, return_tensors="pt").input_ids.to(device)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    out = model.generate(
        ids,
        max_new_tokens=max_new,
        do_sample=False,
        repetition_penalty=1.1,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=pad_id,
        use_cache=True,
    )
    return tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()


# =========================================================================
# 3. Estágio 1 (MSE camada-a-camada) + Estágio 2 (KL ponta-a-ponta)
# =========================================================================
def run_pilot(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    print(f"Device={device} | dtype={dtype} | model={args.model} | target_layers={args.target_layers} | bitnet={args.bitnet}", flush=True)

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
    for idx in target_layers:
        print(f"  Alvo camada {idx:02d}: tipo original = {layer_types[idx]}", flush=True)

    train_chunks, val_chunks = build_token_chunks(tok, args.seq_len, args.n_train, args.n_val, args.dataset)
    print(f"Dataset pronto: train={tuple(train_chunks.shape)}, val={tuple(val_chunks.shape)}", flush=True)

    ood_chunks = None
    if args.ood_file and Path(args.ood_file).is_file():
        ood_chunks = encode_text_file(tok, Path(args.ood_file), args.seq_len, args.n_val)
        print(f"OOD val pronto ({args.ood_file}): ood_val={tuple(ood_chunks.shape)}", flush=True)

    # ---- Baseline intocado ----
    base_loss, base_ppl = eval_ppl(model, val_chunks, device, bs=args.batch_size)
    base_ood_loss, base_ood_ppl = (
        eval_ppl(model, ood_chunks, device, bs=args.batch_size) if ood_chunks is not None else (None, None)
    )
    prompt_pt = "Explique em duas frases o que é quantização de modelos de linguagem."
    prompt_en = "In two short sentences, explain why KV-cache memory grows with context length in Transformers."
    gen_base_pt = sample_generation(model, tok, device, prompt_pt, max_new=96)
    gen_base_en = sample_generation(model, tok, device, prompt_en, max_new=96)
    ood_str = f" | OOD_PPL={base_ood_ppl:.3f}" if base_ood_ppl is not None else ""
    print(f"\n[BASELINE LFM3-1.7B] val_loss={base_loss:.4f} | val_PPL={base_ppl:.3f}{ood_str}", flush=True)
    print(f"  Geração base PT: {gen_base_pt[:240]!r}", flush=True)
    print(f"  Geração base EN: {gen_base_en[:240]!r}\n", flush=True)

    # ---- Captura pares (entrada pós-norm, saída original) para Estágio 1 ----
    print("=== ESTÁGIO 1: Alinhamento camada-a-camada (MSE + Cosine contra professor) ===", flush=True)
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

        n_cap_batches = min(len(train_chunks) // args.batch_size, args.cap_batches)
        with torch.no_grad():
            for b in range(n_cap_batches):
                x = train_chunks[b * args.batch_size:(b + 1) * args.batch_size, :-1].to(device)
                model(input_ids=x, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()

    # Guarda cópia leve dos operadores originais na CPU para o professor do Estágio 2 (zero VRAM extra!)
    orig_ops = {}
    new_ops = {}
    for idx in target_layers:
        layer = model.model.layers[idx]
        is_attn = layer.is_attention_layer
        orig_ops[idx] = copy.deepcopy(layer.self_attn if is_attn else layer.conv).cpu()

        btc_op = Lfm3BTc15Operator(
            hidden_size=model.config.hidden_size,
            is_attention_slot=is_attn,
            use_bitnet=args.bitnet,
            use_gate=True,
        ).to(device=device, dtype=dtype)

        # Treina este operador BTc 1.5-SSM isoladamente (super rápido!)
        X_list = captured_in[idx]
        Y_list = captured_out[idx]
        if not X_list:
            raise RuntimeError(f"Nenhuma ativação capturada para a camada {idx} no estágio 1")
        opt1 = torch.optim.AdamW(btc_op.parameters(), lr=args.stage1_lr, weight_decay=0.01)
        sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=args.stage1_steps)
        t0 = time.time()
        btc_op.train()
        for step in range(1, args.stage1_steps + 1):
            bi = (step - 1) % len(X_list)
            xb = X_list[bi].to(device=device, dtype=dtype)
            yb = Y_list[bi].to(device=device, dtype=dtype)
            pred = btc_op(xb)
            if is_attn:
                pred = pred[0]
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

    s1_loss, s1_ppl = eval_ppl(model, val_chunks, device, bs=args.batch_size)
    s1_ood_loss, s1_ood_ppl = (
        eval_ppl(model, ood_chunks, device, bs=args.batch_size) if ood_chunks is not None else (None, None)
    )
    s1_ood_str = f" | OOD_PPL={s1_ood_ppl:.3f} (ΔOOD={s1_ood_ppl - base_ood_ppl:+.3f})" if s1_ood_ppl is not None else ""
    print(f"\n[PÓS-ESTÁGIO 1 (MSE)] val_loss={s1_loss:.4f} | val_PPL={s1_ppl:.3f} (ΔPPL={s1_ppl - base_ppl:+.3f}){s1_ood_str}", flush=True)

    # ---- Estágio 2: Destilação ponta-a-ponta (KL-Div + CE) ----
    s2_loss, s2_ppl = s1_loss, s1_ppl
    s2_ood_loss, s2_ood_ppl = s1_ood_loss, s1_ood_ppl
    if args.stage2_steps > 0:
        print("\n=== ESTÁGIO 2: Destilação ponta-a-ponta (KL-Div contra logits originais do LFM3-1.7B) ===", flush=True)
        # Pré-computa top-k logits (ou distribuições) do professor em blocos pequenos para não duplicar VRAM!
        # Troca temporariamente de volta para o professor para coletar targets KL leves (top-64 logits)
        for idx in target_layers:
            layer = model.model.layers[idx]
            if layer.is_attention_layer:
                layer.self_attn = orig_ops[idx].to(device=device, dtype=dtype)
            else:
                layer.conv = orig_ops[idx].to(device=device, dtype=dtype)

        teacher_topk = []
        n_s2_batches = min(len(train_chunks) // args.batch_size, args.s2_cache_batches)
        if not n_s2_batches:
            raise RuntimeError("Nenhum lote disponível para a destilação no estágio 2")
        with torch.no_grad():
            for b in range(n_s2_batches):
                xb = train_chunks[b * args.batch_size:(b + 1) * args.batch_size, :-1].to(device)
                lg = model(input_ids=xb, use_cache=False).logits.float()
                vals, idxs = torch.topk(lg, k=64, dim=-1)
                teacher_topk.append((xb.cpu(), vals.to(torch.float16).cpu(), idxs.to(torch.int32).cpu()))

        # Coloca os operadores BTc 1.5-SSM de volta e congela todo o resto do LFM3-1.7B!
        for p in model.parameters():
            p.requires_grad_(False)
        train_params = []
        for idx in target_layers:
            layer = model.model.layers[idx]
            if layer.is_attention_layer:
                layer.self_attn = new_ops[idx]
            else:
                layer.conv = new_ops[idx]
            for p in new_ops[idx].parameters():
                p.requires_grad_(True)
                train_params.append(p)
            for p in layer.post_operator_norm.parameters():
                p.requires_grad_(True)
                train_params.append(p)

        opt2 = torch.optim.AdamW(train_params, lr=args.stage2_lr, weight_decay=0.01)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.stage2_steps)
        t0 = time.time()
        model.train()
        for step in range(1, args.stage2_steps + 1):
            xb, t_vals, t_idxs = teacher_topk[(step - 1) % len(teacher_topk)]
            xb = xb.to(device)
            t_vals = t_vals.to(device).float()
            t_idxs = t_idxs.to(device).long()
            s_lg = model(input_ids=xb, use_cache=False).logits.float()
            # KL restrita aos top-64 tokens do professor (rápida e fiel)
            s_top = torch.gather(F.log_softmax(s_lg, dim=-1), -1, t_idxs)
            t_prob = F.softmax(t_vals, dim=-1)
            kl = F.kl_div(s_top, t_prob, reduction="batchmean")
            opt2.zero_grad()
            kl.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt2.step()
            sched2.step()
            if step in (1, args.stage2_steps // 2, args.stage2_steps):
                print(f"  [Estágio 2 · step {step:3d}/{args.stage2_steps}] top64_KL={kl.item():.4f} | t={time.time()-t0:.1f}s", flush=True)

        s2_loss, s2_ppl = eval_ppl(model, val_chunks, device, bs=args.batch_size)
        s2_ood_loss, s2_ood_ppl = (
            eval_ppl(model, ood_chunks, device, bs=args.batch_size) if ood_chunks is not None else (None, None)
        )
        s2_ood_str = f" | OOD_PPL={s2_ood_ppl:.3f} (ΔOOD={s2_ood_ppl - base_ood_ppl:+.3f})" if s2_ood_ppl is not None else ""
        print(f"\n[PÓS-ESTÁGIO 2 (KL)]  val_loss={s2_loss:.4f} | val_PPL={s2_ppl:.3f} (ΔPPL={s2_ppl - base_ppl:+.3f}){s2_ood_str}", flush=True)

    gen_btc_pt = sample_generation(model, tok, device, prompt_pt, max_new=96)
    gen_btc_en = sample_generation(model, tok, device, prompt_en, max_new=96)
    print(f"  Geração BTc PT: {gen_btc_pt[:240]!r}", flush=True)
    print(f"  Geração BTc EN: {gen_btc_en[:240]!r}\n", flush=True)

    n_attn_total = sum(1 for lt in layer_types if "attention" in lt)
    n_attn_swapped = sum(1 for i in target_layers if "attention" in layer_types[i])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "model": args.model,
        "target_layers": target_layers,
        "target_types": [layer_types[i] for i in target_layers],
        "bitnet_158": args.bitnet,
        "config_run": {
            "seq_len": args.seq_len,
            "n_train": args.n_train,
            "n_val": args.n_val,
            "stage1_steps": args.stage1_steps,
            "stage1_lr": args.stage1_lr,
            "stage2_steps": args.stage2_steps,
            "stage2_lr": args.stage2_lr,
            "ood_file": args.ood_file,
            "attn_layers_replaced": f"{n_attn_swapped}/{n_attn_total}",
        },
        "baseline": {
            "val_loss": round(base_loss, 4),
            "val_ppl": round(base_ppl, 3),
            **({"ood_loss": round(base_ood_loss, 4), "ood_ppl": round(base_ood_ppl, 3)} if base_ood_ppl is not None else {}),
            "gen_pt": gen_base_pt,
            "gen_en": gen_base_en,
        },
        "post_stage1_mse": {
            "val_loss": round(s1_loss, 4),
            "val_ppl": round(s1_ppl, 3),
            "delta_ppl": round(s1_ppl - base_ppl, 3),
            **({"ood_loss": round(s1_ood_loss, 4), "ood_ppl": round(s1_ood_ppl, 3), "delta_ood_ppl": round(s1_ood_ppl - base_ood_ppl, 3)} if s1_ood_ppl is not None else {}),
        },
        "post_stage2_kl": {
            "val_loss": round(s2_loss, 4),
            "val_ppl": round(s2_ppl, 3),
            "delta_ppl": round(s2_ppl - base_ppl, 3),
            **({"ood_loss": round(s2_ood_loss, 4), "ood_ppl": round(s2_ood_ppl, 3), "delta_ood_ppl": round(s2_ood_ppl - base_ood_ppl, 3)} if s2_ood_ppl is not None else {}),
            "gen_pt": gen_btc_pt,
            "gen_en": gen_btc_en,
        },
        "k_histograms": {str(idx): new_ops[idx].k_histogram() for idx in target_layers},
    }
    (out_dir / "pilot_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.save({str(idx): new_ops[idx].state_dict() for idx in target_layers}, out_dir / "btc15_swapped_ops.pt")
    print("Relatório salvo em:", out_dir / "pilot_report.json", flush=True)


def run_local_smoke_test():
    """Teste unitário local na CPU (zero download!) validando shapes, gradiente STE e modo stateful O(1)."""
    torch.manual_seed(0)
    for is_attn in (False, True):
        op = Lfm3BTc15Operator(hidden_size=128, is_attention_slot=is_attn, use_bitnet=True, use_gate=True)
        x = torch.randn(2, 16, 128, requires_grad=True)
        out = op(x)
        y = out[0] if is_attn else out
        assert y.shape == (2, 16, 128)
        y.pow(2).mean().backward()
        assert op.k_raw.grad is not None and op.in_proj.weight.grad is not None

        # Checa modo autoregressivo O(1) (prefill 4 tok + decode 4x1 tok, igual ao model.generate)
        op.eval()
        op.reset_gen_state()
        x_eval = torch.randn(1, 8, 128)
        with torch.no_grad():
            y_full = op(x_eval)
            y_full = y_full[0] if is_attn else y_full
            op.reset_gen_state()
            p0 = op(x_eval[:, :4, :], past_key_values=object())
            step_outs = [p0[0] if is_attn else p0]
            for t in range(4, 8):
                yt = op(x_eval[:, t:t + 1, :], past_key_values=object())
                step_outs.append(yt[0] if is_attn else yt)
            y_step = torch.cat(step_outs, dim=1)
        max_err = float((y_full - y_step).abs().max().item())
        assert max_err < 1e-5, f"Stateful mismatch: {max_err}"
    print("SMOKE_TEST_OK: Lfm3BTc15Operator (conv & attn slots, BitLinear158 STE, O(1) prefill+decode max_err < 1e-5)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true", help="Roda validação unitária local na CPU sem baixar LFM3")
    ap.add_argument("--model", default="LiquidAI/LFM3-1.7B")
    ap.add_argument("--target-layers", default="7", help="Camadas a trocar (ex.: 7 para ShortConv, 4 para Sliding Attn, ou 4,8,12)")
    ap.add_argument("--bitnet", action="store_true", default=True, help="Usa projeções BitLinear 1.58 dentro do BTc 1.5-SSM")
    ap.add_argument("--no-bitnet", dest="bitnet", action="store_false")
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu", help="Dataset HF streaming (ou 'builtin')")
    ap.add_argument("--ood-file", default=None, help="Arquivo texto OOD (fora do domínio de treino) para validar generalização")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--n-train", type=int, default=160)
    ap.add_argument("--n-val", type=int, default=24)
    ap.add_argument("--cap-batches", type=int, default=32)
    ap.add_argument("--stage1-steps", type=int, default=250)
    ap.add_argument("--stage1-lr", type=float, default=3e-3)
    ap.add_argument("--s2-cache-batches", type=int, default=28)
    ap.add_argument("--stage2-steps", type=int, default=200)
    ap.add_argument("--stage2-lr", type=float, default=1e-3)
    ap.add_argument("--out-dir", default="out_l4")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
    else:
        run_pilot(args)


if __name__ == "__main__":
    main()
