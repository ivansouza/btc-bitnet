#!/usr/bin/env python3
"""Experimento 2: BTc-KV Cache (1,0 bit) em um Transformer REAL (HuggingFaceTB/SmolLM2-135M, RoPE + GQA).
Mede:
  1. Autocorrelação temporal REAL dos vetores K (pré-RoPE e pós-RoPE) e V ao longo da sequência.
  2. Impacto REAL na Perplexidade (PPL) e KL-Divergence (KLD) comprimindo o KV Cache de TODAS as camadas
     em FP32 vs Q4_0 vs Q2_0 vs Sign 1-bit vs BTc 1.0 (1 bit) vs BTc 1.5 (1 bit), pré-RoPE e pós-RoPE!
"""
import json
import math
import socket
import time
from pathlib import Path

# Força IPv4 para evitar stall em IPv6 no download do Hugging Face
_orig_getaddrinfo = socket.getaddrinfo
socket.getaddrinfo = lambda *a, **k: [x for x in _orig_getaddrinfo(*a, **k) if x[0] == socket.AF_INET]

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


def lag1_corr_time(X: np.ndarray) -> float:
    """Autocorrelação ao longo do eixo temporal T para X de forma (H, T, D)."""
    a = X[:, :-1, :].reshape(-1)
    b = X[:, 1:, :].reshape(-1)
    a = a - a.mean(); b = b - b.mean()
    return float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def quant_kv_q4(T_arr: np.ndarray, gsize: int = 32) -> np.ndarray:
    """Q4_0 (4.5 bits/val) por token ao longo de D."""
    H, T, D = T_arr.shape
    G = T_arr.reshape(H, T, -1, gsize)
    amax = np.max(np.abs(G), axis=-1, keepdims=True) + 1e-8
    scale = amax / 7.5
    q = np.clip(np.round(G / scale), -8, 7)
    return (q * scale).reshape(H, T, D)


def quant_kv_q2(T_arr: np.ndarray, gsize: int = 32) -> np.ndarray:
    """Q2_0 (2.5 bits/val) por token ao longo de D."""
    H, T, D = T_arr.shape
    G = T_arr.reshape(H, T, -1, gsize)
    mn = np.min(G, axis=-1, keepdims=True)
    mx = np.max(G, axis=-1, keepdims=True)
    scale = (mx - mn) / 3.0 + 1e-8
    q = np.clip(np.round((G - mn) / scale), 0, 3)
    return (q * scale + mn).reshape(H, T, D)


def quant_kv_sign1b_per_channel(T_arr: np.ndarray) -> np.ndarray:
    """Sign 1-bit por canal ao longo do tempo (escala mean+absmean por canal — 1.0 bit/token)."""
    mean = np.mean(T_arr, axis=1, keepdims=True)
    c = T_arr - mean
    scale = np.mean(np.abs(c), axis=1, keepdims=True) + 1e-8
    return np.where(c >= 0, 1.0, -1.0) * scale + mean


def quant_kv_btc_time(T_arr: np.ndarray, k: int = 2, mode: str = "1.5", center_scale: float = 0.5) -> np.ndarray:
    """BTc 1.0 ou 1.5 (1,0 bit/val) ao longo do eixo temporal T para cada canal (H, D)."""
    H, T, D = T_arr.shape
    # (N_channels, T)
    X = T_arr.transpose(0, 2, 1).reshape(H * D, T)
    mean = np.mean(X, axis=1, keepdims=True)
    Xc = X - mean
    # Usa percentil 99% para evitar que 1 único sink/outlier achate o resto da sequência
    amax = np.percentile(np.abs(Xc), 99.0, axis=1, keepdims=True) + 1e-8
    rail = amax / center_scale

    alpha_full = 2.0 ** (-k)
    alpha_half = 2.0 ** (-(k + 1))
    is15 = (mode == "1.5")

    v = np.zeros(X.shape[0], dtype=np.float32)
    last_b = np.zeros(X.shape[0], dtype=np.int8)
    rec = np.empty_like(Xc)
    r_flat = rail[:, 0]

    for t in range(T):
        tgt = Xc[:, t]
        if is15:
            a_hi = np.where(last_b == 1, alpha_full, alpha_half)
            a_lo = np.where(last_b == 0, alpha_full, alpha_half)
        else:
            a_hi = alpha_full
            a_lo = alpha_full
        v_hi = v + (r_flat - v) * a_hi
        v_lo = v + (-r_flat - v) * a_lo
        pick_hi = np.abs(v_hi - tgt) <= np.abs(v_lo - tgt)
        v = np.where(pick_hi, v_hi, v_lo)
        last_b = np.where(pick_hi, 1, 0).astype(np.int8)
        rec[:, t] = v

    out = (rec + mean).reshape(H, D, T).transpose(0, 2, 1)
    return out


def eval_kv_mode(model, input_ids, mode_name: str, quant_fn, apply_k_prerope: bool = True):
    """Injeta quantização de K e V diretamente no forward real de todas as camadas de atenção."""
    handles = []
    stats = {"k_pre_corr": [], "k_post_corr": [], "v_corr": [], "k_cos": [], "v_cos": []}

    # Preserva o primeiro token (attention sink) intacto em todos os métodos — prática padrão em KV quant
    def q_keep_sink(arr_np):
        if arr_np.shape[1] <= 2:
            return arr_np
        out = arr_np.copy()
        out[:, 1:, :] = quant_fn(arr_np[:, 1:, :])
        return out

    # Hook em k_proj e v_proj (pré-RoPE!)
    if apply_k_prerope:
        for layer in model.model.layers:
            attn = layer.self_attn
            n_kv = attn.config.num_key_value_heads
            hd = attn.head_dim

            def make_hook(is_k):
                def hook(mod, inp, out):
                    # out: (B, T, n_kv * hd)
                    B, T, C = out.shape
                    arr = out[0].detach().float().view(T, n_kv, hd).permute(1, 0, 2).cpu().numpy()
                    if is_k:
                        stats["k_pre_corr"].append(lag1_corr_time(arr))
                    else:
                        stats["v_corr"].append(lag1_corr_time(arr))
                    if quant_fn is None:
                        return out
                    q_arr = q_keep_sink(arr)
                    cos = float(np.sum(arr * q_arr) / (np.linalg.norm(arr) * np.linalg.norm(q_arr) + 1e-12))
                    (stats["k_cos"] if is_k else stats["v_cos"]).append(cos)
                    t_out = torch.from_numpy(q_arr).permute(1, 0, 2).reshape(1, T, C).to(out.dtype)
                    return t_out
                return hook

            handles.append(attn.k_proj.register_forward_hook(make_hook(True)))
            handles.append(attn.v_proj.register_forward_hook(make_hook(False)))
    else:
        # Pós-RoPE: intercepta via wrapper de apply_rotary_pos_emb no módulo llama
        import transformers.models.llama.modeling_llama as ml
        orig_rope = ml.apply_rotary_pos_emb

        def wrapped_rope(q, k, cos, sin, *args, **kwargs):
            q_r, k_r = orig_rope(q, k, cos, sin, *args, **kwargs)
            arr = k_r[0].detach().float().cpu().numpy()  # (H, T, D)
            stats["k_post_corr"].append(lag1_corr_time(arr))
            if quant_fn is not None:
                q_arr = q_keep_sink(arr)
                c = float(np.sum(arr * q_arr) / (np.linalg.norm(arr) * np.linalg.norm(q_arr) + 1e-12))
                stats["k_cos"].append(c)
                k_r = torch.from_numpy(q_arr).unsqueeze(0).to(k_r.dtype)
            return q_r, k_r

        ml.apply_rotary_pos_emb = wrapped_rope

        # Também quantiza V
        for layer in model.model.layers:
            attn = layer.self_attn
            n_kv = attn.config.num_key_value_heads
            hd = attn.head_dim

            def make_vhook():
                def hook(mod, inp, out):
                    B, T, C = out.shape
                    arr = out[0].detach().float().view(T, n_kv, hd).permute(1, 0, 2).cpu().numpy()
                    if quant_fn is None:
                        return out
                    q_arr = q_keep_sink(arr)
                    c = float(np.sum(arr * q_arr) / (np.linalg.norm(arr) * np.linalg.norm(q_arr) + 1e-12))
                    stats["v_cos"].append(c)
                    return torch.from_numpy(q_arr).permute(1, 0, 2).reshape(1, T, C).to(out.dtype)
                return hook

            handles.append(attn.v_proj.register_forward_hook(make_vhook()))

    try:
        with torch.no_grad():
            out = model(input_ids, labels=input_ids)
        loss = float(out.loss.item())
        ppl = math.exp(loss)
        logits = out.logits[0, :-1, :].float()
    finally:
        for h in handles:
            h.remove()
        if not apply_k_prerope:
            import transformers.models.llama.modeling_llama as ml
            ml.apply_rotary_pos_emb = orig_rope

    return ppl, loss, logits, stats


def main():
    model_id = "HuggingFaceTB/SmolLM2-135M"
    print(f"Carregando {model_id} (RoPE + GQA real) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
    model.eval()

    # Texto técnico real (trechos de documentação/artigos reais, ~512 tokens)
    sample_text = (
        "Modern large language models rely heavily on key-value caching during autoregressive decoding. "
        "As context windows expand from thousands to one million tokens, the memory footprint of the KV cache "
        "frequently exceeds the size of the model weights themselves. Standard approaches compress keys and values "
        "using uniform 4-bit or 8-bit group quantization, treating each token independently. However, hidden states "
        "along the sequence axis often exhibit temporal structure, channel-wise persistent biases, and localized "
        "attention sinks. Meanwhile, binary time-constant (BTc) encoding — originally invented by Roman Black for "
        "1-bit audio playback through a simple RC low-pass filter — represents continuous waveforms as a single bit "
        "per step using only additions, subtractions, and power-of-two bit shifts. In BTc 1.5, consecutive identical "
        "bits charge the integrator at full speed (1/2^k), whereas a bit reversal halves the step size (1/2^(k+1)), "
        "suppressing high-frequency quantization ripple without sacrificing slew rate on sudden transients.\n\n"
        "In CPU inference engines like llama.cpp and ik_llama.cpp, memory bandwidth is the primary bottleneck during "
        "token generation. If keys before rotary position embeddings (pre-RoPE) and values can be compressed to one "
        "bit per element and reconstructed on the fly inside SIMD registers using shift-add instructions, a 64K or 1M "
        "context window could fit in a fraction of host RAM. On the other hand, rotary embeddings rotate key channels "
        "at position-dependent frequencies, which can destroy sequential smoothness if compression is applied post-RoPE. "
        "Therefore, evaluating pre-RoPE versus post-RoPE autocorrelation and measuring end-to-end perplexity and "
        "KL-divergence against full precision provides an objective scientific verdict.\n\n"
        "Beyond KV caching, ternary neural networks such as Microsoft BitNet b1.58 constrain weights to {-1, 0, +1}, "
        "eliminating floating-point multiplications in matrix-vector products. Yet BitNet still requires 1.58 to 2.0 "
        "bits per weight in practical memory layouts, discards per-weight quantization residuals, and suffers from "
        "boundary oscillations during quantization-aware training when latent weights cross ternary thresholds. "
        "Testing BTc-inspired shift-add integrators directly on real model weights, real KV tensors, and real "
        "language-model training reveals exactly where binary time-constant dynamics help and where they break down."
    )
    ids = tok(sample_text, return_tensors="pt").input_ids
    print(f"Sequência de avaliação: {ids.shape[1]} tokens | Camadas: {len(model.model.layers)}", flush=True)

    # 1) Baseline FP32 + mede autocorrelação pré-RoPE e pós-RoPE
    ppl_fp, loss_fp, logits_fp, st_pre = eval_kv_mode(model, ids, "FP32", None, apply_k_prerope=True)
    _, _, _, st_post = eval_kv_mode(model, ids, "FP32-post", None, apply_k_prerope=False)
    p_fp = F.softmax(logits_fp, dim=-1)

    print(f"Autocorrelação temporal REAL (lag-1): K pré-RoPE={np.mean(st_pre['k_pre_corr']):+.4f} | K pós-RoPE={np.mean(st_post['k_post_corr']):+.4f} | V={np.mean(st_pre['v_corr']):+.4f}")

    configs = [
        ("FP32 (16/32b baseline)",    None, True),
        ("Q4_0 (4.5 bits/val)",       lambda a: quant_kv_q4(a, 32), True),
        ("Q2_0 (2.5 bits/val)",       lambda a: quant_kv_q2(a, 32), True),
        ("Sign 1-bit (pré-RoPE)",     lambda a: quant_kv_sign1b_per_channel(a), True),
        ("BTc 1.0 k=1 (1b pré-RoPE)", lambda a: quant_kv_btc_time(a, k=1, mode="1.0"), True),
        ("BTc 1.5 k=1 (1b pré-RoPE)", lambda a: quant_kv_btc_time(a, k=1, mode="1.5"), True),
        ("BTc 1.0 k=2 (1b pré-RoPE)", lambda a: quant_kv_btc_time(a, k=2, mode="1.0"), True),
        ("BTc 1.5 k=2 (1b pré-RoPE)", lambda a: quant_kv_btc_time(a, k=2, mode="1.5"), True),
        ("BTc 1.5 k=1 (1b pós-RoPE)", lambda a: quant_kv_btc_time(a, k=1, mode="1.5"), False),
    ]

    print(f"\n{'Método KV Cache':28s} | {'PPL':>7s} | {'ΔPPL':>7s} | {'KLD':>7s} | {'K_cos':>6s} | {'V_cos':>6s}")
    print("-" * 76)
    results = {
        "model": model_id,
        "seq_len": int(ids.shape[1]),
        "autocorr": {
            "k_pre_rope": round(float(np.mean(st_pre["k_pre_corr"])), 4),
            "k_post_rope": round(float(np.mean(st_post["k_post_corr"])), 4),
            "v": round(float(np.mean(st_pre["v_corr"])), 4),
        },
        "methods": {},
    }
    for name, fn, pre in configs:
        if fn is None:
            ppl, kld, kcos, vcos = ppl_fp, 0.0, 1.0, 1.0
        else:
            ppl, _, lg, st = eval_kv_mode(model, ids, name, fn, apply_k_prerope=pre)
            log_q = F.log_softmax(lg, dim=-1)
            kld = float(F.kl_div(log_q, p_fp, reduction="batchmean").item())
            kcos = float(np.mean(st["k_cos"])) if st["k_cos"] else 0.0
            vcos = float(np.mean(st["v_cos"])) if st["v_cos"] else 0.0
        dppl = ppl - ppl_fp
        print(f"{name:28s} | {ppl:7.3f} | {dppl:+7.3f} | {kld:7.4f} | {kcos:6.4f} | {vcos:6.4f}")
        results["methods"][name] = {
            "ppl": round(ppl, 3), "delta_ppl": round(dppl, 3),
            "kld": round(kld, 4), "k_cos": round(kcos, 4), "v_cos": round(vcos, 4),
        }

    (OUT / "exp2_kv_cache.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
