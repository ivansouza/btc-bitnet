#!/usr/bin/env python3
"""Experimento 1: BTc 1.0 / 1.5 (1 bit) vs BitNet b1.58 vs Sign 1-bit vs Q2_0 vs Q4_0
em matrizes REAIS extraídas de:
  - ./models/lfm3-1.7b/LFM3-1.7B-Q8_0.gguf
  - ./models/loras/Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf
"""
import os
import json
import math
import struct
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(parents=True, exist_ok=True)


# ---- Leitor mínimo de GGUF v3 (suporta F32=0, F16=1, Q8_0=8, BF16=30) ----
GGUF_TYPES = {
    0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2),
    4: ("I", 4), 5: ("i", 4), 6: ("f", 4), 7: ("?", 1),
    10: ("Q", 8), 11: ("q", 8), 12: ("d", 8),
}


def _read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _skip_val(f, vtype):
    if vtype == 8:
        _read_str(f)
    elif vtype == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et == 8:
            for _ in range(cnt):
                _read_str(f)
        else:
            _, sz = GGUF_TYPES[et]
            f.seek(cnt * sz, 1)
    else:
        _, sz = GGUF_TYPES[vtype]
        f.seek(sz, 1)


def read_gguf_tensors(path: str, max_tensors: int = 8, max_rows: int = 256):
    tensors = []
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Not GGUF: {magic}"
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        alignment = 32
        for _ in range(n_kv):
            k = _read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment" and vt == 4:
                alignment = struct.unpack("<I", f.read(4))[0]
            else:
                _skip_val(f, vt)

        infos = []
        for _ in range(n_tensors):
            name = _read_str(f)
            ndim = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{ndim}Q", f.read(8 * ndim))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            infos.append((name, dims, ttype, offset))

        data_start = ((f.tell() + alignment - 1) // alignment) * alignment

        # Seleciona matrizes 2D representativas (atenção, MLP, embeddings, LoRA A/B)
        picked = []
        for info in infos:
            name, dims, ttype, offset = info
            if len(dims) != 2 or ttype not in (0, 1, 8, 30):
                continue
            cols, rows = dims[0], dims[1]
            if cols < 16 or rows < 16:
                continue
            picked.append(info)

        # Amostra distribuída ao longo das camadas
        if len(picked) > max_tensors:
            idxs = np.linspace(0, len(picked) - 1, max_tensors, dtype=int)
            picked = [picked[i] for i in idxs]

        for name, dims, ttype, offset in picked:
            cols, rows = int(dims[0]), int(dims[1])
            use_rows = min(rows, max_rows)
            f.seek(data_start + offset)
            if ttype == 0:  # F32
                arr = np.frombuffer(f.read(use_rows * cols * 4), dtype=np.float32).reshape(use_rows, cols).copy()
            elif ttype == 1:  # F16
                arr = np.frombuffer(f.read(use_rows * cols * 2), dtype=np.float16).reshape(use_rows, cols).astype(np.float32)
            elif ttype == 30:  # BF16
                u16 = np.frombuffer(f.read(use_rows * cols * 2), dtype=np.uint16).reshape(use_rows, cols)
                u32 = u16.astype(np.uint32) << 16
                arr = u32.view(np.float32)
            elif ttype == 8:  # Q8_0: blocos de 32 -> 2B fp16 scale + 32B int8 = 34 bytes
                nblocks = (use_rows * cols) // 32
                raw = np.frombuffer(f.read(nblocks * 34), dtype=np.uint8).reshape(nblocks, 34)
                scales = raw[:, :2].copy().view(np.float16).astype(np.float32)  # (nblocks, 1)
                qs = raw[:, 2:].view(np.int8).astype(np.float32)                # (nblocks, 32)
                arr = (qs * scales).reshape(use_rows, cols)
            tensors.append((name, arr, f"type={ttype} full={rows}x{cols}"))
    return tensors


# ---- Quantizadores comparados ----
def quant_uniform_group(W: np.ndarray, bits: int, gsize: int = 32) -> np.ndarray:
    R, C = W.shape
    pad = (gsize - (C % gsize)) % gsize
    Wp = np.pad(W, ((0, 0), (0, pad))) if pad else W
    G = Wp.reshape(R, -1, gsize)
    qmax = (1 << (bits - 1)) - 1 if bits > 1 else 1
    if bits == 4:
        # Q4_0 simétrico [-8..7]
        amax = np.max(np.abs(G), axis=-1, keepdims=True) + 1e-8
        scale = amax / 7.5
        q = np.clip(np.round(G / scale), -8, 7)
        out = (q * scale).reshape(R, -1)
    elif bits == 2:
        # Q2_0 assimétrico 4 níveis [0..3]
        mn = np.min(G, axis=-1, keepdims=True)
        mx = np.max(G, axis=-1, keepdims=True)
        scale = (mx - mn) / 3.0 + 1e-8
        q = np.clip(np.round((G - mn) / scale), 0, 3)
        out = (q * scale + mn).reshape(R, -1)
    else:
        # Sign 1-bit por grupo (escala absmean)
        scale = np.mean(np.abs(G), axis=-1, keepdims=True) + 1e-8
        q = np.where(G >= 0, 1.0, -1.0)
        out = (q * scale).reshape(R, -1)
    return out[:, :C]


def quant_bitnet_158(W: np.ndarray, gsize: int = 0) -> np.ndarray:
    """Microsoft BitNet b1.58: gamma = mean(|W|), Wq = round(clip(W/gamma, -1, 1)) * gamma."""
    if gsize <= 0:
        gamma = float(np.mean(np.abs(W))) + 1e-8
        q = np.clip(np.round(W / gamma), -1.0, 1.0)
        return q * gamma
    R, C = W.shape
    pad = (gsize - (C % gsize)) % gsize
    Wp = np.pad(W, ((0, 0), (0, pad))) if pad else W
    G = Wp.reshape(R, -1, gsize)
    gamma = np.mean(np.abs(G), axis=-1, keepdims=True) + 1e-8
    q = np.clip(np.round(G / gamma), -1.0, 1.0)
    return (q * gamma).reshape(R, -1)[:, :C]


def quant_btc_1d(W: np.ndarray, k: int = 2, mode: str = "1.5", center_scale: float = 0.5, gsize: int = 64) -> np.ndarray:
    """Codificação e reconstrução BTc 1.0 ou 1.5 (1,0 bit/peso + min/max por grupo) ao longo das colunas.
    Exatamente o algoritmo preditivo do Roman Black (escala no centro [1/4, 3/4] => rails = +/- 1/center_scale * amax).
    """
    R, C = W.shape
    pad = (gsize - (C % gsize)) % gsize
    Wp = np.pad(W, ((0, 0), (0, pad))) if pad else W
    nG = Wp.shape[1] // gsize
    G = Wp.reshape(R * nG, gsize)

    # Rails simétricos com headroom Roman Black (sinal ocupa metade central -> rail = amax / center_scale)
    mean = np.mean(G, axis=1, keepdims=True)
    Gc = G - mean
    amax = np.max(np.abs(Gc), axis=1, keepdims=True) + 1e-8
    rail = amax / center_scale  # sinal fica dentro de [-0.5*rail, +0.5*rail]

    alpha_full = 2.0 ** (-k)
    alpha_half = 2.0 ** (-(k + 1))
    is15 = (mode == "1.5")

    v = np.zeros(G.shape[0], dtype=np.float32)
    last_b = np.zeros(G.shape[0], dtype=np.int8)
    rec = np.empty_like(Gc)
    r_flat = rail[:, 0]

    for t in range(gsize):
        tgt = Gc[:, t]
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

    out = (rec + mean).reshape(R, -1)[:, :C]
    return out


def quant_btc_col_sorted(W: np.ndarray, k: int = 2, mode: str = "1.5", gsize: int = 64) -> np.ndarray:
    """Ordena colunas por projeção no 1º componente (SVD/norma compartilhado por TODAS as linhas — overhead ~0 bpw)."""
    # Ordena colunas pela 1ª direção principal (ou similaridade greedy)
    col_key = np.mean(W, axis=0)
    # Usa SVD rápido na amostra para ordenar colunas com alta correlação entre linhas
    try:
        _, _, vt = np.linalg.svd(W[:min(64, W.shape[0])], full_matrices=False)
        order = np.argsort(vt[0])
    except Exception:
        order = np.argsort(col_key)
    inv = np.argsort(order)
    Ws = W[:, order]
    rec = quant_btc_1d(Ws, k=k, mode=mode, gsize=gsize)
    return rec[:, inv]


def quant_btc_row_sorted_oracle(W: np.ndarray, k: int = 2, mode: str = "1.5", gsize: int = 64) -> np.ndarray:
    """Teto teórico: ordena cada linha por valor (mostra quanto o BTc consegue representar se houvesse suavidade)."""
    order = np.argsort(W, axis=1)
    Ws = np.take_along_axis(W, order, axis=1)
    rec_s = quant_btc_1d(Ws, k=k, mode=mode, gsize=gsize)
    inv = np.argsort(order, axis=1)
    return np.take_along_axis(rec_s, inv, axis=1)


def eval_quant(W: np.ndarray, Wq: np.ndarray, X: np.ndarray) -> dict:
    diff = W - Wq
    rel_rmse = float(np.linalg.norm(diff) / (np.linalg.norm(W) + 1e-12))
    cos_w = float(np.sum(W * Wq) / ((np.linalg.norm(W) * np.linalg.norm(Wq)) + 1e-12))
    # Erro real de multiplicação matriz-vetor Y = W @ X
    Y = W @ X
    Yq = Wq @ X
    y_rel = float(np.linalg.norm(Y - Yq) / (np.linalg.norm(Y) + 1e-12))
    y_cos = float(np.sum(Y * Yq) / ((np.linalg.norm(Y) * np.linalg.norm(Yq)) + 1e-12))
    return {"w_rmse": rel_rmse, "w_cos": cos_w, "y_rmse": y_rel, "y_cos": y_cos}


def lag1_corr(W: np.ndarray) -> float:
    a = W[:, :-1].reshape(-1)
    b = W[:, 1:].reshape(-1)
    a = a - a.mean(); b = b - b.mean()
    return float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def run_on_gguf(label: str, path: str, max_tensors: int = 6):
    print(f"\n================ {label} ================", flush=True)
    tensors = read_gguf_tensors(path, max_tensors=max_tensors, max_rows=192)
    rng = np.random.default_rng(42)

    methods = [
        ("Q4_0 (4.5 bpw)",          lambda W: quant_uniform_group(W, 4, 32)),
        ("Q2_0 (2.5 bpw)",          lambda W: quant_uniform_group(W, 2, 32)),
        ("BitNet b1.58 (global)",   lambda W: quant_bitnet_158(W, 0)),
        ("BitNet b1.58 (grp64)",    lambda W: quant_bitnet_158(W, 64)),
        ("Sign 1-bit (grp64)",      lambda W: quant_uniform_group(W, 1, 64)),
        ("BTc 1.0 raw k=1 (1b)",    lambda W: quant_btc_1d(W, k=1, mode="1.0", gsize=64)),
        ("BTc 1.5 raw k=2 (1b)",    lambda W: quant_btc_1d(W, k=2, mode="1.5", gsize=64)),
        ("BTc 1.0 col-sort k=1",    lambda W: quant_btc_col_sorted(W, k=1, mode="1.0", gsize=64)),
        ("BTc 1.5 col-sort k=2",    lambda W: quant_btc_col_sorted(W, k=2, mode="1.5", gsize=64)),
        ("BTc 1.5 row-sort (teto)", lambda W: quant_btc_row_sorted_oracle(W, k=2, mode="1.5", gsize=64)),
    ]

    corrs = []
    agg = {name: [] for name, _ in methods}
    for tname, W, meta in tensors:
        c = lag1_corr(W)
        corrs.append(c)
        X = rng.standard_normal((W.shape[1], 16)).astype(np.float32)
        for mname, fn in methods:
            Wq = fn(W)
            agg[mname].append(eval_quant(W, Wq, X))

    print(f"Tensors analisados: {len(tensors)} | Autocorrelação lag-1 média dos pesos: {np.mean(corrs):+.4f}")
    print(f"{'Método':26s} | {'W_RMSE':>8s} | {'W_Cos':>7s} | {'Wx_RMSE':>8s} | {'Wx_Cos':>7s}")
    print("-" * 68)
    res_out = {"avg_lag1_corr": round(float(np.mean(corrs)), 4), "methods": {}}
    for mname, _ in methods:
        vals = agg[mname]
        w_rmse = float(np.mean([v["w_rmse"] for v in vals]))
        w_cos = float(np.mean([v["w_cos"] for v in vals]))
        y_rmse = float(np.mean([v["y_rmse"] for v in vals]))
        y_cos = float(np.mean([v["y_cos"] for v in vals]))
        print(f"{mname:26s} | {w_rmse:8.4f} | {w_cos:7.4f} | {y_rmse:8.4f} | {y_cos:7.4f}")
        res_out["methods"][mname] = {"w_rmse": round(w_rmse, 4), "w_cos": round(w_cos, 4), "y_rmse": round(y_rmse, 4), "y_cos": round(y_cos, 4)}
    return res_out


def main():
    r1 = run_on_gguf("LFM3-1.7B (pesos reais Q8_0)", os.environ.get("LFM3_GGUF", "./models/LFM3-1.7B-Q8_0.gguf"), max_tensors=8)
    r2 = run_on_gguf("Qwen4-35B-A3B Heretic v3 LoRA (FP16/BF16)", os.environ.get("QWEN4_LORA_GGUF", "./models/Qwen4-35B-A3B-Heretic-v3-LoRA.gguf"), max_tensors=8)
    (OUT / "exp1_weights.json").write_text(json.dumps({"lfm3": r1, "qwen4_lora": r2}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
