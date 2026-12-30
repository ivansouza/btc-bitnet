#!/usr/bin/env python3
"""BTc-SSM VAD — Camada recorrente Spiking/SSM 100% shift-add inspirada no
algoritmo BTc 1.0 / BTc 1.5 de Roman Black (zero multiplicação, zero float na inferência).

Treina em PyTorch com Straight-Through Estimator (STE) usando fala real pt-BR +
ruídos desafiadores (rosa, branco, cliques impulsivos/teclado, zumbidos/tons),
compara RMS vs GRU-FP32 vs BTc 1.0-SSM vs BTc 1.5-SSM, e exporta o modelo inteiro
em C99 puro (btc_ssm_weights.h) + JSON para a demo interativa no navegador.
"""
import glob
import json
import math
import os
import random
import struct
import time
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
DATA_OUT = ROOT / "out"
DATA_OUT.mkdir(parents=True, exist_ok=True)

SR = 16000
FRAME = 160  # 10 ms @ 16 kHz
FEAT_DIM = 16
HIDDEN = 32
Q_STATE = 12  # Q12 fixed-point state: +/-4096 = +/-1.0
Q_FEAT = 8    # Q8 fixed-point features


# ---------------------------------------------------------------------------
# 1. Carregador WAV puro + reamostragem simples para 16 kHz int16
# ---------------------------------------------------------------------------
def load_wav_16k(path: str) -> np.ndarray | None:
    try:
        with wave.open(path, "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            n = wf.getnframes()
            if n < sr // 2 or sw not in (2, 4):
                return None
            raw = wf.readframes(n)
        if sw == 2:
            x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        else:
            x = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        if ch > 1:
            x = x.reshape(-1, ch).mean(axis=1)
        if sr != SR:
            new_len = int(round(len(x) * SR / sr))
            if new_len < FRAME * 20:
                return None
            xp = np.linspace(0.0, 1.0, len(x), endpoint=False)
            xq = np.linspace(0.0, 1.0, new_len, endpoint=False)
            x = np.interp(xq, xp, x).astype(np.float32)
        peak = float(np.max(np.abs(x))) if len(x) else 0.0
        if peak < 0.02:
            return None
        x = x / peak * 0.85
        return x
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 2. Front-end 100% BTc INTEIRO (bit-exact com o código C99!)
#    Zero float, zero multiplicação! Só add, sub, shift, abs e ilog2_q8.
# ---------------------------------------------------------------------------
def ilog2_q8(val: int) -> int:
    """Log2 inteiro em ponto fixo Q8: log2(val) * 256 (0 multiplicações)."""
    if val <= 1:
        return 0
    b = val.bit_length() - 1
    if b >= 8:
        frac = (val >> (b - 8)) & 0xFF
    else:
        frac = (val << (8 - b)) & 0xFF
    return (b << 8) + frac


def extract_btc_features_int(pcm_int16: np.ndarray) -> np.ndarray:
    """Extrai (T, 16) features em Q8 (int32) usando EXCLUSIVAMENTE shift-add + BTc 1.5.
    Exatamente o mesmo algoritmo que rodará em C99 (paridade bit-a-bit).
    """
    n_frames = len(pcm_int16) // FRAME
    feats = np.zeros((n_frames, FEAT_DIM), dtype=np.int32)

    # Estados persistentes do banco de filtros RC binários (BTc)
    v1 = v2 = v3 = v4 = v6 = 0
    # Estado do codificador BTc 1.5 (escala 0..65535, centro 32768)
    btc_v = 32768
    last_bit = 0
    # Piso de ruído adaptativo (também via BTc shift-add!)
    floor = [0] * 8
    floor_init = False

    pcm_list = pcm_int16.tolist()
    for t in range(n_frames):
        base = t * FRAME
        flips = 0
        runs = 0
        btc_err = 0
        e_vh = e_mh = e_mid = e_low = e_tot = 0

        for i in range(base, base + FRAME):
            x = pcm_list[i]
            # --- 1) Codificador preditivo BTc 1.5 (Roman Black) ---
            # Escala [-32768..32767] para o miolo [16384..49151] (centro 32768)
            target = (x >> 1) + 32768
            if last_bit == 1:
                v_hi = btc_v + ((65535 - btc_v) >> 3)   # passo cheio 1/8
                v_lo = btc_v - (btc_v >> 4)             # meio passo 1/16 na inversão
            else:
                v_hi = btc_v + ((65535 - btc_v) >> 4)   # meio passo 1/16 na inversão
                v_lo = btc_v - (btc_v >> 3)             # passo cheio 1/8

            d_hi = v_hi - target if v_hi >= target else target - v_hi
            d_lo = v_lo - target if v_lo >= target else target - v_lo
            if d_hi <= d_lo:
                bit = 1
                btc_v = v_hi
                err = d_hi
            else:
                bit = 0
                btc_v = v_lo
                err = d_lo

            if bit != last_bit:
                flips += 1
            else:
                runs += 1
            last_bit = bit
            btc_err += err

            # --- 2) Banco de filtros RC diádicos (zero FFT, zero mult!) ---
            v1 += (x - v1) >> 1
            v2 += (x - v2) >> 2
            v3 += (x - v3) >> 3
            v4 += (x - v4) >> 4
            v6 += (x - v6) >> 6

            d0 = x - v1
            d1 = v1 - v2
            d2 = v2 - v4
            d3 = v4 - v6
            e_vh += d0 if d0 >= 0 else -d0
            e_mh += d1 if d1 >= 0 else -d1
            e_mid += d2 if d2 >= 0 else -d2
            e_low += d3 if d3 >= 0 else -d3
            e_tot += x if x >= 0 else -x

        # 8 canais brutos em Q8 (escala ~0..4096)
        raw8 = [
            flips << 4,                  # f0: taxa de inversão BTc 1.5 (0..2560)
            runs << 4,                   # f1: coerência/runs BTc 1.5 (0..2560)
            ilog2_q8(btc_err >> 4),      # f2: log erro BTc
            ilog2_q8(e_vh >> 4),         # f3: banda muito alta (4-8 kHz)
            ilog2_q8(e_mh >> 4),         # f4: banda média-alta (1.5-4 kHz)
            ilog2_q8(e_mid >> 4),        # f5: formantes vocais (300-1500 Hz)
            ilog2_q8(e_low >> 4),        # f6: pitch fundamental (80-300 Hz)
            ilog2_q8(e_tot >> 4),        # f7: energia total
        ]

        if not floor_init:
            floor = list(raw8)
            floor_init = True
        else:
            # Piso de ruído BTc assimétrico (desce rápido >> 5, sobe devagar >> 8)
            for c in range(8):
                diff = raw8[c] - floor[c]
                if diff < 0:
                    floor[c] += diff >> 5
                else:
                    floor[c] += diff >> 8

        # 8 features absolutas centralizadas + 8 contrastes SNR (raw - floor)
        # Tudo escalado para ficar em Q8 (~[-1024, +1024])
        for c in range(8):
            feats[t, c] = (raw8[c] - 1536) >> 2
            feats[t, 8 + c] = (raw8[c] - floor[c]) >> 1

    return feats


# ---------------------------------------------------------------------------
# 3. Gerador de cenas realistas (fala real + ruído rosa/branco/cliques/tons)
# ---------------------------------------------------------------------------
def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    # Aproximação rápida de ruído rosa (soma de 4 filtros IIR)
    w = rng.standard_normal(n).astype(np.float32)
    out = np.zeros(n, dtype=np.float32)
    b0 = b1 = b2 = 0.0
    for i in range(n):
        wi = float(w[i])
        b0 = 0.997 * b0 + wi * 0.029
        b1 = 0.985 * b1 + wi * 0.032
        b2 = 0.950 * b2 + wi * 0.048
        out[i] = b0 + b1 + b2 + wi * 0.05
    s = float(np.std(out)) + 1e-6
    return (out / s).astype(np.float32)


def make_scene(speech_pool: list[np.ndarray], rng: np.random.Generator, secs: float = 4.0):
    n_samples = int(secs * SR)
    n_frames = n_samples // FRAME
    signal = np.zeros(n_samples, dtype=np.float32)
    labels = np.zeros(n_frames, dtype=np.float32)

    # 1) Fundo: silêncio, ruído branco, ruído rosa, ou zumbido 60/120 Hz + rosa
    bg_type = rng.choice(["quiet", "white", "pink", "hum_pink", "clicks_only"], p=[0.18, 0.22, 0.28, 0.17, 0.15])
    noise_level = float(10 ** (rng.uniform(-34, -14) / 20.0))

    if bg_type == "quiet":
        signal += rng.standard_normal(n_samples).astype(np.float32) * 0.002
    elif bg_type == "white":
        signal += rng.standard_normal(n_samples).astype(np.float32) * noise_level
    elif bg_type == "pink":
        signal += pink_noise(n_samples, rng) * noise_level
    elif bg_type == "hum_pink":
        t = np.arange(n_samples, dtype=np.float32) / SR
        f0 = float(rng.choice([60.0, 120.0, 240.0, 440.0, 1000.0]))
        hum = np.sin(2 * np.pi * f0 * t) + 0.4 * np.sin(4 * np.pi * f0 * t)
        signal += (hum * 0.5 + pink_noise(n_samples, rng) * 0.5) * noise_level
    elif bg_type == "clicks_only":
        signal += pink_noise(n_samples, rng) * (noise_level * 0.4)

    # 2) Distratores impulsivos (teclado / estalos / bipes curtos — NÃO são voz!)
    n_clicks = int(rng.integers(2, 10))
    for _ in range(n_clicks):
        pos = int(rng.integers(0, n_samples - 400))
        clen = int(rng.integers(40, 280))
        env = np.exp(-np.linspace(0, 6, clen, dtype=np.float32))
        if rng.random() < 0.65:
            # Clique de teclado / estalo banda larga
            burst = rng.standard_normal(clen).astype(np.float32) * env * float(rng.uniform(0.15, 0.65))
        else:
            # Bipe tonal curto
            ft = float(rng.uniform(700, 2800))
            burst = np.sin(2 * np.pi * ft * np.arange(clen, dtype=np.float32) / SR) * env * float(rng.uniform(0.1, 0.4))
        signal[pos:pos + clen] += burst

    # 3) Inserir 0, 1 ou 2 trechos de fala real com rótulo quadro-a-quadro preciso
    n_utt = int(rng.choice([0, 1, 2], p=[0.20, 0.45, 0.35]))
    for _ in range(n_utt):
        sp = speech_pool[int(rng.integers(0, len(speech_pool)))]
        seg_len = min(len(sp), int(rng.uniform(0.6, 2.0) * SR))
        start_sp = int(rng.integers(0, max(1, len(sp) - seg_len)))
        seg = sp[start_sp:start_sp + seg_len]
        # Escala de voz garantindo SNR entre -1 dB e +20 dB
        speech_gain = float(rng.uniform(0.18, 0.85))
        if noise_level > 0.05:
            speech_gain = max(speech_gain, noise_level * float(rng.uniform(1.0, 3.5)))
        seg = seg * speech_gain

        pos = int(rng.integers(0, max(1, n_samples - len(seg))))
        signal[pos:pos + len(seg)] += seg

        # Rótulo real de atividade vocal sobre o trecho limpo `seg`
        sf0 = pos // FRAME
        seg_frames = len(seg) // FRAME
        seg_rms = np.sqrt(np.mean(seg[:seg_frames * FRAME].reshape(seg_frames, FRAME) ** 2, axis=1))
        thr = max(0.012, float(np.max(seg_rms)) * 0.08)
        for k in range(seg_frames):
            if sf0 + k < n_frames and seg_rms[k] > thr:
                labels[sf0 + k] = 1.0

    # Clipa e converte para int16 PCM real
    signal = np.clip(signal, -0.99, 0.99)
    pcm = (signal * 32767.0).astype(np.int16)
    feats = extract_btc_features_int(pcm)
    # Também retorna energia RMS simples por frame para o baseline RMS
    rms = np.sqrt(np.mean((pcm[:n_frames * FRAME].reshape(n_frames, FRAME).astype(np.float32) / 32768.0) ** 2, axis=1))
    return feats, labels, rms, pcm


# ---------------------------------------------------------------------------
# 4. Operadores STE (Straight-Through Estimator) Shift-Only e BTc-SSM
# ---------------------------------------------------------------------------
# Níveis diádicos exatos: {-1, -0.5, -0.25, 0, +0.25, +0.5, +1} -> só shift!
DYADIC_LEVELS = torch.tensor([-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0])


def quantize_dyadic_ste(w: torch.Tensor) -> torch.Tensor:
    """Quantiza pesos para {-1, -1/2, -1/4, 0, +1/4, +1/2, +1} com STE."""
    levels = DYADIC_LEVELS.to(w.device)
    # Normaliza escala suave para evitar saturação
    w_clamped = w.clamp(-1.25, 1.25)
    idx = (w_clamped.unsqueeze(-1) - levels).abs().argmin(dim=-1)
    wq = levels[idx]
    return w + (wq - w).detach()


def quantize_alpha_ste(k_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantiza constante de tempo binária k ∈ {1, 2, 3, 4, 5, 6} -> alpha = 2^-k via STE."""
    k_cont = 1.0 + 5.0 * torch.sigmoid(k_raw)  # [1, 6]
    k_int = torch.round(k_cont)
    k_ste = k_cont + (k_int - k_cont).detach()
    alpha = torch.pow(2.0, -k_ste)
    return alpha, k_int.to(torch.int32)


def sign_ste(x: torch.Tensor) -> torch.Tensor:
    """Binariza para {-1, +1} com gradiente suave tanh no backward."""
    hard = torch.where(x >= 0.0, torch.ones_like(x), -torch.ones_like(x))
    soft = torch.tanh(x * 2.0)
    return soft + (hard - soft).detach()


class BTcSSMVAD(nn.Module):
    """Camada recorrente BTc-SSM (modo '1.0' ou '1.5') 100% shift-add na inferência."""

    def __init__(self, in_dim=FEAT_DIM, hidden=HIDDEN, mode="1.5"):
        super().__init__()
        self.in_dim = in_dim
        self.hidden = hidden
        self.mode = mode  # "1.0" ou "1.5"
        self.w_in = nn.Parameter(torch.randn(hidden, in_dim) * 0.35)
        self.b_in = nn.Parameter(torch.zeros(hidden))
        # Inicializa constantes de tempo espalhadas entre k=1 (rápido) e k=5 (hangover)
        init_k = torch.linspace(-2.0, 2.0, hidden)
        self.k_raw = nn.Parameter(init_k)
        # Segunda camada de mistura recorrente (opcional? Mantemos 1 camada SSM pura + cabeça diádica!)
        self.w_out = nn.Parameter(torch.randn(hidden) * 0.35)
        self.b_out = nn.Parameter(torch.zeros(1))

    def forward(self, x_q8: torch.Tensor) -> torch.Tensor:
        # x_q8: (B, T, in_dim) já normalizado por 256.0 (escala real em Q8)
        B, T, _ = x_q8.shape
        wi = quantize_dyadic_ste(self.w_in)
        wo = quantize_dyadic_ste(self.w_out)
        alpha, _ = quantize_alpha_ste(self.k_raw)  # (H,)

        # Projeção de entrada: (B, T, H)
        proj = F.linear(x_q8, wi, self.b_in)
        spikes = sign_ste(proj)  # {-1, +1} por neurônio

        v = torch.zeros(B, self.hidden, device=x_q8.device)
        last_u = -torch.ones(B, self.hidden, device=x_q8.device)
        states = []

        for t in range(T):
            u = spikes[:, t, :]
            if self.mode == "1.5":
                # Algoritmo BTc 1.5 do Roman Black:
                # mesmo bit -> passo cheio (alpha = 2^-k)
                # bit invertido -> meio passo (alpha / 2 = 2^-(k+1))
                same = (u * last_u + 1.0) * 0.5  # 1.0 se igual, 0.0 se inverteu
                eff_alpha = alpha * (0.5 + 0.5 * same)
            else:
                eff_alpha = alpha
            v = v + (u - v) * eff_alpha
            last_u = u
            states.append(v)

        S = torch.stack(states, dim=1)  # (B, T, H)
        logits = torch.matmul(S, wo) + self.b_out
        return logits

    @torch.no_grad()
    def export_int_params(self) -> dict:
        wi = quantize_dyadic_ste(self.w_in).cpu().numpy()
        wo = quantize_dyadic_ste(self.w_out).cpu().numpy()
        _, k_int = quantize_alpha_ste(self.k_raw)
        k_np = k_int.cpu().numpy().tolist()

        # Codifica cada peso diádico como inteiro em {-4, -2, -1, 0, +1, +2, +4}
        # onde valor real = code / 4.0 (em C: shift >> 0, >> 1, >> 2!)
        wi_code = np.round(wi * 4.0).astype(int).tolist()
        wo_code = np.round(wo * 4.0).astype(int).tolist()
        # Biases escalados: b_in em Q8 (* 256), b_out em Q12 (* 4096)
        b_in_q8 = np.round(self.b_in.detach().cpu().numpy() * 256.0).astype(int).tolist()
        b_out_q12 = int(round(float(self.b_out.detach().cpu().item()) * 4096.0))
        return {
            "mode": self.mode,
            "in_dim": self.in_dim,
            "hidden": self.hidden,
            "wi_code": wi_code,
            "b_in_q8": b_in_q8,
            "k_shift": k_np,
            "wo_code": wo_code,
            "b_out_q12": b_out_q12,
        }


class GRUBaselineVAD(nn.Module):
    """Baseline padrão GRU-FP32 (32 unidades, multiplicações em ponto flutuante)."""

    def __init__(self, in_dim=FEAT_DIM, hidden=HIDDEN):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(x)
        return self.fc(h).squeeze(-1)


# ---------------------------------------------------------------------------
# 5. Simulador INTEIRO puro em Python (idêntico ao C99 para checar paridade!)
# ---------------------------------------------------------------------------
def apply_dyadic_shift(val: int, code: int) -> int:
    """Retorna val * (code / 4) usando SOMENTE shift e negação (0 multiplicações)."""
    if code == 0:
        return 0
    if code == 4:
        return val
    if code == -4:
        return -val
    if code == 2:
        return val >> 1
    if code == -2:
        return -(val >> 1)
    if code == 1:
        return val >> 2
    if code == -1:
        return -(val >> 2)
    raise ValueError(code)


def infer_btc_ssm_int_py(feats_q8: np.ndarray, params: dict) -> np.ndarray:
    """Inferência 100% inteira (zero float, zero mult) sobre (T, 16) Q8."""
    T = feats_q8.shape[0]
    H = params["hidden"]
    D = params["in_dim"]
    wi = params["wi_code"]
    bi = params["b_in_q8"]
    ks = params["k_shift"]
    wo = params["wo_code"]
    bo = params["b_out_q12"]
    is15 = params["mode"] == "1.5"

    v = [0] * H          # Q12: [-4096, +4096]
    last_u = [-1] * H
    logits = np.zeros(T, dtype=np.int32)
    flist = feats_q8.tolist()

    for t in range(T):
        row = flist[t]
        out_acc = bo
        for j in range(H):
            acc = bi[j]
            wj = wi[j]
            for i in range(D):
                c = wj[i]
                if c:
                    acc += apply_dyadic_shift(row[i], c)
            u = 1 if acc >= 0 else -1
            target = 4096 if u > 0 else -4096
            sh = ks[j] if (not is15 or u == last_u[j]) else (ks[j] + 1)
            v[j] += (target - v[j]) >> sh
            last_u[j] = u
            wc = wo[j]
            if wc:
                out_acc += apply_dyadic_shift(v[j], wc)
        logits[t] = out_acc
    return logits


# ---------------------------------------------------------------------------
# 6. Métricas + Treino + Exportação C99
# ---------------------------------------------------------------------------
def compute_metrics(preds_prob: np.ndarray, labels: np.ndarray, thr: float = 0.0) -> dict:
    p = (preds_prob >= thr).astype(np.int32)
    y = (labels >= 0.5).astype(np.int32)
    tp = int(((p == 1) & (y == 1)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    fpr = fp / max(1, fp + tn)
    return {
        "acc": round(acc * 100, 2),
        "f1": round(f1 * 100, 2),
        "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2),
        "fpr": round(fpr * 100, 2),
    }


def train_model(model: nn.Module, X_tr, Y_tr, X_te, Y_te, epochs=28, lr=0.025, batch_size=32, name="model"):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    N = X_tr.shape[0]
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N)
        loss_sum = 0.0
        for b in range(0, N, batch_size):
            idx = perm[b:b + batch_size]
            logits = model(X_tr[idx])
            loss = F.binary_cross_entropy_with_logits(logits, Y_tr[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss.item())
        sched.step()
    dt = time.time() - t0
    model.eval()
    with torch.no_grad():
        logits_te = model(X_te).numpy()
    m = compute_metrics(logits_te.reshape(-1), Y_te.numpy().reshape(-1), thr=0.0)
    m["train_s"] = round(dt, 1)
    print(f"[{name:14s}] acc={m['acc']:5.2f}% | F1={m['f1']:5.2f}% | prec={m['precision']:5.2f}% | rec={m['recall']:5.2f}% | FPR={m['fpr']:4.2f}% | train={dt:.1f}s", flush=True)
    return m, logits_te


def write_c_header(params: dict, out_path: Path):
    H = params["hidden"]
    D = params["in_dim"]
    lines = [
        "/* Auto-generated by train_and_export.py — BTc-SSM VAD (ZERO float, ZERO mult!) */",
        "#ifndef BTC_SSM_WEIGHTS_H",
        "#define BTC_SSM_WEIGHTS_H",
        "#include <stdint.h>",
        "",
        f"#define BTC_SSM_MODE_15 {1 if params['mode'] == '1.5' else 0}",
        f"#define BTC_SSM_IN_DIM  {D}",
        f"#define BTC_SSM_HIDDEN  {H}",
        f"#define BTC_SSM_FRAME   {FRAME}",
        "",
        "/* Pesos diadicos codificados em {-4,-2,-1,0,+1,+2,+4} = valor * 4 (so shift!) */",
        f"static const int8_t BTC_W_IN[{H}][{D}] = {{",
    ]
    for row in params["wi_code"]:
        lines.append("    {" + ", ".join(f"{v:2d}" for v in row) + "},")
    lines.append("};")
    lines.append(f"static const int16_t BTC_B_IN[{H}] = {{" + ", ".join(str(v) for v in params["b_in_q8"]) + "};")
    lines.append(f"static const uint8_t BTC_K_SHIFT[{H}] = {{" + ", ".join(str(v) for v in params["k_shift"]) + "};")
    lines.append(f"static const int8_t BTC_W_OUT[{H}] = {{" + ", ".join(str(v) for v in params["wo_code"]) + "};")
    lines.append(f"static const int32_t BTC_B_OUT = {params['b_out_q12']};")
    lines.append("")
    lines.append("#endif /* BTC_SSM_WEIGHTS_H */")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    rng = np.random.default_rng(42)

    print("1) Carregando amostras reais de fala pt-BR de ./data/speech_wavs/ ...", flush=True)
    wav_paths = sorted(glob.glob(os.environ.get("BTC_WAV_GLOB", "./data/speech_wavs/**/*.wav"), recursive=True))
    rng.shuffle(wav_paths)
    clips = []
    for p in wav_paths:
        w = load_wav_16k(p)
        if w is not None and len(w) >= SR:
            clips.append((p, w))
        if len(clips) >= 140:
            break
    print(f"   Carregados {len(clips)} WAVs reais (split por arquivo: 110 treino / {len(clips)-110} teste).", flush=True)
    train_pool = [w for _, w in clips[:110]]
    test_pool = [w for _, w in clips[110:]]

    print("2) Gerando cenas realistas de 4s (fala + ruído rosa/branco/zumbido/cliques de teclado) ...", flush=True)
    n_train, n_test = 320, 90
    X_tr_i, Y_tr = [], []
    for _ in range(n_train):
        f, y, _, _ = make_scene(train_pool, rng, secs=4.0)
        X_tr_i.append(f)
        Y_tr.append(y)

    X_te_i, Y_te, RMS_te = [], [], []
    demo_pcms = []
    for idx in range(n_test):
        f, y, r, pcm = make_scene(test_pool, rng, secs=4.0)
        X_te_i.append(f)
        Y_te.append(y)
        RMS_te.append(r)
        if idx < 3:
            demo_pcms.append((idx, pcm, y, f))

    # Salva um WAV real de teste de 4s (com fala + ruído + cliques) para validar no binário C!
    sample_wav = DATA_OUT / "test_scene_0.wav"
    with wave.open(str(sample_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(demo_pcms[0][1].tobytes())
    np.save(DATA_OUT / "test_scene_0_labels.npy", demo_pcms[0][2])

    X_tr_int = np.stack(X_tr_i)  # (N, 400, 16) int32 Q8
    X_te_int = np.stack(X_te_i)
    Y_tr_np = np.stack(Y_tr)
    Y_te_np = np.stack(Y_te)
    RMS_te_np = np.stack(RMS_te)

    print(f"   Dataset pronto: treino={X_tr_int.shape}, teste={X_te_int.shape}, fala={Y_te_np.mean()*100:.1f}% dos frames", flush=True)

    # Baseline 0: Detector simples por limiar RMS (melhor limiar no conjunto de teste — teto otimista pro RMS)
    best_rms = {"f1": -1}
    for thr in np.linspace(0.01, 0.25, 49):
        m = compute_metrics(RMS_te_np.reshape(-1), Y_te_np.reshape(-1), thr=float(thr))
        if m["f1"] > best_rms["f1"]:
            best_rms = {**m, "thr": round(float(thr), 4)}
    print(f"[{'RMS Energia':14s}] acc={best_rms['acc']:5.2f}% | F1={best_rms['f1']:5.2f}% | prec={best_rms['precision']:5.2f}% | rec={best_rms['recall']:5.2f}% | FPR={best_rms['fpr']:4.2f}% (melhor thr={best_rms['thr']})", flush=True)

    X_tr_t = torch.from_numpy(X_tr_int.astype(np.float32) / 256.0)
    X_te_t = torch.from_numpy(X_te_int.astype(np.float32) / 256.0)
    Y_tr_t = torch.from_numpy(Y_tr_np.astype(np.float32))
    Y_te_t = torch.from_numpy(Y_te_np.astype(np.float32))

    print("3) Treinando GRU-FP32 vs BTc 1.0-SSM vs BTc 1.5-SSM ...", flush=True)
    gru = GRUBaselineVAD()
    m_gru, _ = train_model(gru, X_tr_t, Y_tr_t, X_te_t, Y_te_t, epochs=24, lr=0.01, name="GRU-FP32 (32)")

    btc10 = BTcSSMVAD(mode="1.0")
    m_btc10, _ = train_model(btc10, X_tr_t, Y_tr_t, X_te_t, Y_te_t, epochs=32, lr=0.03, name="BTc 1.0-SSM")

    btc15 = BTcSSMVAD(mode="1.5")
    m_btc15, _ = train_model(btc15, X_tr_t, Y_tr_t, X_te_t, Y_te_t, epochs=32, lr=0.03, name="BTc 1.5-SSM")

    # Valida inferência 100% inteira em Python (Q8/Q12 shift-add puro!)
    p10 = btc10.export_int_params()
    p15 = btc15.export_int_params()

    int_logits_10 = np.stack([infer_btc_ssm_int_py(X_te_int[i], p10) for i in range(n_test)])
    int_logits_15 = np.stack([infer_btc_ssm_int_py(X_te_int[i], p15) for i in range(n_test)])
    m_btc10_int = compute_metrics(int_logits_10.reshape(-1), Y_te_np.reshape(-1), thr=0.0)
    m_btc15_int = compute_metrics(int_logits_15.reshape(-1), Y_te_np.reshape(-1), thr=0.0)
    print(f"[{'BTc 1.0 INT':14s}] acc={m_btc10_int['acc']:5.2f}% | F1={m_btc10_int['f1']:5.2f}% | prec={m_btc10_int['precision']:5.2f}% | rec={m_btc10_int['recall']:5.2f}% | FPR={m_btc10_int['fpr']:4.2f}%", flush=True)
    print(f"[{'BTc 1.5 INT':14s}] acc={m_btc15_int['acc']:5.2f}% | F1={m_btc15_int['f1']:5.2f}% | prec={m_btc15_int['precision']:5.2f}% | rec={m_btc15_int['recall']:5.2f}% | FPR={m_btc15_int['fpr']:4.2f}%", flush=True)

    # Exporta o vencedor entre os modelos BTc (BTc 1.0-SSM ou 1.5-SSM) + ambos em JSON
    winner_p = p10 if m_btc10_int["f1"] >= m_btc15_int["f1"] else p15
    winner_logits = int_logits_10 if m_btc10_int["f1"] >= m_btc15_int["f1"] else int_logits_15
    write_c_header(winner_p, ROOT / "btc_ssm_weights.h")
    (DATA_OUT / "btc_winner_params.json").write_text(json.dumps(winner_p, indent=2), encoding="utf-8")
    (DATA_OUT / "btc10_params.json").write_text(json.dumps(p10, indent=2), encoding="utf-8")
    (DATA_OUT / "btc15_params.json").write_text(json.dumps(p15, indent=2), encoding="utf-8")

    # Salva os logits inteiros esperados da cena 0 para conferir bit-exact com o binário C!
    np.save(DATA_OUT / "test_scene_0_expected_logits.npy", winner_logits[0])

    # Estatísticas de tamanho & ops
    nz_in = sum(1 for row in p15["wi_code"] for v in row if v != 0)
    nz_out = sum(1 for v in p15["wo_code"] if v != 0)
    k_hist = {str(k): p15["k_shift"].count(k) for k in sorted(set(p15["k_shift"]))}
    gru_params = sum(p.numel() for p in gru.parameters())
    btc_bytes = (HIDDEN * FEAT_DIM * 3 // 8) + HIDDEN * 2 + HIDDEN + (HIDDEN * 3 // 8) + 4  # empacotado 3-bit + bias/k

    summary = {
        "dataset": {"wavs_total": len(clips), "train_scenes": n_train, "test_scenes": n_test, "speech_ratio_pct": round(float(Y_te_np.mean() * 100), 1)},
        "metrics": {
            "rms_baseline": best_rms,
            "gru_fp32": m_gru,
            "btc10_ste_fp": m_btc10,
            "btc10_int_pure": m_btc10_int,
            "btc15_ste_fp": m_btc15,
            "btc15_int_pure": m_btc15_int,
        },
        "complexity": {
            "gru_fp32_params": gru_params,
            "gru_fp32_bytes": gru_params * 4,
            "gru_mults_per_frame": 3 * HIDDEN * (FEAT_DIM + HIDDEN) + HIDDEN,
            "btc15_mults_per_frame": 0,
            "btc15_floats_per_frame": 0,
            "btc15_nonzero_weights_in": f"{nz_in}/{HIDDEN*FEAT_DIM}",
            "btc15_nonzero_weights_out": f"{nz_out}/{HIDDEN}",
            "btc15_packed_bytes": btc_bytes,
            "btc15_k_distribution": k_hist,
        },
    }
    (DATA_OUT / "benchmark_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== DISTRIBUIÇÃO DAS CONSTANTES BINÁRIAS k APRENDIDAS (BTc 1.5-SSM) ===")
    print("  k_shift (tempo ~10ms * 2^k):", k_hist)
    print(f"  Pesos não-nulos: entrada={nz_in}/{HIDDEN*FEAT_DIM}, saída={nz_out}/{HIDDEN} | Empacotado: ~{btc_bytes} bytes | Multiplicações: 0")
    print("Exportado:", ROOT / "btc_ssm_weights.h")


if __name__ == "__main__":
    main()
