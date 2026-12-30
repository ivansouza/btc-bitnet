# BTc-BitNet: Multiscale Shift-Add Recurrence for Ternary Language Models with Reduced KV Cache

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25811767.svg)](https://doi.org/10.5281/zenodo.25811767)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Preprint](https://img.shields.io/badge/Preprint-Zenodo_v0.6_PDF-emerald.svg)](https://zenodo.org/records/25811767)

Official code, bare-metal C99 AVX2 kernels, raw JSON logs, and preprint manuscript for **BTc-BitNet** (*Preprint v0.6*, December 30, 2026 — published on [Zenodo](https://zenodo.org/records/25811767), DOI [`10.5281/zenodo.25811767`](https://doi.org/10.5281/zenodo.25811767)) by **Ivan Souza** (`iva@nsouza.com`).

> **Core idea:** Repurpose Roman Black's 25-year-old 1-bit **Binary Time Constant (BTc 1.0 / BTc 1.5)** shift-add audio encoding algorithm into a multiplier-free multiscale recurrent state-space operator (**BTc-SSM**) interleaved with ternary attention inside BitNet b1.58 and pretrained hybrid LLMs.

---

## Key Empirical Highlights (Preprint Draft v0.6)

| Study | Setting | Key Measured Result | Raw Artifact |
|---|---|---|---|
| **Exp. 1–3a** | Post-hoc weight/KV BTc & QAT damping | **Negative results:** fails on uncorrelated pretrained weights (`LFM3-1.7B`, `Qwen4 LoRA`, lag-1 autocorr `~0.00`) and KV caches (`SmolLM2-135M`); trit-flip QAT damping worsens PPL (`18.32 → 18.74`) | [`results/exp1_weights.json`](results/exp1_weights.json), [`exp2_kv_cache.json`](results/exp2_kv_cache.json), [`exp3_bitnet_qat.json`](results/exp3_bitnet_qat.json) |
| **Exp. 4 & 5A** | 8L ablation & 48-token MQAR | 8L 3:1 BTc 1.5 beats pure BitNet (`15.62` vs. `17.32` PPL, `-75%` KV); 1:1 reaches **`87.14%`** MQAR vs. `77.97%` pure BitNet | [`results/exp4_ablation_8L.json`](results/exp4_ablation_8L.json), [`exp5_bpe_mqar.json`](results/exp5_bpe_mqar.json) |
| **Exp. 7, 8 & 8b** | Official 3-seed **WikiText-2** + Fair 2×2 Factorial | Under an identical frozen ROM multiscale bank: Continuous FP32 EMA `45.46 ± 0.43`, Dyadic EMA `45.48 ± 0.37` (`+0.02` PPL), **BTc 1.0 frozen `45.63 ± 0.03`** (`0` mul, `0` branch; edges pure BitNet `45.69 ± 0.06` at `-75%` KV), BTc 1.5 frozen `45.96 ± 0.15` | [`results/exp7_wikitext2_3seeds.json`](results/exp7_wikitext2_3seeds.json), [`exp8_reviewer_ablations_cpu.json`](results/exp8_reviewer_ablations_cpu.json), [`exp8b_factorial_frozen_cpu.json`](results/exp8b_factorial_frozen_cpu.json) |
| **Exp. 6 & VAD** | Isolated 7B C99 AVX2 mixer & real-audio VAD | `btc15_ssm_decode_step`: `107` AVX2 insns, `0` mul, `0` float, constant **`0.98 µs`** (`D=4096`, `24 KiB`); bit-exact C99 speech VAD (`~304 B`, `0` mul, `9,359×` RT) | [`results/exp6_c99_microbench.json`](results/exp6_c99_microbench.json), [`vad_benchmark_summary.json`](results/vad_benchmark_summary.json) |
| **Exp. 9** | 16,384-step Q12 shift-bias audit & grouped `vpsrad` | 1-op round-to-nearest cuts Q12 DC bias **22×** (`-0.002625 → +0.000121`, `0.99999943` cos vs. FP64); channel-grouped **`btc10_grouped_imm_step`** (`275` insns, `0` mul, `0` float, `0` `vpsravd`) runs in **`0.393 µs/step`** (`1.24×` faster, **`16 KiB/layer`**) | [`c99/exp9_shift_bias_and_grouped_c99.c`](c99/exp9_shift_bias_and_grouped_c99.c) |
| **Sec. 8 (`D3-Multi`)** | **`LFM3-1.7B`** 3/6 Global Full-Attention Swap (L6, L14, L18) | Measured 16K GPU KV cache drops **49.4%** (`194.49 → 98.49 MiB`, `+36 KiB` BTc state); Portuguese OOD PPL improves from `33.74` (`+63.3%`) to **`20.12` (`-2.6%` vs. `20.66` base)**; 50-trial NIAH hits **`29/30` (`96.7%`, CI `83.3–99.4%`)** @ 4K and **`20/20` (`100.0%`, CI `83.9–100.0%`)** @ 16K (**`49/50 = 98.0%`, CI `89.5–99.6%`**) | [`results/l4_v06_d3_multi_report.json`](results/l4_v06_d3_multi_report.json), [`l4_fullattn_d3_report.json`](results/l4_fullattn_d3_report.json), [`l4_v06_d1_lowlr_report.json`](results/l4_v06_d1_lowlr_report.json) |

---

## Repository Structure

```text
btc-bitnet/
├── paper/
│   ├── BTc-BitNet_Preprint_Draft_v0.6.pdf   # 12-page A4 preprint manuscript
│   └── BTc-BitNet_Preprint_Draft_v0.6.html  # Editorial HTML+CSS+SVG source
├── c99/
│   ├── exp6_c99_llm_microbench.c            # Isolated 7B-class AVX2 sequence mixer (0 mul, 0 float)
│   ├── exp9_shift_bias_and_grouped_c99.c    # Q12 16,384-step bias audit + grouped immediate vpsrad
│   └── vad/                                 # Zero-multiply C99 real-audio Speech VAD + PyTorch export
├── experiments/
│   ├── exp1_btc_weights.py                  # Exp. 1: Post-hoc weight BTc falsification
│   ├── exp2_btc_kv_cache.py                 # Exp. 2: Post-hoc KV cache BTc on SmolLM2-135M
│   ├── exp3_bitnet_qat_btc15.py             # Exp. 3a: QAT trit-flip damping falsification
│   ├── exp4_hybrid_ablation.py              # Exp. 4: 8-layer hybrid ratio ablation
│   ├── exp5_bpe_and_mqar.py                 # Exp. 5A/5B: 48-token MQAR & BPE check
│   ├── exp7_wikitext2_3seeds.py             # Exp. 7: Official WikiText-2 (3 seeds: 42, 123, 777)
│   ├── exp8_reviewer_ablations_cpu.py       # Exp. 8: Shift-init audit + BTc vs. EMA ablations
│   ├── exp8b_factorial_frozen_cpu.py        # Exp. 8b: Fair 2x2 frozen-multiscale factorial matrix
│   ├── pilot_lfm3_btc15_l4.py               # Sec. 7.1: LFM3-1.7B Rounds A & B
│   ├── pilot_lfm3_1m_ood_l4.py              # Sec. 7.2: LFM3-1.7B Round C (1.075M FineWeb-Edu + WT2 OOD)
│   ├── pilot_lfm3_fullattn_l4.py            # Sec. 8: LFM3-1.7B Global Full-Attention Surgery (D1 & D3-EN)
│   └── pilot_lfm3_d3_multi_100niah_l4.py    # Sec. 8: LFM3-1.7B D3-Multi + 50-trial NIAH CI + D1-LowLR
├── results/                                 # Complete raw JSON outputs from all experiments
├── Makefile                                 # Build + objdump zero-multiply audit + run Exp. 9
└── requirements.txt
```

---

## Quick Reproduction

### 1. Bare-Metal C99 Kernels & Zero-Multiply Assembly Audit (Linux x86_64 AVX2)

```bash
make test
```

This compiles `exp6_c99_llm_microbench`, `exp9_shift_bias_and_grouped_c99`, and `btc_ssm_vad` with `gcc -O3 -march=native -std=c99`, runs `objdump` verification confirming **0 multiplications and 0 floating-point ops** in all recurrent step kernels (plus **0 `vpsravd`** in `btc10_grouped_imm_step`), and executes the 16,384-step Q12 shift-bias audit and latency benchmark.

To also run the full 1K–64K isolated 7B sequence-mixer micro-benchmark (Exp. 6):

```bash
./build/exp6_c99_llm_microbench
```

### 2. CPU Experiments (Official 3-Seed WikiText-2 & Fair 2×2 Factorial — Exp. 7, 8, 8b)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Download official Salesforce/wikitext (wikitext-2-raw-v1) splits
python3 -c '
from datasets import load_dataset
from pathlib import Path
ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
out = Path("data/wikitext2"); out.mkdir(parents=True, exist_ok=True)
for sp, fn in [("train", "train.txt"), ("validation", "val.txt")]:
    (out / fn).write_text("\n".join(ds[sp]["text"]), encoding="utf-8")
'

python3 experiments/exp7_wikitext2_3seeds.py
python3 experiments/exp8_reviewer_ablations_cpu.py
python3 experiments/exp8b_factorial_frozen_cpu.py
```

### 3. 1.7B Global Full-Attention Surgery on a Single 24 GB GPU (L4 / RTX 3090 / 4090)

Requires Hugging Face access to `LiquidAI/LFM3-1.7B` and prepared plain-text splits in `wikitext2/` (`multilingual_train.txt`, `ood_val.txt`, `val.txt`, `pt_val.txt`):

```bash
# D3-Multi: replace 3/6 Global Full-Attention layers (6, 14, 18) + 50-trial NIAH with Wilson 95% CI
PYTHONPATH=experiments python3 -u experiments/pilot_lfm3_d3_multi_100niah_l4.py \
  --tag D3_Multi --target-layers 6,14,18 \
  --stage1-steps 400 --stage2-steps 250 --stage2-lr 5e-4 \
  --niah-4k 50 --niah-16k 50 --out-dir out_l4_v06/D3_Multi

# D1-LowLR control: replace 1/6 Global Full-Attention layer (14) at 3.3x lower LR
PYTHONPATH=experiments python3 -u experiments/pilot_lfm3_d3_multi_100niah_l4.py \
  --tag D1_LowLR --target-layers 14 \
  --stage1-steps 400 --stage2-steps 200 --stage2-lr 1.5e-4 \
  --niah-4k 0 --niah-16k 0 --out-dir out_l4_v06/D1_LowLR
```

---

## Citation

```bibtex
@misc{souza2026btcbitnet,
  title     = {BTc-BitNet: Multiscale Shift-Add Recurrence for Ternary Language Models with Reduced KV Cache},
  author    = {Souza, Ivan},
  year      = {2026},
  month     = dec,
  version   = {0.6},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25811767},
  url       = {https://doi.org/10.5281/zenodo.25811767}
}
```

Concept DOI (always resolves to the latest version): [`10.5281/zenodo.25811766`](https://doi.org/10.5281/zenodo.25811766).

## License

Released under the [Apache License 2.0](LICENSE). The original BTc 1.0 / BTc 1.5 1-bit sound encoding algorithm is credited to Roman Black (2001).
