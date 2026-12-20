# AURA-TTA: Reliability-Coupled Closed-Loop Test-Time Adaptation for Open-World Multimodal Streams

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)

Official open-source implementation of the IEEE TPAMI paper:

> **AURA-TTA: Reliability-Coupled Closed-Loop Test-Time Adaptation for Open-World Multimodal Streams**

AURA-TTA is a training-free, zero-backpropagation test-time adaptation (TTA) framework for Vision-Language Models (CLIP, SigLIP) deployed on non-stationary open-world multimodal streams experiencing four coupled hazards simultaneously: **asynchronous multimodal degradation**, **non-i.i.d. label skew**, **open-set OOD contamination**, and **confidence calibration collapse**.

<p align="center">
  <img src="assets/fig1_architecture.png" alt="AURA-TTA Architecture Overview" width="100%">
</p>

---

## Key Highlights

- **Single-Signal Closed-Loop Architecture**: A unified visual reliability estimate $\alpha_i^{(v)}$ couples four lightweight modules in a single forward pass:
  1. **Evidential Routing**: Dirichlet evidence-based modality fusion with temperature-calibrated cross-modal Jensen-Shannon divergence (`aux_js_scale = 0.75`).
  2. **Reliability-Coupled Unbalanced Optimal Transport (RC-UOT)**: Single-parameter reference-measure coupling ($\eta_a = 0.30$, $\omega_{\min} = 1.00$, $L = 10$ Sinkhorn steps, FIFO window $W = 128$) that suppresses high-conflict OOD leakage by **$7.6\times$** in the hardest decile ($D_1$).
  3. **Mass-Gated Anchor Shrinkage**: Adaptive logit shrinkage toward frozen zero-shot anchors ($\gamma_{\max} = 0.55$) preserving calibration under distribution shift.
  4. **Smooth Internal Conflict Gate**: Automatically reverts to exact Zero-Shot inference on clean streams (zero accuracy/calibration harm) while activating full adaptation under multimodal shift.
- **Strong Multi-Hazard & External Validity**:
  - Outperforms the strongest baseline (StatA) by **+4.61% mean $\mathrm{HV}_3$** across multi-hazard CLIP and SigLIP suites under a single frozen seed-42 configuration.
  - Transfers zero-shot across CNN/large backbones (CLIP-RN50, CLIP-ViT-L/14) and real BLIP-base captions without hyperparameter retuning.
  - Runs at **0.265 ms/image** (batch-32 post-warmup) with **+3.7 MB** peak VRAM overhead.

---

## Repository Structure

```text
AURA-TTA/
├── aura_tta/                  # Core library
│   ├── data/
│   │   └── streams.py         # Non-stationary Dir(alpha) + OOD + multimodal noise stream builder
│   ├── methods/
│   │   ├── aura.py            # AURA-TTA (Evidential Routing, RC-UOT, Anchor Shrinkage, Conflict Gate)
│   │   └── baselines.py       # 11 TTA baselines (TDA, BCA, StatA, Bal-OT, Sel-TTA, ROSITA, etc.)
│   ├── models/
│   │   └── vlm_wrapper.py     # Unified OpenCLIP / SigLIP feature & prototype wrapper
│   └── metrics.py             # Acc, ECE, AUROC, H-Score, HV3, Brier, NLL, tail-safety metrics
├── scripts/
│   ├── run_benchmark.py       # Single-suite multi-method benchmark runner
│   ├── run_core4_eval.py      # Reproducible 10-seed Core-4 multi-hazard evaluation suite
│   └── palette.py             # Okabe-Ito colorblind-safe plotting palette
├── configs/
│   └── aura_frozen_seed42.yaml # Frozen default hyperparameters (zero test-set retuning)
├── assets/
│   └── fig1_architecture.png  # Architecture diagram (Fig. 1)
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

## Installation

```bash
git clone https://github.com/<YOUR_GITHUB_USERNAME>/AURA-TTA.git
cd AURA-TTA
pip install -r requirements.txt
```

> **Note**: Pretrained VLM weights (e.g., `ViT-B-16-quickgelu`, `ViT-SO400M-14-SigLIP`, `RN50`, `ViT-L-14`) are automatically downloaded via `open_clip_torch` into `--cache_dir` on first run. Datasets (`ImageNet-R`, `CIFAR-100-C`, `Oxford-Pets`, etc.) should be placed under `--data_root`.

---

## Quick Start

### 1. Run a Single Benchmark Suite

Evaluate AURA-TTA (Default Gated) and baselines on `ImageNet-R` under the coupled multi-hazard stream (`Dir(0.3) + 25% OOD + 35% Text Noise`):

```bash
python scripts/run_benchmark.py \
  --dataset imagenet_r \
  --model ViT-B-16-quickgelu \
  --pretrained openai \
  --config configs/aura_frozen_seed42.yaml \
  --data_root ./data \
  --cache_dir ./cache \
  --output_dir ./results \
  --seeds 42 123 2026 777 999 101 202 303 404 505
```

Pass `--static_mode` to disable the Smooth Internal Conflict Gate and isolate always-on shift dynamics.

### 2. Reproduce the 10-Seed Core-4 Multi-Hazard Suite

```bash
python scripts/run_core4_eval.py \
  --suites imr_clip imr_siglip cifar100_mixed oxford_pets \
  --config configs/aura_frozen_seed42.yaml \
  --data_root ./data \
  --cache_dir ./cache \
  --output_dir ./results/core4
```

---

## Frozen Default Configuration

All results in the paper use a **single frozen configuration** ([configs/aura_frozen_seed42.yaml](configs/aura_frozen_seed42.yaml)) selected once on a seed-42 pilot stream and held constant across all datasets, backbones, and shift regimes:

| Parameter | Value | Role |
| :--- | :---: | :--- |
| `use_calibrated_aux_js` / `aux_js_scale` | `true` / `0.75` | Temperature-calibrated cross-modal JS routing |
| `rc_eta_a` / `rc_omega_min` | `0.30` / `1.00` | Single-parameter RC-UOT reference-measure coupling |
| `sinkhorn_iters` ($L$) | `10` | Unbalanced Sinkhorn iterations (certified $L_{\text{pred}} \le 9.1$) |
| `buffer_size` ($W$) | `128` | FIFO sliding adaptation buffer |
| `enable_prior` ($\lambda_\pi$) | `false` (`0.0`) | Prior-Off default for non-stationary streams |
| `gamma_max` ($\gamma_{\max}$) | `0.55` | Upper bound for mass-gated anchor shrinkage |
| `enable_soft_gate` | `true` | Smooth Internal Conflict Gate (Gated default) |

---

## Summary of Main Results (10-Seed Mean)

| Benchmark Suite | Vis-ZS ($\mathrm{HV}_3$) | StatA ($\mathrm{HV}_3$) | **AURA-TTA Gated ($\mathrm{HV}_3$)** | Gain vs. StatA |
| :--- | :---: | :---: | :---: | :---: |
| ImageNet-R Coupled (CLIP ViT-B/16) | 52.73 | 64.31 | **64.86** | +0.55 |
| ImageNet-R Coupled (SigLIP SO400M) | 69.51 | 77.26 | **79.74** | +2.48 |
| CIFAR-100-C Mixed (CLIP ViT-B/16) | 19.20 | 18.96 | **19.78** | +0.82 |
| Oxford-Pets Asym+Open (CLIP ViT-B/16) | 41.85 | 47.19 | **61.82** | +14.63 |
| **Core-4 Mean** | 45.82 | 51.94 | **56.55** | **+4.61** |

---

## Citation

If you find this repository useful for your research, please cite:

```bibtex
@article{aura_tta_tpami,
  title   = {AURA-TTA: Reliability-Coupled Closed-Loop Test-Time Adaptation for Open-World Multimodal Streams},
  author  = {Anonymous Authors},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)},
  year    = {2027}
}
```

## License

This project is released under the [MIT License](LICENSE).
