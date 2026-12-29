# AURA-TTA: Decoupled Evidential Routing and Mass-Gated Adaptation for Open-World Multimodal Streams

[![IEEE TPAMI](https://img.shields.io/badge/IEEE-TPAMI%20Submission-00629B.svg)](https://github.com/yuangang910-crypto/AURA-TTA)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official repository for **"AURA-TTA: Decoupled Evidential Routing and Mass-Gated Adaptation for Open-World Multimodal Streams"**.

> **TL;DR:** Deployed vision-language models (VLMs) lose both accuracy and calibration under coupled open-world shifts (label skew, OOD contamination, and corrupted captions). **AURA-TTA** is a training-free, vision-anchored streaming adapter that combines decoupled evidential reliability routing, $L$-step log-Sinkhorn KL-UOT over cone-separated visual prototypes, and an open-loop feedforward conflict gate—achieving **93.85% Acc / 0.96% ECE** on SigLIP ImageNet-R and **86.86% Acc / 3.35% ECE** on CLIP ImageNet-R at **0.76 ms/image** adapter overhead without backpropagation or per-dataset retuning.

---

## News
- **[2026-12]** Released updated documentation, frozen configuration (`configs/default.yaml`), dataset preparation guide (`data/DATA_PREP.md`), and publication-grade architecture/result visualizations aligned with the latest manuscript.

---

## Motivation & Problem Overview

<p align="center">
  <img src="assets/teaser.png" width="95%" alt="AURA-TTA Motivation and Open-World Failure Modes"/>
</p>

Under coupled non-stationary streams (`Dir(0.3)` class-prior skew + `25%` OOD inputs + `35%` caption mismatch):
- **Gradient-based TTA** amplifies early pseudo-label errors into drift;
- **Training-free caches** admit misrouted captions and OOD samples into class prototypes;
- **Balanced OT** enforces uniform marginals that force OOD samples onto known classes.

---

## Method Architecture

<p align="center">
  <img src="assets/framework.png" width="98%" alt="AURA-TTA End-to-End Architecture"/>
</p>

**Key Components:**
1. **Decoupled Evidential Routing (Stage I):** Estimates visual reliability $\alpha_i^{(v)}$ strictly from frozen visual embeddings and cone-separated visual prototypes ($\partial \alpha_i^{(v)}/\partial \mathbf{u}_i = 0$), blocking hallucinated captions from corrupting visual memory.
2. **Reliability-Weighted KL-UOT Guard (Stage II):** Solves $L=10$ log-Sinkhorn iterations over a FIFO buffer ($W=128$) with reliability-weighted source marginals ($\eta_a = 0.30$), shedding OOD mass while protecting visual EMA updates ($\rho_p = 0.92$).
3. **Mass-Gated Anchor Shrinkage & Feedforward Conflict Gate (Stage III):** Shrinks transport residuals toward frozen VLM anchors without per-backbone step tuning, while an open-loop conflict gate ($g_{\mathrm{aux},t}, g_{\mathrm{reg},t}$) restores exact zero-shot predictions on clean streams ($\bar{g}_{\mathrm{reg}} \le 0.013$).

---

## Main Quantitative Highlights

<p align="center">
  <img src="assets/results_pareto.png" width="92%" alt="Accuracy-ECE Pareto Frontier and Reliability Diagrams"/>
</p>

| Benchmark (10-Seed Shifted Streams) | Backbone | Best Multimodal Baseline (Acc / ECE) | **AURA-TTA (Default)** (Acc / ECE / H-Score) |
| :--- | :--- | :---: | :---: |
| **ImageNet-R Coupled** (`Dir(0.3)+25%OOD+35%Txt`) | CLIP ViT-B/16 | `TDA-ZScore` (83.69% / 11.18%) · `StatA` (83.36% / 2.50%) | **86.86%** / 3.35% / 80.32% |
| **ImageNet-R Coupled** (`Dir(0.3)+25%OOD+35%Txt`) | SigLIP ViT-B/16 | `StatA` (93.64% / 5.62%) · `AdaODD` (84.25% / 4.00%) | **93.85%** / **0.96%** / **87.43%** |
| **Oxford-Pets Asym+Open** (`35%` caption mismatch) | CLIP ViT-B/16 | `StatA-ZScore` (80.40% / 4.73%) | **84.61%** / 3.77% / **74.13%** |
| **ImageNetV2-C (1,000-Class)** | CLIP ViT-B/16 | `StatA` (67.92% / 6.72%) | **69.73%** / **4.60%** / **69.48%** |
| **Native UPMC Food-101** (`35%` title mismatch) | CLIP ViT-B/16 | `StatA` (76.82% / 2.34%) | **77.89%** / 2.87% / 78.17% |

<p align="center">
  <img src="assets/qualitative_cases.png" width="95%" alt="Qualitative Open-World Routing and OOD Rejection Cases"/>
</p>

---

## Repository Structure

```text
AURA-TTA/
├── README.md
├── assets/                     # Paper figures exported at 300 DPI
│   ├── teaser.png
│   ├── framework.png
│   ├── results_pareto.png
│   └── qualitative_cases.png
├── configs/
│   └── default.yaml            # Frozen Table 2 hyperparameters (calibrated once on CIFAR-100-C seed 42)
├── data/
│   └── DATA_PREP.md            # Official dataset links, directory layout, and 10-seed split protocol
├── aura_tta/                   # Core training-free streaming adapter (Stage I-III + Conflict Gate)
├── baselines/                  # Unified frozen-feature wrappers for TTA baselines
└── scripts/                    # Reproduction scripts for Core-4, 1K-class, Video, and UPMC Food-101
```

---

## Quick Start

### 1. Installation
```bash
git clone https://github.com/yuangang910-crypto/AURA-TTA.git
cd AURA-TTA
conda create -n aura_tta python=3.10 -y
conda activate aura_tta
pip install torch torchvision open_clip_torch timm scipy scikit-learn pyyaml tqdm
```

### 2. Data & Frozen Feature Preparation
Follow [`data/DATA_PREP.md`](data/DATA_PREP.md) to download the public benchmarks (ImageNet-R, CIFAR-100-C, Oxford-Pets, ImageNetV2/-C, UCF101-10, HMDB51, UPMC Food-101) and extract cached CLIP / SigLIP embeddings.

### 3. Run Streaming Adaptation
```bash
# Default frozen configuration (Table 2, transferred unchanged across all benchmarks & backbones)
python run_stream.py --config configs/default.yaml --dataset imagenet_r --backbone clip_vit_b16 --seeds 0-9
python run_stream.py --config configs/default.yaml --dataset imagenet_r --backbone siglip_vit_b16 --seeds 0-9
python run_stream.py --config configs/default.yaml --dataset upmc_food101 --caption_noise 0.35 --seeds 0-9
```

---

## Citation

If you find this work useful in your research, please consider citing:

```bibtex
@article{zhao2026auratta,
  title   = {AURA-TTA: Decoupled Evidential Routing and Mass-Gated Adaptation for Open-World Multimodal Streams},
  author  = {Zhao, Fangyuan and Huang, Yawen and Cai, Ziyun and Zhang, Tengfei and Jing, Xiao-Yuan and Wu, Xian and Shao, Ling},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)},
  year    = {2026}
}
```

## Acknowledgements

Our benchmark pipeline builds upon open-source VLM and TTA implementations including [OpenCLIP](https://github.com/mlfoundations/open_clip), [TDA](https://github.com/kdiAAA/TDA), and [StatA](https://github.com/MaxZanella/StatA). We thank the authors for making their code and pretrained weights publicly available.
