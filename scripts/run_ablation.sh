#!/usr/bin/env bash
# Reproduce Main Table 5 (Constructive Build-up & Ablations) and Table 6 (Source-Marginal & 50k OOD Burst)
set -e

# Table 5: Core ablations on ImageNet-R CLIP Coupled
python run_stream.py --config configs/default.yaml --dataset imagenet_r --backbone clip_vit_b16 --ablation full_suite --seeds 0-9

# Table 6: 50k long-horizon OOD burst (eta_a = 0.0 vs. 0.30)
python run_stream.py --config configs/default.yaml --dataset imagenet_r --backbone clip_vit_b16 --horizon 50000 --eta_a 0.00 --seeds 0-4
python run_stream.py --config configs/default.yaml --dataset imagenet_r --backbone clip_vit_b16 --horizon 50000 --eta_a 0.30 --seeds 0-4
