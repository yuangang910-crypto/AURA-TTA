#!/usr/bin/env bash
# Reproduce Main Table 3 (ImageNet-R CLIP & SigLIP) and Table 4 (CIFAR-100-C & Oxford-Pets)
set -e

python run_stream.py --config configs/default.yaml --dataset imagenet_r --backbone clip_vit_b16 --shift coupled --seeds 0-9
python run_stream.py --config configs/default.yaml --dataset imagenet_r --backbone siglip_vit_b16 --shift coupled --seeds 0-9
python run_stream.py --config configs/default.yaml --dataset cifar100_c --backbone clip_vit_b16 --shift mixed_vis_only --seeds 0-9
python run_stream.py --config configs/default.yaml --dataset oxford_pets --backbone clip_vit_b16 --shift asym_open --seeds 0-9
