#!/usr/bin/env bash
# Reproduce Main Table 7 (1,000-Class ImageNetV2/-C), Table 8 (Video), and Table 10 (Native UPMC Food-101)
set -e

# Table 7: 1,000-class ImageNetV2-1K & ImageNetV2-C
python run_stream.py --config configs/default.yaml --dataset imagenetv2 --backbone clip_vit_b16 --seeds 0-9
python run_stream.py --config configs/default.yaml --dataset imagenetv2_c --backbone clip_vit_b16 --seeds 0-9

# Table 8: Chronological real video streams (UCF101-10 & HMDB51)
python run_stream.py --config configs/default.yaml --dataset ucf101_10 --backbone clip_vit_b16 --seeds 0-9
python run_stream.py --config configs/default.yaml --dataset hmdb51 --backbone clip_vit_b16 --seeds 0-9

# Table 10: Native UPMC Food-101 (Clean & 35% title mismatch)
python run_stream.py --config configs/default.yaml --dataset upmc_food101 --caption_noise 0.00 --backbone clip_vit_b16 --seeds 0-9
python run_stream.py --config configs/default.yaml --dataset upmc_food101 --caption_noise 0.35 --backbone clip_vit_b16 --seeds 0-9
