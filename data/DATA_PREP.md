# Dataset & Feature Preparation Guide

AURA-TTA evaluates across **image, 1,000-class, chronological video, and native multimodal** benchmarks without redistributing copyrighted raw images.

## 1. Public Benchmarks & Official Sources

| Benchmark | ID / OOD Split | Modality & Protocol | Official Source |
| :--- | :---: | :--- | :--- |
| **ImageNet-R** | 150 / 50 | CLIP & SigLIP (`Dir(0.3)` + 25% OOD + 35% caption noise) | [hendrycks/imagenet-r](https://github.com/hendrycks/imagenet-r) |
| **CIFAR-100-C** | 75 / 25 | Vision-only Mixed corruptions (`seed 42` pilot) | [hendrycks/robustness](https://github.com/hendrycks/robustness) |
| **Oxford-Pets** | 28 / 9 | Asym+Open (35% caption mismatch) | [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) |
| **ImageNetV2 / -C** | 750 / 250 | 1,000-class scale stress test | [modestyachts/ImageNetV2](https://github.com/modestyachts/ImageNetV2) |
| **UCF101-10 & HMDB51** | 8/2 & 40/11 | Chronological real video streams (Motion Blur + JPEG Q=25) | [CRCV UCF101](https://www.crcv.ucf.edu/data/UCF101.php) / [HMDB51](https://serre-lab.clps.brown.edu/resource/hmdb-a-large-human-motion-database/) |
| **UPMC Food-101** | 75 / 26 | Native image + web title pairs (Clean & 35% title mismatch) | [UPMC Food-101](https://visiir.isir.upmc.fr/) |

## 2. Expected Local Directory Tree

```text
data/raw/
├── imagenet-r/
├── cifar-100-c/
├── oxford-pets/
├── imagenetv2/
├── ucf101/
├── hmdb51/
└── upmc-food101/
```

## 3. Backbones & Reproducible Splits
- **Frozen VLM Encoders**: `ViT-B-16` (OpenAI CLIP), `ViT-B-16-SigLIP` (WebLI), plus zero-retuning transfer backbones `RN50` and `ViT-L-14`.
- **10-Seed Protocol**: All main tables report 10-seed means and population standard deviations (`ddof=0`) over identical $B=32$ streaming orders.
