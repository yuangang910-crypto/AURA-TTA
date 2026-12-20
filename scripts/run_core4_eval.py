"""Reproducible Core-4 multi-hazard benchmark runner for AURA-TTA (IEEE TPAMI).

Runs all four primary multi-hazard suites (ImageNet-R CLIP, ImageNet-R SigLIP,
CIFAR-100-C Mixed, Oxford-Pets Asym+Open) under the frozen seed-42 YAML config.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNNER = PROJECT_ROOT / "scripts" / "run_benchmark.py"

CORE4_SUITES = {
    "imr_clip": [
        "--dataset", "imagenet_r",
        "--model_name", "ViT-B-16-quickgelu", "--pretrained", "openai",
        "--stream_mode", "dirichlet", "--dirichlet_alpha", "0.3",
        "--corruption", "clean", "--severity", "3",
        "--ood_ratio", "0.25", "--known_class_ratio", "0.75",
        "--use_aux_text", "--aux_text_noise", "0.35",
        "--max_samples", "6000",
    ],
    "imr_siglip": [
        "--dataset", "imagenet_r",
        "--model_name", "ViT-B-16-SigLIP", "--pretrained", "webli",
        "--stream_mode", "dirichlet", "--dirichlet_alpha", "0.3",
        "--corruption", "clean", "--severity", "3",
        "--ood_ratio", "0.25", "--known_class_ratio", "0.75",
        "--use_aux_text", "--aux_text_noise", "0.35",
        "--max_samples", "6000",
    ],
    "cifar100_mixed": [
        "--dataset", "cifar100",
        "--model_name", "ViT-B-16-quickgelu", "--pretrained", "openai",
        "--stream_mode", "dirichlet", "--dirichlet_alpha", "0.3",
        "--corruption", "mixed", "--severity", "3",
        "--ood_ratio", "0.25", "--known_class_ratio", "0.75",
        "--max_samples", "2000",
    ],
    "oxford_pets": [
        "--dataset", "oxford_pets",
        "--model_name", "ViT-B-16-quickgelu", "--pretrained", "openai",
        "--stream_mode", "dirichlet", "--dirichlet_alpha", "0.3",
        "--corruption", "mixed", "--severity", "4",
        "--ood_ratio", "0.25", "--known_class_ratio", "0.75",
        "--use_aux_text", "--aux_text_noise", "0.35",
        "--max_samples", "3669",
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Core-4 Multi-Hazard Suites for AURA-TTA")
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--cache_dir", type=str, default="./cache")
    parser.add_argument("--output_dir", type=str, default="./results/core4")
    parser.add_argument("--config", type=str, default="configs/aura_frozen_seed42.yaml")
    parser.add_argument("--seeds", type=str, default="42,123,2026,777,999,101,202,303,404,505")
    parser.add_argument("--methods", type=str, default="zs,tda,dpe,bca,stata,bal_ot,adapgc,aura")
    parser.add_argument("--suites", type=str, default="imr_clip,imr_siglip,cifar100_mixed,oxford_pets")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for suite in [s.strip() for s in args.suites.split(",") if s.strip()]:
        if suite not in CORE4_SUITES:
            raise ValueError(f"Unknown suite '{suite}'. Available: {list(CORE4_SUITES.keys())}")
        cmd = [
            sys.executable, str(RUNNER),
            "--data_root", args.data_root,
            "--cache_dir", args.cache_dir,
            "--output_dir", str(out_dir),
            "--output_json", str(out_dir / f"{suite}.json"),
            "--config", args.config,
            "--seeds", args.seeds,
            "--methods", args.methods,
            *CORE4_SUITES[suite],
        ]
        print(f"\n=== Running Suite: {suite} ===", flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
