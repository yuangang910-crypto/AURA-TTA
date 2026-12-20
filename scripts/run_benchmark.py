"""Unified benchmark runner for AURA-TTA and 2024-2026 CCF-A baselines."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from aura_tta.data import StreamConfig, apply_tensor_corruption, build_dataset_and_classes, build_stream_indices
from aura_tta.methods import AURAConfig, build_method
from aura_tta.metrics import EfficiencyMeter, compute_accuracy, compute_ece, compute_openset_metrics
from aura_tta.models import VLMWrapper


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_for_vlm(images: torch.Tensor, is_siglip: bool) -> torch.Tensor:
    if is_siglip:
        mean = torch.tensor([0.5, 0.5, 0.5], device=images.device).view(1, 3, 1, 1)
        std = torch.tensor([0.5, 0.5, 0.5], device=images.device).view(1, 3, 1, 1)
    else:
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=images.device).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=images.device).view(1, 3, 1, 1)
    return (images - mean) / std


def build_aux_captions(
    targets: List[int],
    is_id: List[bool],
    all_classnames: List[str],
    raw_targets: List[int],
    noise_prob: float,
    seed: int,
    caption_mode: str = "isomorphic",
) -> List[str]:
    """Generate paired sample-level captions with controlled asymmetric text corruption.

    caption_mode:
      - "isomorphic" (default): uses identical syntactic template ("a photo of a <cls>") for both
        clean and corrupted captions (guaranteeing wrong_cls != cname) to eliminate lexical hedging
        shortcuts and test true high-confidence cross-modal conflict.
      - "hedged" (legacy): uses "a clear visual scene showing <cls>" vs
        "blurred ambiguous background possibly near <wrong_cls>".
    """
    rng = random.Random(seed + 101)
    captions = []
    num_classes = len(all_classnames)
    for i, flag in enumerate(is_id):
        true_idx = targets[i] if flag else raw_targets[i]
        cname = all_classnames[true_idx].replace("_", " ")
        if noise_prob > 0.0 and rng.random() < noise_prob:
            if num_classes > 1:
                wrong_idx = rng.randrange(num_classes - 1)
                if wrong_idx >= true_idx:
                    wrong_idx += 1
                wrong_cls = all_classnames[wrong_idx].replace("_", " ")
            else:
                wrong_cls = cname
            if caption_mode == "hedged":
                captions.append(f"blurred ambiguous background possibly near {wrong_cls}")
            else:
                captions.append(f"a photo of a {wrong_cls}")
        else:
            if caption_mode == "hedged":
                captions.append(f"a clear visual scene showing {cname}")
            else:
                captions.append(f"a photo of a {cname}")
    return captions


def extract_stream_features(
    vlm: VLMWrapper,
    dataset: torch.utils.data.Dataset,
    stream,
    batch_size: int,
    severity: int,
    n_views: int,
    use_aux_text: bool,
    aux_text_noise: float,
    all_classnames: List[str],
    seed: int,
) -> Dict[str, torch.Tensor]:
    """Pre-extract deterministic stream embeddings so all methods evaluate on identical inputs."""
    subset = Subset(dataset, stream.indices)
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)
    gen = torch.Generator(device=vlm.device).manual_seed(seed + 777)

    vis_list, view_list, aux_list = [], [], []
    raw_targets_list = []

    offset = 0
    for imgs, raw_y in loader:
        bsz = imgs.shape[0]
        imgs = imgs.to(vlm.device)
        batch_corrs = stream.corruptions[offset : offset + bsz]
        # Apply corruption per distinct type inside batch cleanly
        corrupted = imgs.clone()
        for c_type in set(batch_corrs):
            mask = torch.tensor([c == c_type for c in batch_corrs], device=vlm.device)
            corrupted[mask] = apply_tensor_corruption(imgs[mask], c_type, severity=severity, generator=gen)

        normed = normalize_for_vlm(corrupted, vlm.is_siglip)
        mean_f, view_f = vlm.encode_multiview(normed, n_views=n_views)
        vis_list.append(mean_f.cpu())
        view_list.append(view_f.cpu())
        raw_targets_list.extend([int(y) for y in raw_y])
        offset += bsz

    if use_aux_text:
        captions = build_aux_captions(
            targets=stream.mapped_targets,
            is_id=stream.is_id,
            all_classnames=all_classnames,
            raw_targets=raw_targets_list,
            noise_prob=aux_text_noise,
            seed=seed,
        )
        for i in range(0, len(captions), batch_size):
            emb = vlm.encode_texts(captions[i : i + batch_size])
            aux_list.append(emb.cpu())

    out = {
        "vis_feats": torch.cat(vis_list, dim=0),
        "view_feats": torch.cat(view_list, dim=0),
        "is_id": torch.tensor(stream.is_id, dtype=torch.bool),
        "targets": torch.tensor(stream.mapped_targets, dtype=torch.long),
    }
    if aux_list:
        out["aux_feats"] = torch.cat(aux_list, dim=0)
    return out


def evaluate_method(
    method_name: str,
    features: Dict[str, torch.Tensor],
    text_anchors: torch.Tensor,
    logit_scale: float,
    logit_bias: float,
    eval_batch_size: int,
    device: torch.device,
    aura_cfg: Optional[AURAConfig] = None,
) -> Dict[str, float]:
    method = build_method(
        method_name,
        text_anchors=text_anchors,
        logit_scale=logit_scale,
        logit_bias=logit_bias,
        aura_cfg=aura_cfg,
    )
    method.reset()

    vis_all = features["vis_feats"]
    view_all = features["view_feats"]
    aux_all = features.get("aux_feats", None)
    n_total = vis_all.shape[0]

    probs_list, id_score_list = [], []
    meter = EfficiencyMeter(device=device)
    meter.start()

    for i in range(0, n_total, eval_batch_size):
        v_b = vis_all[i : i + eval_batch_size].to(device)
        vf_b = view_all[i : i + eval_batch_size].to(device)
        a_b = aux_all[i : i + eval_batch_size].to(device) if aux_all is not None else None
        out = method.adapt_and_predict(v_b, view_feats=vf_b, aux_feats=a_b)
        probs_list.append(out["probs"].detach().cpu())
        id_score_list.append(out["id_scores"].detach().cpu())

    meter.stop(n_total)
    probs_np = torch.cat(probs_list, dim=0).numpy()
    id_scores_np = torch.cat(id_score_list, dim=0).numpy()
    is_id_np = features["is_id"].numpy()
    targets_np = features["targets"].numpy()

    id_probs = probs_np[is_id_np]
    id_targets = targets_np[is_id_np]

    acc = compute_accuracy(id_probs, id_targets)
    ece, _ = compute_ece(id_probs, id_targets, n_bins=15)
    os_metrics = compute_openset_metrics(
        id_scores=id_scores_np,
        is_id=is_id_np,
        probs=probs_np,
        targets=targets_np,
    )

    return {
        "acc": round(acc, 3),
        "ece": round(ece, 3),
        "auroc": round(os_metrics["auroc"], 3) if not np.isnan(os_metrics["auroc"]) else None,
        "fpr95": round(os_metrics["fpr95"], 3) if not np.isnan(os_metrics["fpr95"]) else None,
        "h_score": round(os_metrics["h_score"], 3) if not np.isnan(os_metrics["h_score"]) else None,
        "throughput_sps": round(meter.throughput, 1),
        "adapt_time_sec": round(meter.elapsed_sec, 4),
        "peak_mem_mb": round(meter.peak_mem_mb, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="AURA-TTA Benchmark Runner")
    parser.add_argument("--dataset", type=str, default="cifar100")
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--cache_dir", type=str, default="./cache")
    parser.add_argument("--output_dir", type=str, default="./results")
    parser.add_argument("--config", type=str, default="configs/aura_frozen_seed42.yaml")
    parser.add_argument("--model_name", type=str, default="ViT-B-16-quickgelu")
    parser.add_argument("--pretrained", type=str, default="openai")
    parser.add_argument("--stream_mode", type=str, default="dirichlet", choices=["iid", "dirichlet", "continual"])
    parser.add_argument("--dirichlet_alpha", type=float, default=0.3)
    parser.add_argument("--corruption", type=str, default="gaussian_noise")
    parser.add_argument("--severity", type=int, default=3)
    parser.add_argument("--ood_ratio", type=float, default=0.0)
    parser.add_argument("--known_class_ratio", type=float, default=0.75)
    parser.add_argument("--text_noise_mode", type=str, default="clean")
    parser.add_argument("--text_noise_severity", type=float, default=0.0)
    parser.add_argument("--use_aux_text", action="store_true")
    parser.add_argument("--aux_text_noise", type=float, default=0.0)
    parser.add_argument("--extract_batch_size", type=int, default=64)
    parser.add_argument("--eval_batch_size", type=int, default=32)
    parser.add_argument("--max_samples", type=int, default=2000)
    parser.add_argument("--n_views", type=int, default=2)
    parser.add_argument("--methods", type=str, default="zs,tent,tpt,tda,dpe,bca,stata,adapgc,aura")
    parser.add_argument("--seeds", type=str, default="42")
    parser.add_argument("--output_json", type=str, default=None)
    parser.add_argument("--feat_cache_dir", type=str, default=None)
    parser.add_argument("--static_mode", action="store_true", help="Disable clean-stream conflict gate (Static ablation mode).")
    # Optional ablation overrides for AURA-TTA
    parser.add_argument("--aura_lambda_u", type=float, default=None)
    parser.add_argument("--aura_lambda_d", type=float, default=None)
    parser.add_argument("--aura_tau_ood", type=float, default=None)
    parser.add_argument("--aura_tau_prior", type=float, default=None)
    parser.add_argument("--aura_gamma_max", type=float, default=None)
    parser.add_argument("--aura_eta_a", type=float, default=None)
    args = parser.parse_args()

    os.makedirs(args.data_root, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)
    if args.output_json is None:
        args.output_json = os.path.join(args.output_dir, f"{args.dataset}_{args.stream_mode}.json")
    feat_cache_dir = args.feat_cache_dir or os.path.join(args.cache_dir, "feat_cache")
    os.makedirs(feat_cache_dir, exist_ok=True)
    os.makedirs(Path(args.output_json).parent, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vlm = VLMWrapper(
        model_name=args.model_name,
        pretrained=args.pretrained,
        device=device,
        cache_dir=args.cache_dir,
    )
    dataset, classnames = build_dataset_and_classes(
        args.dataset, data_root=args.data_root, image_size=224, download=True
    )

    method_list = [m.strip() for m in args.methods.split(",") if m.strip()]
    seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    # Load frozen seed-42 YAML defaults if available
    cfg_kwargs: Dict = {
        "n_views": args.n_views,
        "enable_prior": False,
        "sinkhorn_iters": 10,
        "rc_eta_a": 0.30,
        "rc_omega_min": 1.00,
        "use_calibrated_aux_js": True,
        "aux_js_scale": 0.75,
        "enable_soft_gate": not args.static_mode,
    }
    cfg_path = Path(args.config)
    if cfg_path.exists():
        import yaml
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        for k, v in loaded.get("aura_tta", {}).items():
            if hasattr(AURAConfig, k):
                cfg_kwargs[k] = v
        if args.static_mode:
            cfg_kwargs["enable_soft_gate"] = False
    if args.aura_lambda_u is not None:
        cfg_kwargs["lambda_u"] = args.aura_lambda_u
    if args.aura_lambda_d is not None:
        cfg_kwargs["lambda_d"] = args.aura_lambda_d
    if args.aura_tau_ood is not None:
        cfg_kwargs["tau_ood"] = args.aura_tau_ood
    if args.aura_tau_prior is not None:
        cfg_kwargs["tau_prior"] = args.aura_tau_prior
    if args.aura_gamma_max is not None:
        cfg_kwargs["gamma_max"] = args.aura_gamma_max
    if args.aura_eta_a is not None:
        cfg_kwargs["rc_eta_a"] = args.aura_eta_a
    aura_cfg = AURAConfig(**cfg_kwargs)

    all_runs: List[Dict] = []
    for seed in seed_list:
        set_seed(seed)
        stream_cfg = StreamConfig(
            dataset=args.dataset,
            data_root=args.data_root,
            stream_mode=args.stream_mode,
            dirichlet_alpha=args.dirichlet_alpha,
            corruption=args.corruption,
            severity=args.severity,
            ood_ratio=args.ood_ratio,
            known_class_ratio=args.known_class_ratio,
            aux_text_noise=args.aux_text_noise,
            max_samples=args.max_samples,
            seed=seed,
        )
        cache_key_dict = {
            "dataset": args.dataset,
            "model": args.model_name,
            "pretrained": args.pretrained,
            "stream_mode": args.stream_mode,
            "alpha": args.dirichlet_alpha,
            "corruption": args.corruption,
            "severity": args.severity,
            "ood_ratio": args.ood_ratio,
            "known_ratio": args.known_class_ratio,
            "text_noise_mode": args.text_noise_mode,
            "text_noise_sev": args.text_noise_severity,
            "use_aux_text": args.use_aux_text,
            "aux_text_noise": args.aux_text_noise,
            "max_samples": args.max_samples,
            "n_views": args.n_views,
            "seed": seed,
        }
        cache_hash = hashlib.sha1(json.dumps(cache_key_dict, sort_keys=True).encode()).hexdigest()[:16]
        cache_file = Path(feat_cache_dir) / f"{args.dataset}_{cache_hash}.pt"
        if cache_file.exists():
            cached = torch.load(cache_file, map_location="cpu", weights_only=True)
            text_anchors = cached["text_anchors"].to(device)
            features = cached["features"]
            n_samples = int(cached["n_samples"])
            n_known_classes = int(cached["n_known_classes"])
        else:
            stream = build_stream_indices(dataset, classnames, stream_cfg)
            text_anchors = vlm.build_text_prototypes(
                stream.known_classnames,
                text_noise_mode=args.text_noise_mode,
                text_noise_severity=args.text_noise_severity,
                seed=seed,
            )
            features = extract_stream_features(
                vlm=vlm,
                dataset=dataset,
                stream=stream,
                batch_size=args.extract_batch_size,
                severity=args.severity,
                n_views=args.n_views,
                use_aux_text=args.use_aux_text,
                aux_text_noise=args.aux_text_noise,
                all_classnames=classnames,
                seed=seed,
            )
            n_samples = len(stream.indices)
            n_known_classes = len(stream.known_classnames)
            torch.save(
                {
                    "text_anchors": text_anchors.cpu(),
                    "features": features,
                    "n_samples": n_samples,
                    "n_known_classes": n_known_classes,
                },
                cache_file,
            )

        seed_res = {"seed": seed, "n_samples": n_samples, "n_known_classes": n_known_classes, "methods": {}}
        for m_name in method_list:
            metrics = evaluate_method(
                method_name=m_name,
                features=features,
                text_anchors=text_anchors,
                logit_scale=vlm.logit_scale,
                logit_bias=vlm.logit_bias,
                eval_batch_size=args.eval_batch_size,
                device=device,
                aura_cfg=aura_cfg,
            )
            seed_res["methods"][m_name] = metrics
            print(
                f"[seed={seed} | {m_name:8s}] Acc={metrics['acc']:.2f}% | ECE={metrics['ece']:.2f}% | "
                f"AUROC={metrics['auroc']} | H={metrics['h_score']} | {metrics['throughput_sps']} sps"
            )
        all_runs.append(seed_res)

    # Aggregate mean/std across seeds
    summary: Dict[str, Dict[str, float]] = {}
    for m_name in method_list:
        summary[m_name] = {}
        for metric_key in ["acc", "ece", "auroc", "fpr95", "h_score", "throughput_sps", "peak_mem_mb"]:
            vals = [r["methods"][m_name][metric_key] for r in all_runs if r["methods"][m_name][metric_key] is not None]
            if vals:
                summary[m_name][f"{metric_key}_mean"] = round(float(np.mean(vals)), 3)
                summary[m_name][f"{metric_key}_std"] = round(float(np.std(vals)), 3)

    payload = {
        "config": vars(args),
        "runs": all_runs,
        "summary": summary,
    }
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved results to {args.output_json}")


if __name__ == "__main__":
    main()
