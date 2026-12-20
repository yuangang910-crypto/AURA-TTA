"""Unified Vision-Language Model wrapper (CLIP / SigLIP) via open_clip."""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F

STANDARD_TEMPLATES: List[str] = [
    "a photo of a {}.",
    "a blurry photo of a {}.",
    "a photo of the {}.",
    "a good photo of a {}.",
    "a close-up photo of a {}.",
    "a rendition of a {}.",
    "itap of a {}.",
]


def _corrupt_text(
    text: str,
    mode: str,
    severity: float,
    rng: random.Random,
) -> str:
    """Apply controlled text-side degradation to simulate asymmetric prompt/caption noise."""
    if mode == "clean" or severity <= 0.0:
        return text
    if mode == "char_noise":
        chars = list(text)
        n_corrupt = max(1, int(len(chars) * 0.15 * severity))
        alphabet = "abcdefghijklmnopqrstuvwxyz "
        for idx in rng.sample(range(len(chars)), min(n_corrupt, len(chars))):
            chars[idx] = rng.choice(alphabet)
        return "".join(chars)
    if mode == "word_drop":
        words = text.split()
        if len(words) <= 1:
            return text
        keep_prob = max(0.25, 1.0 - 0.18 * severity)
        kept = [w for w in words if rng.random() < keep_prob]
        if not kept:
            kept = [rng.choice(words)]
        return " ".join(kept)
    if mode == "ambiguous_prefix":
        distractors = [
            "unrelated background clutter, blurry scene, maybe",
            "low quality noisy capture possibly showing",
            "uncertain object silhouette near",
        ]
        if severity >= 2:
            return f"{rng.choice(distractors)} {text}"
        return f"noisy photo of {text}"
    raise ValueError(f"Unsupported text noise mode: {mode}")


class VLMWrapper(nn.Module):
    """Unified wrapper supporting CLIP and SigLIP with frozen/prompt-tunable forward passes."""

    def __init__(
        self,
        model_name: str = "ViT-B-16",
        pretrained: str = "openai",
        device: Optional[torch.device] = None,
        cache_dir: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.pretrained = pretrained
        self.is_siglip = "siglip" in model_name.lower()

        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
            cache_dir=cache_dir,
            device=self.device,
        )
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @property
    def logit_scale(self) -> float:
        with torch.no_grad():
            scale = self.model.logit_scale.exp().clamp(max=100.0).item()
        return float(scale)

    @property
    def logit_bias(self) -> float:
        if hasattr(self.model, "logit_bias") and self.model.logit_bias is not None:
            return float(self.model.logit_bias.item())
        return 0.0

    @torch.no_grad()
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized visual embeddings [B, D]."""
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
            feats = self.model.encode_image(images.to(self.device))
        return F.normalize(feats.float(), dim=-1)

    @torch.no_grad()
    def encode_multiview(
        self,
        images: torch.Tensor,
        n_views: int = 2,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode original + horizontally flipped / lightly jittered views.

        Returns:
            mean_feat: L2-normalized mean visual embedding [B, D]
            view_feats: L2-normalized per-view embeddings [B, V, D]
        """
        imgs = images.to(self.device)
        views = [self.encode_image(imgs)]
        if n_views >= 2:
            flipped = torch.flip(imgs, dims=[-1])
            views.append(self.encode_image(flipped))
        if n_views >= 3:
            # Slight center crop (90% zoom) resized back to input resolution
            h, w = imgs.shape[-2], imgs.shape[-1]
            ch, cw = int(h * 0.9), int(w * 0.9)
            top, left = (h - ch) // 2, (w - cw) // 2
            cropped = F.interpolate(
                imgs[:, :, top : top + ch, left : left + cw],
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )
            views.append(self.encode_image(cropped))

        view_feats = torch.stack(views, dim=1)  # [B, V, D]
        mean_feat = F.normalize(view_feats.mean(dim=1), dim=-1)
        return mean_feat, view_feats

    @torch.no_grad()
    def build_text_prototypes(
        self,
        classnames: Sequence[str],
        templates: Optional[Sequence[str]] = None,
        text_noise_mode: str = "clean",
        text_noise_severity: float = 0.0,
        seed: int = 42,
    ) -> torch.Tensor:
        """Encode class text prototypes [K, D] with optional text-side degradation."""
        tpls = list(templates) if templates is not None else STANDARD_TEMPLATES
        rng = random.Random(seed)
        class_embeddings = []
        for name in classnames:
            clean_name = name.replace("_", " ")
            prompts = [
                _corrupt_text(t.format(clean_name), text_noise_mode, text_noise_severity, rng)
                for t in tpls
            ]
            tokens = self.tokenizer(prompts).to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
                emb = self.model.encode_text(tokens)
            emb = F.normalize(emb.float(), dim=-1)
            proto = F.normalize(emb.mean(dim=0), dim=-1)
            class_embeddings.append(proto)
        return torch.stack(class_embeddings, dim=0)  # [K, D]

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str]) -> torch.Tensor:
        """Encode arbitrary per-sample text strings [B, D] for paired multimodal benchmarks."""
        tokens = self.tokenizer(list(texts)).to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
            emb = self.model.encode_text(tokens)
        return F.normalize(emb.float(), dim=-1)

    def compute_logits(
        self,
        img_feats: torch.Tensor,
        text_protos: torch.Tensor,
        scale_override: Optional[float] = None,
    ) -> torch.Tensor:
        """Compute scaled similarity logits [B, K]."""
        scale = scale_override if scale_override is not None else self.logit_scale
        logits = scale * (img_feats @ text_protos.t())
        if self.is_siglip and scale_override is None:
            logits = logits + self.logit_bias
        return logits
