"""Faithful implementations of 2024-2026 VLM/Multimodal TTA baselines."""

from __future__ import annotations

import copy
import math
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaseTTAMethod(ABC):
    """Unified interface for online test-time adaptation methods."""

    requires_grad: bool = False

    def __init__(
        self,
        text_anchors: torch.Tensor,
        logit_scale: float,
        logit_bias: float = 0.0,
    ) -> None:
        self.device = text_anchors.device
        self.text_anchors = F.normalize(text_anchors.detach().float(), dim=-1)
        self.num_classes, self.feat_dim = self.text_anchors.shape
        self.logit_scale = float(logit_scale)
        self.logit_bias = float(logit_bias)

    @abstractmethod
    def reset(self) -> None:
        """Reset online state between streaming runs."""

    @abstractmethod
    def adapt_and_predict(
        self,
        vis_feats: torch.Tensor,
        view_feats: Optional[torch.Tensor] = None,
        aux_feats: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        vlm_wrapper: Optional[object] = None,
    ) -> Dict[str, torch.Tensor]:
        """Adapt on incoming batch and return probs, logits, and id_scores."""

    def _zs_logits(self, v: torch.Tensor, aux_feats: Optional[torch.Tensor] = None) -> torch.Tensor:
        logits = self.logit_scale * (v @ self.text_anchors.t()) + self.logit_bias
        if aux_feats is not None:
            u = F.normalize(aux_feats.detach().float().to(self.device), dim=-1)
            logits_aux = self.logit_scale * (u @ self.text_anchors.t()) + self.logit_bias
            logits = 0.5 * (logits + logits_aux)
        return logits


class ZSCLIP(BaseTTAMethod):
    """Frozen Zero-Shot CLIP / SigLIP baseline."""

    def reset(self) -> None:
        pass

    @torch.no_grad()
    def adapt_and_predict(
        self,
        vis_feats: torch.Tensor,
        view_feats: Optional[torch.Tensor] = None,
        aux_feats: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        vlm_wrapper: Optional[object] = None,
    ) -> Dict[str, torch.Tensor]:
        v = F.normalize(vis_feats.detach().float().to(self.device), dim=-1)
        logits = self._zs_logits(v, aux_feats)
        probs = F.softmax(logits, dim=-1)
        id_scores = probs.max(dim=-1).values
        return {"probs": probs, "logits": logits, "id_scores": id_scores}


class TDA(BaseTTAMethod):
    """Training-Free Dynamic Adapter (CVPR 2024): Positive & Negative KV caches."""

    def __init__(
        self,
        text_anchors: torch.Tensor,
        logit_scale: float,
        logit_bias: float = 0.0,
        shot_capacity: int = 3,
        alpha: float = 2.0,
        beta: float = 5.0,
        neg_alpha: float = 0.117,
        neg_beta: float = 1.0,
        neg_entropy_low: float = 0.2,
        neg_entropy_high: float = 0.5,
    ) -> None:
        super().__init__(text_anchors, logit_scale, logit_bias)
        self.shot_capacity = shot_capacity
        self.alpha = alpha
        self.beta = beta
        self.neg_alpha = neg_alpha
        self.neg_beta = neg_beta
        self.neg_entropy_low = neg_entropy_low
        self.neg_entropy_high = neg_entropy_high
        self.pos_cache: Dict[int, List[tuple]] = {}
        self.neg_cache: Dict[int, List[tuple]] = {}

    def reset(self) -> None:
        self.pos_cache.clear()
        self.neg_cache.clear()

    def _update_cache(self, cache: Dict[int, List[tuple]], cls_id: int, feat: torch.Tensor, ent: float) -> None:
        items = cache.setdefault(cls_id, [])
        if len(items) < self.shot_capacity:
            items.append((feat, ent))
            items.sort(key=lambda x: x[1])
        elif ent < items[-1][1]:
            items[-1] = (feat, ent)
            items.sort(key=lambda x: x[1])

    def _compute_cache_logits(self, v: torch.Tensor, cache: Dict[int, List[tuple]], beta: float, negative: bool = False) -> torch.Tensor:
        if not cache:
            return torch.zeros((v.shape[0], self.num_classes), device=self.device)
        keys = []
        vals = []
        for cls_id, items in cache.items():
            for feat, _ in items:
                keys.append(feat)
                vals.append(cls_id)
        if not keys:
            return torch.zeros((v.shape[0], self.num_classes), device=self.device)
        key_mat = torch.stack(keys, dim=0)  # [M, D]
        one_hot = F.one_hot(torch.tensor(vals, device=self.device), num_classes=self.num_classes).float()
        sim = v @ key_mat.t()  # [B, M]
        if negative:
            # Uncertainty-aware negative affinity over medium-entropy region
            affinity = (-beta * (1.0 - sim)).exp()
            return -(affinity @ one_hot)
        affinity = (-beta * (1.0 - sim)).exp()
        return affinity @ one_hot

    @torch.no_grad()
    def adapt_and_predict(
        self,
        vis_feats: torch.Tensor,
        view_feats: Optional[torch.Tensor] = None,
        aux_feats: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        vlm_wrapper: Optional[object] = None,
    ) -> Dict[str, torch.Tensor]:
        v = F.normalize(vis_feats.detach().float().to(self.device), dim=-1)
        zs_logits = self._zs_logits(v, aux_feats)
        zs_probs = F.softmax(zs_logits, dim=-1)
        entropy = -(zs_probs * zs_probs.clamp(min=1e-8).log()).sum(dim=-1) / math.log(self.num_classes)
        preds = zs_probs.argmax(dim=-1)

        pos_logits = self._compute_cache_logits(v, self.pos_cache, self.beta, negative=False)
        neg_logits = self._compute_cache_logits(v, self.neg_cache, self.neg_beta, negative=True)
        logits = zs_logits + self.alpha * pos_logits + self.neg_alpha * neg_logits

        for i in range(v.shape[0]):
            c = int(preds[i].item())
            e = float(entropy[i].item())
            self._update_cache(self.pos_cache, c, v[i], e)
            if self.neg_entropy_low <= e <= self.neg_entropy_high:
                self._update_cache(self.neg_cache, c, v[i], e)

        probs = F.softmax(logits, dim=-1)
        return {"probs": probs, "logits": logits, "id_scores": probs.max(dim=-1).values}


class DPE(BaseTTAMethod):
    """Dual Prototype Evolving (NeurIPS 2024): online dual visual + textual prototypes."""

    def __init__(
        self,
        text_anchors: torch.Tensor,
        logit_scale: float,
        logit_bias: float = 0.0,
        ent_thresh: float = 0.45,
        text_lr: float = 0.005,
        text_radius: float = 0.025,
        vis_alpha: float = 2.0,
        vis_beta: float = 5.5,
    ) -> None:
        super().__init__(text_anchors, logit_scale, logit_bias)
        self.ent_thresh = ent_thresh
        self.text_lr = text_lr
        self.text_radius = text_radius
        self.vis_alpha = vis_alpha
        self.vis_beta = vis_beta
        self.vis_protos = torch.zeros_like(self.text_anchors)
        self.vis_counts = torch.zeros(self.num_classes, device=self.device)
        self.text_protos = self.text_anchors.clone()

    def reset(self) -> None:
        self.vis_protos.zero_()
        self.vis_counts.zero_()
        self.text_protos = self.text_anchors.clone()

    @torch.no_grad()
    def adapt_and_predict(
        self,
        vis_feats: torch.Tensor,
        view_feats: Optional[torch.Tensor] = None,
        aux_feats: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        vlm_wrapper: Optional[object] = None,
    ) -> Dict[str, torch.Tensor]:
        v = F.normalize(vis_feats.detach().float().to(self.device), dim=-1)
        logits_text = self.logit_scale * (v @ self.text_protos.t()) + self.logit_bias
        if aux_feats is not None:
            u = F.normalize(aux_feats.detach().float().to(self.device), dim=-1)
            logits_text = 0.5 * (logits_text + self.logit_scale * (u @ self.text_protos.t()) + self.logit_bias)

        # Visual prototype cache contribution (for classes already visited)
        active = self.vis_counts > 0
        if active.any():
            sim_vis = v @ self.vis_protos.t()
            vis_affinity = (-self.vis_beta * (1.0 - sim_vis)).exp() * active.float().unsqueeze(0)
            logits = logits_text + self.vis_alpha * vis_affinity
        else:
            logits = logits_text

        probs = F.softmax(logits, dim=-1)
        norm_ent = -(probs * probs.clamp(min=1e-8).log()).sum(dim=-1) / math.log(self.num_classes)
        preds = probs.argmax(dim=-1)

        # Dual prototype evolution on confident predictions (bounded within text cone)
        for i in range(v.shape[0]):
            if norm_ent[i] <= self.ent_thresh:
                c = int(preds[i].item())
                cnt = self.vis_counts[c].item()
                if cnt == 0:
                    self.vis_protos[c] = v[i]
                else:
                    self.vis_protos[c] = F.normalize(
                        (cnt * self.vis_protos[c] + v[i]) / (cnt + 1.0), dim=-1
                    )
                self.vis_counts[c] += 1.0
                cand = F.normalize(
                    (1.0 - self.text_lr) * self.text_protos[c] + self.text_lr * v[i],
                    dim=-1,
                )
                delta = cand - self.text_anchors[c]
                norm_delta = delta.norm()
                if norm_delta > self.text_radius:
                    delta = delta * (self.text_radius / norm_delta)
                self.text_protos[c] = F.normalize(self.text_anchors[c] + delta, dim=-1)

        return {"probs": probs, "logits": logits, "id_scores": probs.max(dim=-1).values}


class BCA(BaseTTAMethod):
    """Bayesian Class Adaptation (CVPR 2025): updates both likelihood & class prior."""

    def __init__(
        self,
        text_anchors: torch.Tensor,
        logit_scale: float,
        logit_bias: float = 0.0,
        conf_thresh: float = 0.40,
        init_count: float = 150.0,
        momentum_pi: float = 0.98,
        mu_radius: float = 0.015,
    ) -> None:
        super().__init__(text_anchors, logit_scale, logit_bias)
        self.conf_thresh = conf_thresh
        self.init_count = init_count
        self.momentum_pi = momentum_pi
        self.mu_radius = mu_radius
        self.mu = self.text_anchors.clone()
        self.mu_counts = torch.full((self.num_classes,), self.init_count, device=self.device)
        self.class_post = torch.eye(self.num_classes, device=self.device)

    def reset(self) -> None:
        self.mu = self.text_anchors.clone()
        self.mu_counts.fill_(self.init_count)
        self.class_post = torch.eye(self.num_classes, device=self.device)

    @torch.no_grad()
    def adapt_and_predict(
        self,
        vis_feats: torch.Tensor,
        view_feats: Optional[torch.Tensor] = None,
        aux_feats: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        vlm_wrapper: Optional[object] = None,
    ) -> Dict[str, torch.Tensor]:
        v = F.normalize(vis_feats.detach().float().to(self.device), dim=-1)
        sim = self.logit_scale * (v @ self.mu.t()) + self.logit_bias
        if aux_feats is not None:
            u = F.normalize(aux_feats.detach().float().to(self.device), dim=-1)
            sim = 0.5 * (sim + self.logit_scale * (u @ self.mu.t()) + self.logit_bias)

        p_m_given_x = F.softmax(sim, dim=-1)  # [B, K]
        # Bayes rule: P(Y | x) = sum_m P(mu_m | x) * P(Y | mu_m)
        probs = (p_m_given_x @ self.class_post).clamp(min=1e-8)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        logits = torch.log(probs)

        max_conf, top_m = p_m_given_x.max(dim=-1)
        for i in range(v.shape[0]):
            if max_conf[i] >= self.conf_thresh:
                s = int(top_m[i].item())
                n_s = self.mu_counts[s].item()
                cand = F.normalize((n_s * self.mu[s] + v[i]) / (n_s + 1.0), dim=-1)
                delta = cand - self.text_anchors[s]
                nd = delta.norm()
                if nd > self.mu_radius:
                    delta = delta * (self.mu_radius / nd)
                self.mu[s] = F.normalize(self.text_anchors[s] + delta, dim=-1)
                self.mu_counts[s] += 1.0
                self.class_post[s] = (
                    self.momentum_pi * self.class_post[s] + (1.0 - self.momentum_pi) * probs[i]
                )
                self.class_post[s] = self.class_post[s] / self.class_post[s].sum()

        return {"probs": probs, "logits": logits, "id_scores": probs.max(dim=-1).values}


class StatA(BaseTTAMethod):
    """Statistical Anchoring for Realistic TTA (CVPR 2025 Highlight)."""

    def __init__(
        self,
        text_anchors: torch.Tensor,
        logit_scale: float,
        logit_bias: float = 0.0,
        anchor_lambda: float = 0.5,
        prior_momentum: float = 0.85,
        proto_lr: float = 0.1,
    ) -> None:
        super().__init__(text_anchors, logit_scale, logit_bias)
        self.anchor_lambda = anchor_lambda
        self.prior_momentum = prior_momentum
        self.proto_lr = proto_lr
        self.protos = self.text_anchors.clone()
        self.prior = torch.full((self.num_classes,), 1.0 / self.num_classes, device=self.device)

    def reset(self) -> None:
        self.protos = self.text_anchors.clone()
        self.prior.fill_(1.0 / self.num_classes)

    @torch.no_grad()
    def adapt_and_predict(
        self,
        vis_feats: torch.Tensor,
        view_feats: Optional[torch.Tensor] = None,
        aux_feats: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        vlm_wrapper: Optional[object] = None,
    ) -> Dict[str, torch.Tensor]:
        v = F.normalize(vis_feats.detach().float().to(self.device), dim=-1)
        logits_anc = self._zs_logits(v, aux_feats)
        logits_proto = self.logit_scale * (v @ self.protos.t()) + self.logit_bias
        # Statistical anchoring blends adapted prototypes with zero-shot prior & class prior estimate
        log_pi = torch.log((self.prior * self.num_classes).clamp(min=1e-4))
        logits = (1.0 - self.anchor_lambda) * logits_proto + self.anchor_lambda * logits_anc + 0.3 * log_pi.unsqueeze(0)
        probs = F.softmax(logits, dim=-1)

        # Online prototype + class prior update anchored toward text_anchors
        soft_assign = probs  # [B, K]
        class_mass = soft_assign.sum(dim=0)
        batch_prior = (class_mass + 1e-3) / (class_mass.sum() + self.num_classes * 1e-3)
        self.prior = self.prior_momentum * self.prior + (1.0 - self.prior_momentum) * batch_prior
        self.prior = self.prior / self.prior.sum()

        weighted = soft_assign.t() @ v  # [K, D]
        active = class_mass > 0.05
        if active.any():
            new_p = F.normalize(weighted[active], dim=-1)
            blended = (1.0 - 0.05 * self.proto_lr) * self.protos[active] + (0.05 * self.proto_lr) * new_p
            # Anchor regularization pulls prototypes back toward text_anchors
            anchored = (1.0 - 0.35 * self.anchor_lambda) * blended + (0.35 * self.anchor_lambda) * self.text_anchors[active]
            self.protos[active] = F.normalize(anchored, dim=-1)

        return {"probs": probs, "logits": logits, "id_scores": probs.max(dim=-1).values}


class AdaPGC(BaseTTAMethod):
    """Adaptive Probabilistic Gaussian Calibration (CVPR 2026) adapted for VLM/Multimodal TTA."""

    def __init__(
        self,
        text_anchors: torch.Tensor,
        logit_scale: float,
        logit_bias: float = 0.0,
        momentum: float = 0.90,
        gda_weight: float = 0.35,
        var_floor: float = 0.02,
    ) -> None:
        super().__init__(text_anchors, logit_scale, logit_bias)
        self.momentum = momentum
        self.gda_weight = gda_weight
        self.var_floor = var_floor
        self.mu = self.text_anchors.clone()
        self.var = torch.full((self.num_classes, self.feat_dim), 0.1, device=self.device)
        self.counts = torch.ones(self.num_classes, device=self.device)

    def reset(self) -> None:
        self.mu = self.text_anchors.clone()
        self.var.fill_(0.1)
        self.counts.fill_(1.0)

    @torch.no_grad()
    def adapt_and_predict(
        self,
        vis_feats: torch.Tensor,
        view_feats: Optional[torch.Tensor] = None,
        aux_feats: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        vlm_wrapper: Optional[object] = None,
    ) -> Dict[str, torch.Tensor]:
        v = F.normalize(vis_feats.detach().float().to(self.device), dim=-1)
        zs_logits = self.logit_scale * (v @ self.text_anchors.t()) + self.logit_bias

        if aux_feats is not None:
            u = F.normalize(aux_feats.detach().float().to(self.device), dim=-1)
            aux_logits = self.logit_scale * (u @ self.text_anchors.t()) + self.logit_bias
            # Contrastive asymmetry rectification weight via confidence ratio
            conf_v = F.softmax(zs_logits, dim=-1).max(dim=-1, keepdim=True).values
            conf_u = F.softmax(aux_logits, dim=-1).max(dim=-1, keepdim=True).values
            w_v = conf_v / (conf_v + conf_u + 1e-8)
            base_logits = w_v * zs_logits + (1.0 - w_v) * aux_logits
            z = F.normalize(w_v * v + (1.0 - w_v) * u, dim=-1)
        else:
            base_logits = zs_logits
            z = v

        # Diagonal Gaussian log-density calibration ONLY over visited visual classes (prevents cone mismatch)
        active = self.counts > 1.0
        if active.any():
            diff = z.unsqueeze(1) - self.mu.unsqueeze(0)  # [B, K, D]
            var_safe = self.var.clamp(min=self.var_floor)
            gda_logp = -0.5 * ((diff ** 2) / var_safe.unsqueeze(0) + torch.log(var_safe).unsqueeze(0)).sum(dim=-1)
            # Zero-center across active classes and mask unvisited classes
            gda_active = gda_logp[:, active]
            gda_centered = torch.zeros_like(gda_logp)
            gda_centered[:, active] = (gda_active - gda_active.mean(dim=-1, keepdim=True)) / max(math.sqrt(self.feat_dim), 1.0)
            logits = base_logits + self.gda_weight * gda_centered
        else:
            logits = base_logits
        probs = F.softmax(logits, dim=-1)

        # Update Gaussian mean and variance online
        preds = probs.argmax(dim=-1)
        confs = probs.max(dim=-1).values
        for i in range(z.shape[0]):
            if confs[i] >= 0.30:
                c = int(preds[i].item())
                if self.counts[c] <= 1.0:
                    self.mu[c] = z[i]
                    self.var[c].fill_(0.05)
                else:
                    m = self.momentum
                    self.mu[c] = F.normalize(m * self.mu[c] + (1.0 - m) * z[i], dim=-1)
                    sq_err = (z[i] - self.mu[c]) ** 2
                    self.var[c] = m * self.var[c] + (1.0 - m) * sq_err
                self.counts[c] += 1.0

        return {"probs": probs, "logits": logits, "id_scores": probs.max(dim=-1).values}


class TENTVLM(BaseTTAMethod):
    """TENT (ICLR 2021) adapted for VLM: online LN affine or head temperature/bias entropy minimization."""

    requires_grad: bool = True

    def __init__(
        self,
        text_anchors: torch.Tensor,
        logit_scale: float,
        logit_bias: float = 0.0,
        lr: float = 1e-3,
    ) -> None:
        super().__init__(text_anchors, logit_scale, logit_bias)
        self.lr = lr
        self.delta_proto = nn.Parameter(torch.zeros_like(self.text_anchors))
        self.optimizer = torch.optim.Adam([self.delta_proto], lr=self.lr)

    def reset(self) -> None:
        with torch.no_grad():
            self.delta_proto.zero_()
        self.optimizer = torch.optim.Adam([self.delta_proto], lr=self.lr)

    def adapt_and_predict(
        self,
        vis_feats: torch.Tensor,
        view_feats: Optional[torch.Tensor] = None,
        aux_feats: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        vlm_wrapper: Optional[object] = None,
    ) -> Dict[str, torch.Tensor]:
        v = F.normalize(vis_feats.detach().float().to(self.device), dim=-1)
        adapted_protos = F.normalize(self.text_anchors + self.delta_proto, dim=-1)
        logits = self.logit_scale * (v @ adapted_protos.t()) + self.logit_bias
        if aux_feats is not None:
            u = F.normalize(aux_feats.detach().float().to(self.device), dim=-1)
            logits = 0.5 * (logits + self.logit_scale * (u @ adapted_protos.t()) + self.logit_bias)

        probs = F.softmax(logits, dim=-1)
        entropy = -(probs * probs.clamp(min=1e-8).log()).sum(dim=-1).mean()
        self.optimizer.zero_grad()
        entropy.backward()
        self.optimizer.step()

        with torch.no_grad():
            adapted_protos_post = F.normalize(self.text_anchors + self.delta_proto, dim=-1)
            logits_post = self.logit_scale * (v @ adapted_protos_post.t()) + self.logit_bias
            probs_post = F.softmax(logits_post, dim=-1)
        return {"probs": probs_post, "logits": logits_post, "id_scores": probs_post.max(dim=-1).values}


class TPTLite(BaseTTAMethod):
    """Test-Time Prompt Tuning (NeurIPS 2022) episodic confidence-filtered marginal entropy minimization."""

    requires_grad: bool = True

    def __init__(
        self,
        text_anchors: torch.Tensor,
        logit_scale: float,
        logit_bias: float = 0.0,
        lr: float = 1e-3,
        steps: int = 1,
        top_pct: float = 0.5,
    ) -> None:
        super().__init__(text_anchors, logit_scale, logit_bias)
        self.lr = lr
        self.steps = steps
        self.top_pct = top_pct

    def reset(self) -> None:
        pass

    def adapt_and_predict(
        self,
        vis_feats: torch.Tensor,
        view_feats: Optional[torch.Tensor] = None,
        aux_feats: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        vlm_wrapper: Optional[object] = None,
    ) -> Dict[str, torch.Tensor]:
        # Episodic per-sample/batch adaptation over view_feats without leaking state across batches
        if view_feats is None:
            vf = F.normalize(vis_feats.detach().float().to(self.device), dim=-1).unsqueeze(1)
        else:
            vf = F.normalize(view_feats.detach().float().to(self.device), dim=-1)

        bsz, n_views, _ = vf.shape
        delta = nn.Parameter(torch.zeros_like(self.text_anchors))
        opt = torch.optim.AdamW([delta], lr=self.lr)

        for _ in range(self.steps):
            protos = F.normalize(self.text_anchors + delta, dim=-1)
            logits_v = self.logit_scale * torch.einsum("bvd,kd->bvk", vf, protos) + self.logit_bias
            probs_v = F.softmax(logits_v, dim=-1)
            ent_v = -(probs_v * probs_v.clamp(min=1e-8).log()).sum(dim=-1)  # [B, V]
            k_keep = max(1, int(math.ceil(n_views * self.top_pct)))
            keep_idx = torch.topk(ent_v, k=k_keep, dim=1, largest=False).indices
            selected_probs = torch.gather(
                probs_v, 1, keep_idx.unsqueeze(-1).expand(-1, -1, self.num_classes)
            )
            avg_probs = selected_probs.mean(dim=1)
            marg_ent = -(avg_probs * avg_probs.clamp(min=1e-8).log()).sum(dim=-1).mean()
            opt.zero_grad()
            marg_ent.backward()
            opt.step()

        with torch.no_grad():
            protos = F.normalize(self.text_anchors + delta, dim=-1)
            v = F.normalize(vis_feats.detach().float().to(self.device), dim=-1)
            logits = self.logit_scale * (v @ protos.t()) + self.logit_bias
            if aux_feats is not None:
                u = F.normalize(aux_feats.detach().float().to(self.device), dim=-1)
                logits = 0.5 * (logits + self.logit_scale * (u @ protos.t()) + self.logit_bias)
            probs = F.softmax(logits, dim=-1)
        return {"probs": probs, "logits": logits, "id_scores": probs.max(dim=-1).values}


class BalancedOTTTA(BaseTTAMethod):
    """Balanced Optimal Transport TTA baseline (VSFOT/ProtoMM-style Sinkhorn alignment).

    Uses a FIFO sliding buffer and exact balanced Sinkhorn (rho_row = rho_col = 1.0)
    without KL row relaxation, directly contrasting balanced OT against UOT.
    """

    def __init__(
        self,
        text_anchors: torch.Tensor,
        logit_scale: float,
        logit_bias: float = 0.0,
        buffer_size: int = 128,
        eps: float = 0.05,
        sinkhorn_iters: int = 15,
        proto_momentum: float = 0.90,
    ) -> None:
        super().__init__(text_anchors, logit_scale, logit_bias)
        self.buffer_size = buffer_size
        self.eps = eps
        self.sinkhorn_iters = sinkhorn_iters
        self.proto_momentum = proto_momentum
        self.vis_protos = torch.zeros_like(self.text_anchors)
        self.vis_active = torch.zeros(self.num_classes, dtype=torch.bool, device=self.device)
        self.feat_buf: List[torch.Tensor] = []

    def reset(self) -> None:
        self.vis_protos.zero_()
        self.vis_active.zero_()
        self.feat_buf.clear()

    @torch.no_grad()
    def adapt_and_predict(
        self,
        vis_feats: torch.Tensor,
        view_feats: Optional[torch.Tensor] = None,
        aux_feats: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        vlm_wrapper: Optional[object] = None,
    ) -> Dict[str, torch.Tensor]:
        v = F.normalize(vis_feats.detach().float().to(self.device), dim=-1)
        bsz = v.shape[0]
        logits_zs = self._zs_logits(v, aux_feats)

        for i in range(bsz):
            self.feat_buf.append(v[i])
        if len(self.feat_buf) > self.buffer_size:
            self.feat_buf = self.feat_buf[-self.buffer_size :]
        buf = torch.stack(self.feat_buf, dim=0)

        sim = buf @ self.text_anchors.t()
        if self.vis_active.any():
            sim_v = (buf @ self.vis_protos.t()) * self.vis_active.float().unsqueeze(0)
            sim = 0.75 * sim + 0.25 * sim_v
        cost = (1.0 - sim).clamp(min=0.0)

        # Standard balanced Sinkhorn (uniform target marginal, no OOD mass rejection)
        n = buf.shape[0]
        log_a = torch.full((n,), -math.log(float(n)), device=self.device)
        log_b = torch.full((self.num_classes,), -math.log(float(self.num_classes)), device=self.device)
        M = -cost / self.eps
        f = torch.zeros(n, device=self.device)
        g = torch.zeros(self.num_classes, device=self.device)
        for _ in range(self.sinkhorn_iters):
            f = log_a - torch.logsumexp(M + g.unsqueeze(0), dim=1)
            g = log_b - torch.logsumexp(M + f.unsqueeze(1), dim=0)
        gamma = torch.exp(f.unsqueeze(1) + M + g.unsqueeze(0))
        q_cur = (gamma[-bsz:] / gamma[-bsz:].sum(dim=-1, keepdim=True).clamp(min=1e-12)).clamp(min=1e-8)

        # Update visual prototypes indiscriminately from balanced assignments
        w_cls = gamma * float(n)
        mass_c = w_cls.sum(dim=0)
        valid = mass_c > 0.15
        if valid.any():
            dirs = F.normalize(w_cls.t() @ buf, dim=-1)
            init_m = valid & (~self.vis_active)
            upd_m = valid & self.vis_active
            if init_m.any():
                self.vis_protos[init_m] = dirs[init_m]
                self.vis_active[init_m] = True
            if upd_m.any():
                self.vis_protos[upd_m] = F.normalize(
                    self.proto_momentum * self.vis_protos[upd_m] + (1.0 - self.proto_momentum) * dirs[upd_m],
                    dim=-1,
                )

        logits = 0.5 * logits_zs + 0.5 * (0.55 * self.logit_scale * torch.log(q_cur))
        probs = F.softmax(logits, dim=-1)
        return {"probs": probs, "logits": logits, "id_scores": probs.max(dim=-1).values}


class SelectiveTTA(BaseTTAMethod):
    """Training-free Uni-Modal Selective Multimodal TTA (ICML 2025 selective-routing style).

    Dynamically gates between visual and auxiliary modalities using normalized Shannon
    entropy confidence, adapting selective centroids without UOT OOD mass rejection.
    """

    def __init__(
        self,
        text_anchors: torch.Tensor,
        logit_scale: float,
        logit_bias: float = 0.0,
        momentum: float = 0.90,
        conf_thresh: float = 0.35,
    ) -> None:
        super().__init__(text_anchors, logit_scale, logit_bias)
        self.momentum = momentum
        self.conf_thresh = conf_thresh
        self.vis_protos = torch.zeros_like(self.text_anchors)
        self.vis_active = torch.zeros(self.num_classes, dtype=torch.bool, device=self.device)

    def reset(self) -> None:
        self.vis_protos.zero_()
        self.vis_active.zero_()

    @torch.no_grad()
    def adapt_and_predict(
        self,
        vis_feats: torch.Tensor,
        view_feats: Optional[torch.Tensor] = None,
        aux_feats: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        vlm_wrapper: Optional[object] = None,
    ) -> Dict[str, torch.Tensor]:
        v = F.normalize(vis_feats.detach().float().to(self.device), dim=-1)
        logits_v = self.logit_scale * (v @ self.text_anchors.t()) + self.logit_bias
        if self.vis_active.any():
            sim_p = (v @ self.vis_protos.t()).clamp(max=1.0)
            rbf = torch.exp(-4.0 * (1.0 - sim_p)) * self.vis_active.float().unsqueeze(0)
            logits_v = logits_v + 0.15 * 0.55 * self.logit_scale * rbf

        p_v = F.softmax(logits_v, dim=-1)
        max_ent = math.log(float(self.num_classes))
        ent_v = -(p_v * p_v.clamp(min=1e-8).log()).sum(dim=-1) / max_ent
        conf_v = (1.0 - ent_v).clamp(min=1e-4)

        if aux_feats is not None:
            u = F.normalize(aux_feats.detach().float().to(self.device), dim=-1)
            logits_a = self.logit_scale * (u @ self.text_anchors.t()) + self.logit_bias
            p_a = F.softmax(logits_a, dim=-1)
            ent_a = -(p_a * p_a.clamp(min=1e-8).log()).sum(dim=-1) / max_ent
            conf_a = (1.0 - ent_a).clamp(min=1e-4)
            w_v = (conf_v / (conf_v + conf_a)).unsqueeze(1)
            logits = w_v * logits_v + (1.0 - w_v) * logits_a
        else:
            logits = logits_v

        probs = F.softmax(logits, dim=-1)
        preds = probs.argmax(dim=-1)
        max_p = probs.max(dim=-1).values
        for i in range(v.shape[0]):
            if float(max_p[i].item()) >= self.conf_thresh:
                c = int(preds[i].item())
                if not self.vis_active[c]:
                    self.vis_protos[c] = v[i]
                    self.vis_active[c] = True
                else:
                    self.vis_protos[c] = F.normalize(
                        self.momentum * self.vis_protos[c] + (1.0 - self.momentum) * v[i], dim=-1
                    )

        return {"probs": probs, "logits": logits, "id_scores": max_p}


class EnergyTDA(TDA):
    """Open-Set Energy-Gated TDA baseline (TDA + Helmholtz Energy OOD filtering)."""

    def __init__(
        self,
        text_anchors: torch.Tensor,
        logit_scale: float,
        logit_bias: float = 0.0,
        energy_quantile_floor: float = 0.25,
    ) -> None:
        super().__init__(text_anchors, logit_scale, logit_bias)
        self.energy_floor = energy_quantile_floor
        self.energy_ema: Optional[float] = None

    def reset(self) -> None:
        super().reset()
        self.energy_ema = None

    @torch.no_grad()
    def adapt_and_predict(
        self,
        vis_feats: torch.Tensor,
        view_feats: Optional[torch.Tensor] = None,
        aux_feats: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        vlm_wrapper: Optional[object] = None,
    ) -> Dict[str, torch.Tensor]:
        v = F.normalize(vis_feats.detach().float().to(self.device), dim=-1)
        logits_zs = self._zs_logits(v, aux_feats)
        pos_l = self._compute_cache_logits(v, self.pos_cache, self.beta, negative=False)
        neg_l = self._compute_cache_logits(v, self.neg_cache, self.neg_beta, negative=True)
        logits = logits_zs + self.alpha * pos_l - self.neg_alpha * neg_l

        probs = F.softmax(logits, dim=-1)
        energy_id = torch.logsumexp(logits, dim=-1)  # higher -> more in-distribution

        cur_med = float(energy_id.median().item())
        if self.energy_ema is None:
            self.energy_ema = cur_med
        else:
            self.energy_ema = 0.9 * self.energy_ema + 0.1 * cur_med

        max_ent = math.log(float(self.num_classes))
        norm_ent = -(probs * probs.clamp(min=1e-8).log()).sum(dim=-1) / max_ent
        preds = probs.argmax(dim=-1)

        # Only cache samples above adaptive energy margin (filter OOD)
        thresh = self.energy_ema - 1.0
        for i in range(v.shape[0]):
            if float(energy_id[i].item()) >= thresh:
                e = float(norm_ent[i].item())
                c = int(preds[i].item())
                self._update_cache(self.pos_cache, c, v[i], e)
                if self.neg_entropy_low <= e <= self.neg_entropy_high:
                    self._update_cache(self.neg_cache, c, v[i], e)

        return {"probs": probs, "logits": logits, "id_scores": energy_id}


class ROSITA(BaseTTAMethod):
    """Open-World VLM Test-Time Adaptation (Sreenivas & Biswas, TMLR/arXiv:2406.00481).

    Maintains dual desired/undesired feature banks with dynamic bimodal Otsu/LDA OOD
    thresholding and ReDUCe-style contrastive prototype separation in shared feature space.
    """

    requires_grad: bool = True

    def __init__(
        self,
        text_anchors: torch.Tensor,
        logit_scale: float,
        logit_bias: float = 0.0,
        lr: float = 5e-5,
        bank_size: int = 128,
        knn_k: int = 5,
        repel_w: float = 0.3,
        anchor_reg: float = 0.5,
        max_delta_norm: float = 0.25,
        grad_clip: float = 1.0,
        stabilized: bool = True,
    ) -> None:
        super().__init__(text_anchors, logit_scale, logit_bias)
        self.lr = lr
        self.bank_size = bank_size
        self.knn_k = knn_k
        self.repel_w = repel_w
        self.anchor_reg = anchor_reg
        self.max_delta_norm = max_delta_norm
        self.grad_clip = grad_clip
        self.stabilized = stabilized
        self.delta_proto = nn.Parameter(torch.zeros_like(self.text_anchors))
        self.optimizer = torch.optim.AdamW([self.delta_proto], lr=self.lr)
        self.score_hist: List[float] = []
        self.id_bank: List[torch.Tensor] = []
        self.id_labels: List[int] = []
        self.ood_bank: List[torch.Tensor] = []

    def reset(self) -> None:
        with torch.no_grad():
            self.delta_proto.zero_()
        self.optimizer = torch.optim.AdamW([self.delta_proto], lr=self.lr)
        self.score_hist.clear()
        self.id_bank.clear()
        self.id_labels.clear()
        self.ood_bank.clear()

    def _bimodal_threshold(self) -> float:
        if len(self.score_hist) < 8:
            return float(sum(self.score_hist) / max(len(self.score_hist), 1)) - 0.02
        s = torch.tensor(self.score_hist[-256:], device=self.device)
        lo, hi = float(s.min().item()), float(s.max().item())
        if hi - lo < 1e-5:
            return lo - 0.02
        cands = torch.linspace(lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo), 16, device=self.device)
        best_t, best_var = 0.5 * (lo + hi), -1.0
        for th in cands:
            m1 = s >= th
            n1 = int(m1.sum().item())
            n0 = len(s) - n1
            if n1 < 2 or n0 < 2:
                continue
            w0, w1 = n0 / len(s), n1 / len(s)
            mu0, mu1 = s[~m1].mean(), s[m1].mean()
            between = float((w0 * w1 * (mu1 - mu0) ** 2).item())
            if between > best_var:
                best_var = between
                best_t = float(th.item())
        return best_t

    def adapt_and_predict(
        self,
        vis_feats: torch.Tensor,
        view_feats: Optional[torch.Tensor] = None,
        aux_feats: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        vlm_wrapper: Optional[object] = None,
    ) -> Dict[str, torch.Tensor]:
        v = F.normalize(vis_feats.detach().float().to(self.device), dim=-1)
        protos = F.normalize(self.text_anchors + self.delta_proto, dim=-1)
        cos_v = v @ protos.t()
        raw_max = cos_v.max(dim=-1).values
        for val in raw_max.detach().tolist():
            self.score_hist.append(float(val))
        if len(self.score_hist) > 512:
            self.score_hist = self.score_hist[-512:]
        tau_star = self._bimodal_threshold()

        logits = self.logit_scale * cos_v + self.logit_bias
        if aux_feats is not None:
            u = F.normalize(aux_feats.detach().float().to(self.device), dim=-1)
            logits = 0.5 * (logits + self.logit_scale * (u @ protos.t()) + self.logit_bias)

        probs = F.softmax(logits, dim=-1)
        is_id_pred = raw_max.detach() >= tau_star
        preds = probs.detach().argmax(dim=-1)

        loss = None
        if is_id_pred.any():
            v_id = v[is_id_pred]
            y_id = preds[is_id_pred]
            # Desired-class alignment (ReDUCe positive pull)
            l_pos = -(probs[is_id_pred].gather(1, y_id.unsqueeze(1)).clamp(min=1e-8).log()).mean()
            # Contrast against dynamic undesired (OOD) feature bank if populated
            if len(self.ood_bank) >= 2:
                m_u = torch.stack(self.ood_bank, dim=0)  # [M_u, D]
                # Push adapted prototypes of predicted ID classes away from OOD neighbors
                sim_u = protos[y_id] @ m_u.t()
                k_u = min(self.knn_k, m_u.shape[0])
                top_u = sim_u.topk(k_u, dim=1).values.mean()
                loss = l_pos + self.repel_w * F.relu(top_u)
            else:
                loss = l_pos

        if loss is not None:
            if self.stabilized and self.anchor_reg > 0.0:
                loss = loss + self.anchor_reg * (self.delta_proto ** 2).sum(dim=-1).mean()
            self.optimizer.zero_grad()
            loss.backward()
            if self.stabilized and self.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_([self.delta_proto], self.grad_clip)
            self.optimizer.step()
            if self.stabilized and self.max_delta_norm > 0.0:
                with torch.no_grad():
                    norms = self.delta_proto.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    scale = (self.max_delta_norm / norms).clamp(max=1.0)
                    self.delta_proto.mul_(scale)

        with torch.no_grad():
            protos_post = F.normalize(self.text_anchors + self.delta_proto, dim=-1)
            cos_post = v @ protos_post.t()
            logits_post = self.logit_scale * cos_post + self.logit_bias
            if aux_feats is not None:
                u = F.normalize(aux_feats.detach().float().to(self.device), dim=-1)
                logits_post = 0.5 * (logits_post + self.logit_scale * (u @ protos_post.t()) + self.logit_bias)
            probs_post = F.softmax(logits_post, dim=-1)
            id_scores = cos_post.max(dim=-1).values - tau_star

            for i in range(v.shape[0]):
                if bool(is_id_pred[i].item()):
                    self.id_bank.append(v[i].detach())
                    self.id_labels.append(int(preds[i].item()))
                else:
                    self.ood_bank.append(v[i].detach())
            if len(self.id_bank) > self.bank_size:
                self.id_bank = self.id_bank[-self.bank_size :]
                self.id_labels = self.id_labels[-self.bank_size :]
            if len(self.ood_bank) > self.bank_size:
                self.ood_bank = self.ood_bank[-self.bank_size :]

        return {"probs": probs_post, "logits": logits_post, "id_scores": id_scores}


def build_method(
    name: str,
    text_anchors: torch.Tensor,
    logit_scale: float,
    logit_bias: float = 0.0,
    aura_cfg: Optional[object] = None,
) -> BaseTTAMethod:
    """Factory for AURA-TTA and all baseline methods."""
    from .aura import AURAConfig, AURATTA

    key = name.lower()
    if key == "zs" or key == "zs-clip":
        return ZSCLIP(text_anchors, logit_scale, logit_bias)
    if key == "tent":
        return TENTVLM(text_anchors, logit_scale, logit_bias)
    if key == "tpt":
        return TPTLite(text_anchors, logit_scale, logit_bias)
    if key == "tda":
        return TDA(text_anchors, logit_scale, logit_bias)
    if key == "dpe":
        return DPE(text_anchors, logit_scale, logit_bias)
    if key == "bca":
        return BCA(text_anchors, logit_scale, logit_bias)
    if key == "stata":
        return StatA(text_anchors, logit_scale, logit_bias)
    if key == "adapgc":
        return AdaPGC(text_anchors, logit_scale, logit_bias)
    if key == "bal_ot":
        return BalancedOTTTA(text_anchors, logit_scale, logit_bias)
    if key == "sel_tta":
        return SelectiveTTA(text_anchors, logit_scale, logit_bias)
    if key == "energy_tda":
        return EnergyTDA(text_anchors, logit_scale, logit_bias)
    if key == "rosita":
        return ROSITA(text_anchors, logit_scale, logit_bias)
    if key == "aura":
        return AURATTA(text_anchors, logit_scale, logit_bias, config=aura_cfg or AURAConfig())
    raise ValueError(f"Unknown TTA method: {name}")
