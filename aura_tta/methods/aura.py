"""AURA-TTA: Asymmetric Uncertainty-Routed Anchoring & Unbalanced Optimal Transport."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple, Union

import torch
import torch.nn.functional as F


@dataclass
class AURAConfig:
    """Configuration for AURA-TTA."""

    n_views: int = 2
    buffer_size: int = 128
    # Evidential reliability parameters
    kappa_evid: float = 12.0
    lambda_u: float = 1.5
    lambda_d: float = 2.0
    lambda_view: float = 3.0
    # Unbalanced Optimal Transport (Sinkhorn-UOT) parameters
    uot_eps: float = 0.04
    tau_ood: float = 0.14
    tau_prior: float = 0.80
    sinkhorn_iters: int = 10
    # Prototype & prior momentum updates
    proto_momentum: float = 0.92
    prior_momentum: float = 0.90
    vis_scale_ratio: float = 0.55
    # Calibrated fusion & shrinkage
    gamma_max: float = 0.55
    lambda_pi: float = 0.25
    beta_temp: float = 0.0
    # Open-set scoring
    ood_mass_weight: float = 0.45
    # Reliability-Coupled Sample-Adaptive UOT (RC-UOT): single-parameter default (eta_a=0.30, omega_min=1.0)
    rc_eta_a: float = 0.30
    rc_omega_min: float = 1.00
    # Internal smooth conflict gate (for regime-adaptive deactivation on clean streams)
    enable_soft_gate: bool = False
    soft_djs_low: float = 0.25
    soft_djs_span: float = 0.12
    soft_ent_low: float = 0.48
    soft_ent_span: float = 0.12
    soft_ema_mom: float = 0.85
    clean_vis_floor: float = 0.0
    # Use temperature-scaled cross-modal JS divergence in rel_aux (prevents high-confidence wrong captions bypassing routing)
    use_calibrated_aux_js: bool = True
    aux_js_scale: float = 0.75
    # Ablation flags (all enabled by default)
    use_adaptive_tau_cap: bool = True
    enable_rc_uot: bool = True
    enable_evid: bool = True
    enable_uot: bool = True
    enable_prior: bool = False
    enable_shrink: bool = True
    debug_prop4: bool = False


def _dirichlet_uncertainty(logits: torch.Tensor, kappa: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute Dirichlet evidence-based epistemic uncertainty u in (0, 1] and probs."""
    centered = logits - logits.median(dim=-1, keepdim=True).values
    evidence = F.softplus(kappa * centered)
    alpha = evidence + 1.0
    strength = alpha.sum(dim=-1)
    num_classes = logits.shape[-1]
    epistemic_u = float(num_classes) / strength.clamp(min=float(num_classes))
    probs = F.softmax(logits, dim=-1)
    return epistemic_u, probs


def _js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Jensen-Shannon divergence bounded in [0, ln 2]."""
    p_c = p.clamp(min=eps)
    q_c = q.clamp(min=eps)
    m = 0.5 * (p_c + q_c)
    kl_pm = (p_c * (p_c.log() - m.log())).sum(dim=-1)
    kl_qm = (q_c * (q_c.log() - m.log())).sum(dim=-1)
    return 0.5 * (kl_pm + kl_qm)


def _log_sinkhorn_uot(
    cost: torch.Tensor,
    pi: torch.Tensor,
    eps: float,
    tau_ood: Union[float, torch.Tensor],
    tau_prior: float,
    n_iters: int,
    a_weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stabilized log-domain Reliability-Coupled Unbalanced Sinkhorn algorithm (RC-UOT).

    Args:
        cost: [N, K] transport cost matrix.
        pi: [K] target class prior summing to 1.
        tau_ood: scalar or [N] sample-wise reliability-coupled row KL relaxation.
        a_weights: optional [N] reliability-coupled row reference measure summing to 1.
    Returns:
        gamma: [N, K] transport plan.
        mass: [N] normalized per-sample transported mass.
    """
    n_samples, _ = cost.shape
    device = cost.device

    if isinstance(tau_ood, torch.Tensor):
        rho_row = tau_ood / (tau_ood + eps)
    else:
        rho_row = tau_ood / (tau_ood + eps)
    rho_col = tau_prior / (tau_prior + eps)

    if a_weights is not None:
        log_a = torch.log(a_weights.clamp(min=1e-12))
    else:
        log_a = torch.full((n_samples,), -torch.log(torch.tensor(float(n_samples), device=device)), device=device)
    log_pi = torch.log(pi.clamp(min=1e-12))
    M = -cost / eps

    f = torch.zeros(n_samples, device=device)
    g = torch.zeros(cost.shape[1], device=device)

    for _ in range(n_iters):
        f = rho_row * (log_a - torch.logsumexp(M + g.unsqueeze(0), dim=1))
        g = rho_col * (log_pi - torch.logsumexp(M + f.unsqueeze(1), dim=0))

    log_gamma = f.unsqueeze(1) + M + g.unsqueeze(0)
    gamma = torch.exp(log_gamma)
    mass = float(n_samples) * gamma.sum(dim=1)
    return gamma, mass


class AURATTA:
    """AURA-TTA: Asymmetric Uncertainty-Routed Anchoring & UOT for Multimodal TTA."""

    def __init__(
        self,
        text_anchors: torch.Tensor,
        logit_scale: float,
        logit_bias: float = 0.0,
        config: Optional[AURAConfig] = None,
    ) -> None:
        self.cfg = config or AURAConfig()
        self.device = text_anchors.device
        self.text_anchors = F.normalize(text_anchors.detach().float(), dim=-1)  # [K, D]
        self.num_classes, self.feat_dim = self.text_anchors.shape
        self.logit_scale = float(logit_scale)
        self.logit_bias = float(logit_bias)

        # Adaptive state: visual prototypes (separate cone) & non-stationary class prior
        self.vis_protos = torch.zeros_like(self.text_anchors)
        self.vis_active = torch.zeros(self.num_classes, dtype=torch.bool, device=self.device)
        self.class_prior = torch.full(
            (self.num_classes,), 1.0 / self.num_classes, device=self.device
        )

        # Sliding memory buffer so batch_size=1 streaming behaves smoothly
        self.feat_buffer: Deque[torch.Tensor] = deque(maxlen=self.cfg.buffer_size)
        self.rel_buffer: Deque[torch.Tensor] = deque(maxlen=self.cfg.buffer_size)
        self._log_k = float(torch.tensor(float(max(self.num_classes, 2))).log().item())
        self.djs_ema: Optional[float] = None
        self.ent_ema: Optional[float] = None

    def reset(self) -> None:
        self.vis_protos.zero_()
        self.vis_active.zero_()
        self.class_prior.fill_(1.0 / self.num_classes)
        self.feat_buffer.clear()
        self.rel_buffer.clear()
        self.djs_ema = None
        self.ent_ema = None

    def _visual_rbf_affinity(self, feats: torch.Tensor, beta: float = 4.5) -> torch.Tensor:
        """Compute RBF visual affinity only for visited classes (zero cone mismatch)."""
        if not self.vis_active.any():
            return torch.zeros((feats.shape[0], self.num_classes), device=self.device)
        sim_v = (feats @ self.vis_protos.t()).clamp(max=1.0)
        rbf = torch.exp(-beta * (1.0 - sim_v)) * self.vis_active.float().unsqueeze(0)
        return rbf

    @torch.no_grad()
    def adapt_and_predict(
        self,
        vis_feats: torch.Tensor,
        view_feats: Optional[torch.Tensor] = None,
        aux_feats: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run one online adaptation + calibrated prediction step on a batch [B, D]."""
        v = F.normalize(vis_feats.detach().float().to(self.device), dim=-1)
        bsz = v.shape[0]

        # 1. Anchor & visual-kernel logits (cone-consistent & temperature-matched)
        vis_scale = self.cfg.vis_scale_ratio * self.logit_scale
        cos_anc = v @ self.text_anchors.t()
        logits_anc = self.logit_scale * cos_anc + self.logit_bias
        rbf_vis = self._visual_rbf_affinity(v)
        logits_vis = logits_anc + 0.15 * vis_scale * rbf_vis

        # Optional secondary modality (paired image-text / multimodal setting)
        if aux_feats is not None:
            u = F.normalize(aux_feats.detach().float().to(self.device), dim=-1)
            logits_aux = self.logit_scale * (u @ self.text_anchors.t()) + self.logit_bias
            u_aux, p_aux = _dirichlet_uncertainty((u @ self.text_anchors.t()) * self.cfg.kappa_evid, kappa=1.0)
        else:
            logits_aux = None
            u_aux = None
            p_aux = None

        # Track calibrated cross-modal disagreement and anchor entropy for internal conflict gating
        p_cal_anc = F.softmax(logits_anc, dim=-1)
        batch_ent = float(
            (-(p_cal_anc * p_cal_anc.clamp(min=1e-12).log()).sum(dim=-1) / self._log_k).mean().item()
        )
        self.ent_ema = (
            batch_ent
            if self.ent_ema is None
            else self.cfg.soft_ema_mom * self.ent_ema + (1.0 - self.cfg.soft_ema_mom) * batch_ent
        )
        if logits_aux is not None:
            batch_djs = float(_js_divergence(p_cal_anc, F.softmax(logits_aux, dim=-1)).mean().item())
            self.djs_ema = (
                batch_djs
                if self.djs_ema is None
                else self.cfg.soft_ema_mom * self.djs_ema + (1.0 - self.cfg.soft_ema_mom) * batch_djs
            )
        else:
            self.djs_ema = 0.0
        if self.cfg.enable_soft_gate:
            g_modal = max(0.0, min(1.0, (self.djs_ema - self.cfg.soft_djs_low) / self.cfg.soft_djs_span))
            g_vis = max(0.0, min(1.0, (self.ent_ema - self.cfg.soft_ent_low) / self.cfg.soft_ent_span))
            g_reg = max(g_modal, g_vis, self.cfg.clean_vis_floor)
        else:
            g_reg = 1.0

        # 2. Evidential uncertainty & cross-branch/view reliability routing
        u_anc, p_anc = _dirichlet_uncertainty(cos_anc * self.cfg.kappa_evid, kappa=1.0)
        u_vis, p_vis = _dirichlet_uncertainty((cos_anc + 0.25 * rbf_vis) * self.cfg.kappa_evid, kappa=1.0)

        js_branch = _js_divergence(p_anc, p_vis)
        if p_aux is not None:
            if self.cfg.use_calibrated_aux_js and logits_aux is not None:
                js_modal_vis = _js_divergence(F.softmax(logits_vis, dim=-1), F.softmax(logits_aux, dim=-1))
            else:
                js_modal_vis = _js_divergence(p_vis, p_aux)
        else:
            js_modal_vis = None

        if view_feats is not None and view_feats.shape[1] > 1:
            vf = F.normalize(view_feats.detach().float().to(self.device), dim=-1)
            mean_sim = torch.einsum("bvd,bd->bv", vf, v).mean(dim=-1)
            view_disagree = (1.0 - mean_sim).clamp(min=0.0)
        else:
            view_disagree = torch.zeros(bsz, device=self.device)

        # Visual reliability relies on visual self-consistency & branch consensus (immune to aux text noise)
        if self.cfg.enable_evid:
            rel_v = torch.exp(
                -self.cfg.lambda_u * u_vis
                - self.cfg.lambda_d * js_branch
                - self.cfg.lambda_view * view_disagree
            ).clamp(min=0.05, max=1.0)
        else:
            rel_v = torch.ones(bsz, device=self.device)

        # Update sliding buffer for stable transport even at batch_size=1
        for i in range(bsz):
            self.feat_buffer.append(v[i])
            self.rel_buffer.append(rel_v[i])

        buf_feats = torch.stack(list(self.feat_buffer), dim=0)  # [W, D]
        buf_rel = torch.stack(list(self.rel_buffer), dim=0)    # [W]

        # 3. Sinkhorn Unbalanced Optimal Transport on buffer
        sim_anc_buf = buf_feats @ self.text_anchors.t()  # [W, K]
        rbf_vis_buf = self._visual_rbf_affinity(buf_feats)  # [W, K]
        blended_sim = sim_anc_buf + buf_rel.unsqueeze(1) * 0.25 * rbf_vis_buf
        max_s = sim_anc_buf.max(dim=-1).values
        if len(max_s) >= 8:
            top_ref = torch.quantile(max_s, 0.90).detach()
            bot_ref = torch.quantile(max_s, 0.10).detach()
            spread = float((top_ref - bot_ref).clamp(min=0.02).item())
        else:
            top_ref = max_s.max().detach()
            spread = 0.05
        cost_buf = (top_ref - blended_sim).clamp(min=0.0)
        # Scale UOT row penalty relative to buffer spread when enabled (< 10.0) while keeping uot_eps sharp
        if self.cfg.use_adaptive_tau_cap and self.cfg.tau_ood < 10.0:
            tau_ood_eff = min(self.cfg.tau_ood, 0.35 * spread)
        else:
            tau_ood_eff = self.cfg.tau_ood

        if self.cfg.enable_uot:
            if self.cfg.enable_rc_uot and len(buf_rel) > 1:
                rel_std = (buf_rel - buf_rel.mean()) / buf_rel.std().clamp(min=1e-4)
                a_weights = F.softmax(self.cfg.rc_eta_a * rel_std.clamp(-2.5, 2.5), dim=0)
                tau_row = tau_ood_eff * (
                    self.cfg.rc_omega_min + (1.0 - self.cfg.rc_omega_min) * torch.sigmoid(2.0 * rel_std)
                )
            else:
                a_weights = None
                tau_row = tau_ood_eff
            gamma_buf, mass_buf = _log_sinkhorn_uot(
                cost=cost_buf,
                pi=self.class_prior,
                eps=self.cfg.uot_eps,
                tau_ood=tau_row,
                tau_prior=self.cfg.tau_prior,
                n_iters=self.cfg.sinkhorn_iters,
                a_weights=a_weights,
            )
            gamma_cur = gamma_buf[-bsz:]
            mass_cur = mass_buf[-bsz:]
            q_uot = (gamma_cur / gamma_cur.sum(dim=-1, keepdim=True).clamp(min=1e-12)).clamp(min=1e-8)
        else:
            # Uniform/balanced fallback without UOT mass rejection
            q_buf = F.softmax(-cost_buf / max(self.cfg.uot_eps, 1e-4), dim=-1)
            gamma_buf = q_buf / float(len(buf_feats))
            mass_buf = torch.ones(len(buf_feats), device=self.device)
            gamma_cur = gamma_buf[-bsz:]
            mass_cur = mass_buf[-bsz:]
            q_uot = q_buf[-bsz:].clamp(min=1e-8)

        # 4. Update adaptive visual prototypes & non-stationary prior using reliable ID mass
        update_weights = (buf_rel * mass_buf.clamp(max=2.0)).unsqueeze(1) * (gamma_buf * len(buf_feats))
        class_mass = update_weights.sum(dim=0)  # [K]
        weighted_feats = update_weights.t() @ buf_feats  # [K, D]

        valid_mask = class_mass > 0.15
        if valid_mask.any():
            m_proto = self.cfg.proto_momentum
            init_mask = valid_mask & (~self.vis_active)
            upd_mask = valid_mask & self.vis_active
            if init_mask.any():
                self.vis_protos[init_mask] = F.normalize(weighted_feats[init_mask], dim=-1)
                self.vis_active[init_mask] = True
            if upd_mask.any():
                upd_dirs = F.normalize(weighted_feats[upd_mask], dim=-1)
                self.vis_protos[upd_mask] = F.normalize(
                    m_proto * self.vis_protos[upd_mask] + (1.0 - m_proto) * upd_dirs, dim=-1
                )

        # Update non-stationary prior with transported column marginals
        if self.cfg.enable_prior:
            col_marginal = gamma_buf.sum(dim=0)
            total_mass = col_marginal.sum()
            if total_mass > 1e-6:
                batch_prior = col_marginal / total_mass
                # Smooth Dirichlet-Laplace floor prevents zero prior lock-out
                batch_prior = 0.98 * batch_prior + 0.02 / self.num_classes
                m_pi = self.cfg.prior_momentum
                self.class_prior = m_pi * self.class_prior + (1.0 - m_pi) * batch_prior
                self.class_prior = self.class_prior / self.class_prior.sum()

        # 5. Anchor-Shrunk Calibrated Posterior Fusion
        norm_mass = (mass_cur / (mass_cur + 1.0)).clamp(0.0, 1.0)
        if self.cfg.enable_shrink:
            shrink_gamma = (self.cfg.gamma_max * g_reg * rel_v * norm_mass).unsqueeze(1)
        else:
            shrink_gamma = torch.full((bsz, 1), self.cfg.gamma_max * g_reg, device=self.device)

        # Combine anchor logits with adapted visual/OT logits and non-stationary prior correction
        log_prior_adj = (self.cfg.lambda_pi * g_reg) * torch.log(
            (self.class_prior * self.num_classes).clamp(min=1e-4)
        )
        logits_adapt = 0.5 * logits_vis + 0.5 * (vis_scale * torch.log(q_uot))

        if logits_aux is not None and u_aux is not None:
            if self.cfg.enable_evid:
                js_m = js_modal_vis if js_modal_vis is not None else torch.zeros_like(u_aux)
                rel_aux = torch.exp(-self.cfg.lambda_u * u_aux - self.cfg.aux_js_scale * self.cfg.lambda_d * js_m).clamp(min=0.01, max=1.0)
                w_v = (rel_v ** 2) / ((rel_v ** 2) + (rel_aux ** 2) + 1e-8)
                w_a = 1.0 - w_v
                base_logits = w_v.unsqueeze(1) * logits_anc + w_a.unsqueeze(1) * logits_aux
            else:
                base_logits = 0.5 * logits_anc + 0.5 * logits_aux
        else:
            base_logits = logits_anc

        fused_logits = (
            (1.0 - shrink_gamma) * base_logits
            + shrink_gamma * (logits_adapt + log_prior_adj.unsqueeze(0))
        )
        if self.cfg.beta_temp > 0.0:
            fused_logits = fused_logits / (1.0 + self.cfg.beta_temp * u_vis).unsqueeze(1)
        probs = F.softmax(fused_logits, dim=-1)

        # 6. Open-Set ID score combining UOT mass, anchor MSP, and calibrated adapted MSP
        p_base_max = F.softmax(base_logits, dim=-1).max(dim=-1).values
        max_prob = probs.max(dim=-1).values
        id_scores = (
            self.cfg.ood_mass_weight * torch.log(mass_cur.clamp(min=1e-6))
            + 0.5 * torch.log(p_base_max.clamp(min=1e-6))
            + 0.5 * torch.log(max_prob.clamp(min=1e-6))
        )

        out_dict: Dict[str, torch.Tensor] = {
            "probs": probs,
            "logits": fused_logits,
            "id_scores": id_scores,
            "reliability_v": rel_v,
            "mass": mass_cur,
            "soft_gate": torch.tensor(g_reg, device=self.device),
        }
        if self.cfg.debug_prop4:
            p_base = F.softmax(base_logits, dim=-1)
            delta_vec = (logits_adapt + log_prior_adj.unsqueeze(0)) - base_logits
            # Shift-invariant exact convex upper bound: KL(p_fused || p_base) <= gamma * (max_c delta_c - E_{p_base}[delta])
            delta_plus = (delta_vec.max(dim=-1).values - (p_base * delta_vec).sum(dim=-1)).clamp(min=0.0)
            gamma_1d = shrink_gamma.squeeze(1)
            kl_emp = (probs * (probs.clamp(min=1e-12).log() - p_base.clamp(min=1e-12).log())).sum(dim=-1).clamp(min=0.0)
            kl_bnd = gamma_1d * delta_plus
            pdiff_emp = (probs.max(dim=-1).values - p_base.max(dim=-1).values).abs()
            # TV-Pinsker inequality: |max p - max q| <= 0.5 * ||p - q||_1 <= sqrt(0.5 * KL)
            pdiff_bnd = torch.sqrt((0.5 * kl_bnd).clamp(min=0.0))
            # 2nd-order local oscillation bound: KL <= 0.125 * (gamma * (max(delta) - min(delta)))^2
            osc_span = (delta_vec.max(dim=-1).values - delta_vec.min(dim=-1).values).clamp(min=0.0)
            kl_osc_bnd = 0.125 * ((gamma_1d * osc_span) ** 2)
            out_dict["prop4_kl"] = kl_emp
            out_dict["prop4_kl_bnd"] = kl_bnd
            out_dict["prop4_kl_osc_bnd"] = kl_osc_bnd
            out_dict["prop4_pdiff"] = pdiff_emp
            out_dict["prop4_pdiff_bnd"] = pdiff_bnd
        return out_dict
