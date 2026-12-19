"""Route 3: Absorbing Markov Chain Decoder (AMC-Decoder).

Models the 6 decoder refinement layers of LLMDet-Tiny / MM-Grounding-DINO as a discrete
absorbing Markov chain per object query:
    z_i^(l) in {Transient (T), Absorbed (A)},  l = 1..6

Provides:
1. Per-layer dynamics extraction (Delta-GIoU, semantic KL shift, entropy, log-area).
2. Lightweight MarkovAbsorptionGate computing step absorption probabilities a_i^(l).
3. Principled Markov Convergence Observability V_i = 1 - prod_l (1 - a_i^(l)).
4. Zero-initialized TransientQueryRefiner for hard (small / occluded) unabsorbed queries.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from src.backbone.llmdet_extractor import DecoderTrajectory
from src.utils.geometry import binary_entropy, binary_kl_divergence, paired_giou_cxcywh


@dataclass
class AMCDecoderOutput:
    """Outputs from the Absorbing Markov Chain Decoder."""

    final_boxes: torch.Tensor              # (B, Q, 4) normalized (cx, cy, w, h)
    final_logits: torch.Tensor             # (B, Q, T) refined token logits
    observability: torch.Tensor            # (B, Q) V_i in (0, 1)
    absorption_probs: torch.Tensor         # (B, L, Q) per-layer a_i^(l) in (0, 1)
    halting_dist: torch.Tensor             # (B, L, Q) PonderNet halting distribution h_i^(l), sums to 1 over L
    expected_exit_layer: torch.Tensor      # (B, Q) expected absorption layer in [1, L]
    early_exit_layer: torch.Tensor         # (B, Q) discrete first layer where cumulative absorption >= tau
    dynamics_features: torch.Tensor        # (B, L, Q, 6) raw Markov dynamics per layer


def compute_layer_dynamics(
    trajectory: DecoderTrajectory,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute per-layer Markov transition dynamics features for every query.

    Returns tensor of shape (B, L, Q, 6) containing:
        [0] delta_box:   1 - GIoU(b^(l), b^(l-1)) in [0, 2]
        [1] kl_shift:    Bernoulli D_KL(p^(l) || p^(l-1)) >= 0
        [2] cls_entropy: peak-token binary entropy H(max_t p^(l)) in [0, ln 2]
        [3] log_area:    log(w * h + eps) normalized to roughly [-1, 0] via / 10
        [4] max_prob:    max_t sigmoid(logits^(l)) in [0, 1]
        [5] depth_norm:  (l + 1) / L in (0, 1]
    """
    layer_boxes = trajectory.layer_boxes      # (B, L, Q, 4)
    layer_logits = trajectory.layer_logits    # (B, L, Q, T)
    init_boxes = trajectory.init_reference_points  # (B, Q, 4)
    token_mask = trajectory.text_token_mask   # (B, T)

    bsz, num_layers, num_queries, _ = layer_boxes.shape
    device = layer_boxes.device
    dtype = layer_boxes.dtype

    # Shift boxes so prev_boxes[:, 0] = init_reference_points, prev_boxes[:, l] = layer_boxes[:, l-1]
    prev_boxes = torch.cat([init_boxes.unsqueeze(1), layer_boxes[:, :-1]], dim=1)
    giou = paired_giou_cxcywh(layer_boxes, prev_boxes, eps=eps)
    delta_box = (1.0 - giou).clamp(min=0.0, max=2.0)  # (B, L, Q)

    # Mask padded text tokens before probability/KL computation
    probs = layer_logits.sigmoid()  # (B, L, Q, T)
    if token_mask is not None:
        mask_4d = token_mask[:, None, None, :].to(dtype=dtype)
        masked_probs = probs * mask_4d
    else:
        masked_probs = probs

    # Previous layer probabilities; for layer 0 compare against itself (kl = 0)
    prev_probs = torch.cat([masked_probs[:, :1], masked_probs[:, :-1]], dim=1)
    kl_shift = binary_kl_divergence(masked_probs, prev_probs, eps=eps)  # (B, L, Q)
    kl_shift = kl_shift.clamp(min=0.0, max=5.0)

    # Peak confidence and its binary entropy
    max_prob = masked_probs.max(dim=-1).values.clamp(eps, 1.0 - eps)  # (B, L, Q)
    cls_entropy = binary_entropy(max_prob, eps=eps)  # (B, L, Q)

    # Normalized log box area
    area = (layer_boxes[..., 2].clamp(min=0.0) * layer_boxes[..., 3].clamp(min=0.0)).clamp(min=eps)
    log_area = torch.log(area) / 10.0  # scaled roughly to [-1.4, 0]

    # Normalized layer depth
    depth_idx = torch.arange(1, num_layers + 1, device=device, dtype=dtype) / float(num_layers)
    depth_norm = depth_idx[None, :, None].expand(bsz, num_layers, num_queries)

    return torch.stack([delta_box, kl_shift, cls_entropy, log_area, max_prob, depth_norm], dim=-1)


class MarkovAbsorptionGate(nn.Module):
    """Lightweight MLP computing step absorption probability a_i^(l) in (0, 1).

    Takes the 6-D Markov dynamics vector plus an optional compact projection of the
    query hidden state so the gate can also perceive visual appearance ambiguity.
    """

    def __init__(
        self,
        dynamics_dim: int = 6,
        d_model: int = 256,
        hidden_dim: int = 64,
        use_query_context: bool = True,
    ) -> None:
        super().__init__()
        self.use_query_context = use_query_context
        context_dim = 16 if use_query_context else 0

        if use_query_context:
            self.query_proj = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, context_dim),
                nn.GELU(),
            )
        else:
            self.query_proj = None

        self.dynamics_norm = nn.LayerNorm(dynamics_dim)
        self.gate_mlp = nn.Sequential(
            nn.Linear(dynamics_dim + context_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        # Initialize final bias slightly negative so initial absorption starts around ~0.35 per layer
        nn.init.constant_(self.gate_mlp[-1].bias, -0.6)

    def forward(
        self,
        dynamics: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute absorption probabilities a_i^(l) of shape (B, L, Q)."""
        x = self.dynamics_norm(dynamics)
        if self.use_query_context and self.query_proj is not None and hidden_states is not None:
            ctx = self.query_proj(hidden_states)
            x = torch.cat([x, ctx], dim=-1)
        logits = self.gate_mlp(x).squeeze(-1)
        return torch.sigmoid(logits)


class TransientQueryRefiner(nn.Module):
    """Residual box & open-vocabulary logit refiner over Markov-fused trajectories.

    Output projections are zero-initialized so the module starts as an exact identity
    over the frozen LLMDet-Tiny / MM-Grounding-DINO predictions, guaranteeing stable fine-tuning.
    """

    def __init__(
        self,
        d_model: int = 256,
        hidden_dim: int = 128,
        enable_semantic_calibrator: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.enable_semantic_calibrator = enable_semantic_calibrator
        self.norm = nn.LayerNorm(d_model)
        self.box_delta_net = nn.Sequential(
            nn.Linear(d_model + 4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )
        self.logit_scale_net = nn.Sequential(
            nn.Linear(d_model + 1, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        # Zero-initialize final layers for safe identity startup
        nn.init.zeros_(self.box_delta_net[-1].weight)
        nn.init.zeros_(self.box_delta_net[-1].bias)
        nn.init.zeros_(self.logit_scale_net[-1].weight)
        nn.init.zeros_(self.logit_scale_net[-1].bias)

        if enable_semantic_calibrator:
            self.text_norm = nn.LayerNorm(d_model)
            self.semantic_query_net = nn.Sequential(
                nn.Linear(d_model + 1, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, d_model),
            )
            nn.init.zeros_(self.semantic_query_net[-1].weight)
            nn.init.zeros_(self.semantic_query_net[-1].bias)
        else:
            self.text_norm = None
            self.semantic_query_net = None

    def forward(
        self,
        boxes: torch.Tensor,          # (B, Q, 4) normalized cxcywh
        logits: torch.Tensor,         # (B, Q, T)
        hidden_state: torch.Tensor,   # (B, Q, D)
        observability: torch.Tensor,  # (B, Q) V_i in (0, 1)
        encoder_text_hidden_state: torch.Tensor | None = None,  # (B, T_enc, D)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        transient_weight = (1.0 - observability).unsqueeze(-1)  # (B, Q, 1)
        h = self.norm(hidden_state)

        # Residual box refinement in logit space
        box_input = torch.cat([h, boxes], dim=-1)
        delta_box = self.box_delta_net(box_input) * transient_weight
        refined_boxes = torch.sigmoid(torch.special.logit(boxes.clamp(1e-5, 1.0 - 1e-5)) + delta_box)

        # Residual confidence calibration bias
        logit_input = torch.cat([h, observability.unsqueeze(-1)], dim=-1)
        logit_bias = self.logit_scale_net(logit_input) * transient_weight
        refined_logits = logits + logit_bias

        # Optional open-vocabulary contrastive semantic disambiguation (e.g. 'helmet' vs bare 'head')
        if (
            self.enable_semantic_calibrator
            and self.semantic_query_net is not None
            and self.text_norm is not None
            and encoder_text_hidden_state is not None
        ):
            delta_q = self.semantic_query_net(logit_input)  # (B, Q, D)
            t_emb = self.text_norm(encoder_text_hidden_state)  # (B, T_enc, D)
            delta_contrastive = torch.matmul(delta_q, t_emb.transpose(-1, -2)) / (float(self.d_model) ** 0.5)
            t_overlap = min(refined_logits.shape[-1], delta_contrastive.shape[-1])
            if t_overlap < refined_logits.shape[-1]:
                pad = torch.zeros(
                    (refined_logits.shape[0], refined_logits.shape[1], refined_logits.shape[-1] - t_overlap),
                    dtype=refined_logits.dtype,
                    device=refined_logits.device,
                )
                delta_full = torch.cat([delta_contrastive[..., :t_overlap], pad], dim=-1)
            else:
                delta_full = delta_contrastive[..., :t_overlap]
            refined_logits = refined_logits + delta_full

        return refined_boxes, refined_logits


class AMCDecoder(nn.Module):
    """Route 3: Absorbing Markov Chain Decoder wrapper over 6-layer LLMDet trajectories."""

    def __init__(
        self,
        d_model: int = 256,
        hidden_dim: int = 64,
        absorption_threshold: float = 0.85,
        enable_transient_refiner: bool = True,
        refiner_hidden_dim: int = 128,
        use_query_context: bool = True,
        enable_semantic_calibrator: bool = False,
    ) -> None:
        super().__init__()
        self.absorption_threshold = absorption_threshold
        self.enable_semantic_calibrator = enable_semantic_calibrator
        self.gate = MarkovAbsorptionGate(
            dynamics_dim=6,
            d_model=d_model,
            hidden_dim=hidden_dim,
            use_query_context=use_query_context,
        )
        self.refiner = (
            TransientQueryRefiner(
                d_model=d_model,
                hidden_dim=refiner_hidden_dim,
                enable_semantic_calibrator=enable_semantic_calibrator,
            )
            if enable_transient_refiner
            else None
        )

    def forward(self, trajectory: DecoderTrajectory) -> AMCDecoderOutput:
        # Run Markov dynamics & halting arithmetic in float32 for numerical stability under FP16 AMP
        device_type = trajectory.layer_boxes.device.type
        with torch.amp.autocast(device_type=device_type, enabled=False):
            traj_fp32 = DecoderTrajectory(
                layer_logits=trajectory.layer_logits.float(),
                layer_boxes=trajectory.layer_boxes.float(),
                layer_hidden_states=trajectory.layer_hidden_states.float(),
                init_reference_points=trajectory.init_reference_points.float(),
                text_token_mask=trajectory.text_token_mask,
                input_ids=trajectory.input_ids,
                encoder_text_hidden_state=(
                    trajectory.encoder_text_hidden_state.float()
                    if trajectory.encoder_text_hidden_state is not None
                    else None
                ),
            )
            return self._forward_fp32(traj_fp32)

    def _forward_fp32(self, trajectory: DecoderTrajectory) -> AMCDecoderOutput:
        dynamics = compute_layer_dynamics(trajectory)  # (B, L, Q, 6)
        a_probs = self.gate(dynamics, trajectory.layer_hidden_states)  # (B, L, Q)

        bsz, num_layers, num_queries = a_probs.shape
        device = a_probs.device
        dtype = a_probs.dtype

        # Absorbing Markov Chain halting distribution h_i^(l):
        # survival_before[:, 0] = 1
        # survival_before[:, l] = prod_{j < l} (1 - a_i^(j))
        one_minus_a = (1.0 - a_probs).clamp(min=1e-6, max=1.0)
        cum_survival = torch.cumprod(one_minus_a, dim=1)  # (B, L, Q)
        ones = torch.ones((bsz, 1, num_queries), device=device, dtype=dtype)
        survival_before = torch.cat([ones, cum_survival[:, :-1]], dim=1)  # (B, L, Q)

        # Halting mass at layers 0..L-2 is survival_before * a_probs;
        # remaining mass at final layer L-1 is survival_before[:, -1] so sum_l h^(l) == 1.
        halting_list = [survival_before[:, l] * a_probs[:, l] for l in range(num_layers - 1)]
        halting_list.append(survival_before[:, -1])
        halting_dist = torch.stack(halting_list, dim=1)  # (B, L, Q)

        # Principled Markov Convergence Observability: V_i = 1 - prod_{l=1..L} (1 - a_i^(l))
        observability = (1.0 - cum_survival[:, -1]).clamp(min=1e-4, max=1.0 - 1e-4)  # (B, Q)

        # Expected absorption depth in [1, L]
        layer_indices = torch.arange(1, num_layers + 1, device=device, dtype=dtype)[None, :, None]
        expected_exit_layer = (halting_dist * layer_indices).sum(dim=1)  # (B, Q)

        # Discrete early-exit layer where cumulative absorption >= threshold
        cum_absorbed = 1.0 - cum_survival  # (B, L, Q)
        absorbed_mask = cum_absorbed >= self.absorption_threshold
        # Find first layer where absorbed_mask is True; default to num_layers if never reached
        first_absorbed = torch.where(
            absorbed_mask.any(dim=1),
            absorbed_mask.float().argmax(dim=1) + 1,
            torch.full((bsz, num_queries), num_layers, device=device, dtype=torch.long),
        )

        # Soft Markov expectation of boxes & logits across layers during training,
        # and smooth weighted fusion at inference (preserves exact gradient flow).
        w = halting_dist.unsqueeze(-1)  # (B, L, Q, 1)
        expected_boxes = (w * trajectory.layer_boxes).sum(dim=1)    # (B, Q, 4)
        expected_logits = (w * trajectory.layer_logits).sum(dim=1)  # (B, Q, T)

        if self.refiner is not None:
            final_boxes, final_logits = self.refiner(
                boxes=expected_boxes,
                logits=expected_logits,
                hidden_state=trajectory.layer_hidden_states[:, -1],
                observability=observability,
                encoder_text_hidden_state=trajectory.encoder_text_hidden_state,
            )
        else:
            final_boxes, final_logits = expected_boxes, expected_logits

        return AMCDecoderOutput(
            final_boxes=final_boxes,
            final_logits=final_logits,
            observability=observability,
            absorption_probs=a_probs,
            halting_dist=halting_dist,
            expected_exit_layer=expected_exit_layer,
            early_exit_layer=first_absorbed,
            dynamics_features=dynamics,
        )
