"""Unified Hierarchical Markov Grounding Pipeline (Route 3 + Route 2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image
from torchvision.ops import nms

from src.backbone.llmdet_extractor import DecoderTrajectory, LLMDetBackboneExtractor
from src.markov_decoder.amc_decoder import AMCDecoder, AMCDecoderOutput
from src.markov_temporal.visibility_hmm import (
    MultiTrackHMMManager,
    TrackBeliefState,
    VisibilityConditionedHMM,
    calibrate_focal_score,
)
from src.pomdp_router.router import ActionType, POMDPActiveRouter, RoutingDecision
from src.utils.geometry import box_cxcywh_to_xyxy


@dataclass
class FrameInferenceResult:
    """Structured output for a single video/image frame through Markov-Grounding-DINO."""

    boxes_xyxy: np.ndarray            # (K, 4) pixel coordinates
    scores: np.ndarray                # (K,) detection confidence O_t
    observabilities: np.ndarray       # (K,) Route 3 Markov observability V_t
    expected_exit_layers: np.ndarray  # (K,) expected absorption layer in [1, 6]
    labels: list[str]
    tracks: list[TrackBeliefState]
    routing_decisions: dict[int, RoutingDecision]
    zoom_triggers: int = 0
    vlm_triggers: int = 0


class MarkovGroundingPipeline:
    """End-to-end Hierarchical Markov Grounding (LLMDet-Tiny + AMC-Decoder + HMM + POMDP)."""

    def __init__(
        self,
        extractor: LLMDetBackboneExtractor,
        amc_decoder: AMCDecoder,
        hmm_manager: MultiTrackHMMManager | None = None,
        router: POMDPActiveRouter | None = None,
        device: str | torch.device = "cpu",
        score_threshold: float = 0.22,
        focal_center_threshold: float = 0.30,
        focal_temperature: float = 0.35,
        nms_iou_threshold: float = 0.50,
        max_zooms_per_frame: int = 2,
    ) -> None:
        self.extractor = extractor.to(device)
        self.amc_decoder = amc_decoder.to(device)
        self.hmm_manager = hmm_manager or MultiTrackHMMManager(VisibilityConditionedHMM())
        self.router = router or POMDPActiveRouter()
        self.device = torch.device(device)
        self.score_threshold = score_threshold
        self.focal_center_threshold = focal_center_threshold
        self.focal_temperature = focal_temperature
        self.nms_iou_threshold = nms_iou_threshold
        self.max_zooms_per_frame = max_zooms_per_frame

    def reset_temporal_state(self) -> None:
        self.hmm_manager.reset()

    @torch.no_grad()
    def infer_single_image(
        self,
        image: Image.Image,
        text_labels: Sequence[str],
    ) -> tuple[DecoderTrajectory, AMCDecoderOutput, np.ndarray, np.ndarray, np.ndarray, list[str]]:
        """Run frozen LLMDet-Tiny + Route 3 AMC-Decoder on one PIL image."""
        self.extractor.eval()
        self.amc_decoder.eval()

        inputs = self.extractor.prepare_inputs(image, text_labels, device=self.device)
        use_fp16 = self.device.type == "cuda"
        with torch.amp.autocast("cuda", enabled=use_fp16):
            trajectory = self.extractor(
                pixel_values=inputs["pixel_values"],
                input_ids=inputs["input_ids"],
                token_type_ids=inputs.get("token_type_ids"),
                attention_mask=inputs.get("attention_mask"),
                pixel_mask=inputs.get("pixel_mask"),
            )
        amc_out = self.amc_decoder(trajectory)

        # Aggregate token logits -> per-label probabilities (Q, C)
        tokenizer = getattr(self.extractor.processor, "tokenizer", None)
        phrase_probs = self.extractor.aggregate_phrase_scores(
            amc_out.final_logits[0],
            trajectory.input_ids,
            tokenizer=tokenizer,
            text_labels=text_labels,
        )  # (Q, C)
        max_scores, cls_indices = phrase_probs.max(dim=-1)  # (Q,)
        keep_idx = torch.where(max_scores >= self.score_threshold)[0]

        w, h = image.size
        boxes_cxcywh = amc_out.final_boxes[0, keep_idx]
        boxes_xyxy_norm = box_cxcywh_to_xyxy(boxes_cxcywh)
        scale = torch.tensor([w, h, w, h], device=boxes_xyxy_norm.device, dtype=boxes_xyxy_norm.dtype)
        boxes_xyxy_t = boxes_xyxy_norm * scale
        scores_t = max_scores[keep_idx]

        # Apply NMS to suppress duplicate DETR queries overlapping on the same target
        if boxes_xyxy_t.shape[0] > 1:
            nms_keep = nms(boxes_xyxy_t, scores_t, self.nms_iou_threshold)
            keep_idx = keep_idx[nms_keep]
            boxes_xyxy_t = boxes_xyxy_t[nms_keep]
            scores_t = scores_t[nms_keep]

        boxes_xyxy = boxes_xyxy_t.cpu().numpy()
        scores = scores_t.cpu().numpy()
        observabilities = amc_out.observability[0, keep_idx].cpu().numpy()
        labels = [text_labels[int(idx)] for idx in cls_indices[keep_idx].cpu().tolist()]
        return trajectory, amc_out, boxes_xyxy, scores, observabilities, labels

    def process_video_frame(
        self,
        image: Image.Image,
        text_labels: Sequence[str],
        enable_active_zoom: bool = True,
    ) -> FrameInferenceResult:
        """Process one video frame through Route 3 -> Route 2 HMM -> POMDP Active Router."""
        _, amc_out, boxes_xyxy, raw_scores, observabilities, labels = self.infer_single_image(image, text_labels)
        w, h = image.size
        img_area = float(max(w * h, 1))

        # Calibrate Focal-Loss raw scores around center threshold (0.30 -> 0.50) before HMM Bayesian update
        cal_scores = np.array(
            [
                calibrate_focal_score(float(s), self.focal_center_threshold, self.focal_temperature)
                for s in raw_scores
            ],
            dtype=np.float32,
        )
        tracks = self.hmm_manager.step(boxes_xyxy, cal_scores, observabilities)
        decisions: dict[int, RoutingDecision] = {}
        zoom_triggers = 0
        vlm_triggers = 0

        zoom_candidates: list[tuple[float, TrackBeliefState]] = []
        for track in tracks:
            bx1, by1, bx2, by2 = track.box_xyxy
            norm_area = max(0.0, (bx2 - bx1) * (by2 - by1)) / img_area
            decision = self.router.decide(
                belief_present=track.belief_present,
                observability=track.last_observability,
                norm_box_area=norm_area,
            )
            decisions[track.track_id] = decision

            if decision.action == ActionType.ACTIVE_ZOOM_IN:
                zoom_candidates.append((decision.expected_utility, track))
            elif decision.action == ActionType.VLM_VERIFY:
                vlm_triggers += 1

        # Budgeted POMDP active perception: execute top-K highest-utility ROI zoom-ins per frame
        zoom_candidates.sort(key=lambda pair: pair[0], reverse=True)
        selected_zooms = zoom_candidates[: self.max_zooms_per_frame]
        zoom_triggers = len(selected_zooms)
        if enable_active_zoom:
            for _, track in selected_zooms:
                crop_box = self.router.compute_zoom_crop_box(track.box_xyxy, w, h)
                roi = image.crop(crop_box)
                _, _, _, z_scores, z_obs, _ = self.infer_single_image(roi, text_labels)
                if len(z_scores) > 0:
                    best_i = int(np.argmax(z_scores))
                    z_cal = calibrate_focal_score(
                        float(z_scores[best_i]), self.focal_center_threshold, self.focal_temperature
                    )
                    self.hmm_manager.incorporate_secondary_observation(
                        track.track_id,
                        obs_prob=z_cal,
                        observability=float(max(z_obs[best_i], self.router.zoom_expected_observability)),
                    )

        # Extract expected exit layers aligned with kept detections
        exit_layers = amc_out.expected_exit_layer[0].cpu().numpy()
        return FrameInferenceResult(
            boxes_xyxy=boxes_xyxy,
            scores=cal_scores,
            observabilities=observabilities,
            expected_exit_layers=exit_layers,
            labels=labels,
            tracks=tracks,
            routing_decisions=decisions,
            zoom_triggers=zoom_triggers,
            vlm_triggers=vlm_triggers,
        )
