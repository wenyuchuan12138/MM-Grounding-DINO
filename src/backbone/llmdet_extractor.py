"""Frozen LLMDet-Tiny (MM-Grounding-DINO) backbone wrapper exposing all 6 decoder layers.

Standard ``MMGroundingDinoForObjectDetection.forward()`` discards intermediate layer logits
and boxes during inference. This extractor runs the frozen vision-language backbone and
decoder once, then applies each decoder stage's ``class_embed[l]`` and ``bbox_embed[l]``
to produce the full 6-layer refinement trajectory:
    (layer_boxes, layer_logits, layer_hidden_states, init_reference_points)
needed by Route 3 (Absorbing Markov Chain Decoder) and pre-validation diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


@dataclass
class DecoderTrajectory:
    """Full 6-layer decoder trajectory extracted from LLMDet-Tiny / MM-Grounding-DINO."""

    layer_logits: torch.Tensor          # (B, L, Q, T) raw token logits per decoder layer
    layer_boxes: torch.Tensor           # (B, L, Q, 4) normalized (cx, cy, w, h) per decoder layer
    layer_hidden_states: torch.Tensor | None  # (B, L, Q, D) decoder query embeddings per layer
    init_reference_points: torch.Tensor  # (B, Q, 4) initial query selection boxes before layer 1
    text_token_mask: torch.Tensor       # (B, T) bool mask for valid text tokens
    input_ids: torch.Tensor | None = None
    encoder_text_hidden_state: torch.Tensor | None = None  # (B, T, D)

    @property
    def num_layers(self) -> int:
        return int(self.layer_logits.shape[1])

    @property
    def num_queries(self) -> int:
        return int(self.layer_logits.shape[2])


class LLMDetBackboneExtractor(nn.Module):
    """Wraps a HuggingFace MM-Grounding-DINO / LLMDet model to extract 6-layer trajectories.

    By default freezes all backbone, encoder, and decoder weights so only lightweight
    Markov modules (< 5M parameters) are trained on Colab T4.
    """

    def __init__(
        self,
        model: nn.Module,
        processor: Any | None = None,
        freeze: bool = True,
    ) -> None:
        super().__init__()
        self.base_model = model
        self.processor = processor
        self.freeze = freeze
        if freeze:
            self.freeze_parameters()

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str = "iSEE-Laboratory/llmdet_tiny",
        fallback_checkpoint: str | None = "openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det",
        freeze: bool = True,
        device: str | torch.device | None = None,
    ) -> "LLMDetBackboneExtractor":
        """Load LLMDet-Tiny (or fallback MM-Grounding-DINO-T) from HuggingFace Hub."""
        try:
            processor = AutoProcessor.from_pretrained(checkpoint)
            model = AutoModelForZeroShotObjectDetection.from_pretrained(checkpoint)
        except Exception as exc:
            if fallback_checkpoint is None:
                raise RuntimeError(f"Failed to load checkpoint '{checkpoint}': {exc}") from exc
            processor = AutoProcessor.from_pretrained(fallback_checkpoint)
            model = AutoModelForZeroShotObjectDetection.from_pretrained(fallback_checkpoint)

        wrapper = cls(model=model, processor=processor, freeze=freeze)
        if device is not None:
            wrapper.to(device)
        return wrapper

    def freeze_parameters(self) -> None:
        """Freeze all parameters of the base LLMDet / MM-Grounding-DINO model."""
        for p in self.base_model.parameters():
            p.requires_grad = False
        self.base_model.eval()

    def train(self, mode: bool = True) -> "LLMDetBackboneExtractor":
        """Keep frozen base model in eval mode even when outer module calls .train()."""
        super().train(mode)
        if self.freeze:
            self.base_model.eval()
        return self

    def prepare_inputs(
        self,
        images: Image.Image | Sequence[Image.Image],
        text_labels: Sequence[str] | Sequence[Sequence[str]],
        device: str | torch.device | None = None,
    ) -> dict[str, torch.Tensor]:
        """Tokenize text labels and preprocess images via HuggingFace AutoProcessor."""
        if self.processor is None:
            raise RuntimeError("Processor is not attached to LLMDetBackboneExtractor.")

        if isinstance(images, Image.Image):
            images_list = [images]
        else:
            images_list = list(images)

        # Normalize text_labels to list[list[str]] with clean lowercase phrases
        if len(text_labels) > 0 and isinstance(text_labels[0], str):
            clean = [str(lbl).replace("_", " ").strip().lower() for lbl in text_labels]
            labels_batch = [clean for _ in range(len(images_list))]
        else:
            labels_batch = [
                [str(lbl).replace("_", " ").strip().lower() for lbl in lbls]  # type: ignore[union-attr]
                for lbls in text_labels
            ]

        inputs = self.processor(images=images_list, text=labels_batch, padding=True, return_tensors="pt")
        if device is not None:
            inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        return inputs

    def forward(
        self,
        pixel_values: torch.FloatTensor,
        input_ids: torch.LongTensor,
        token_type_ids: torch.LongTensor | None = None,
        attention_mask: torch.LongTensor | None = None,
        pixel_mask: torch.BoolTensor | None = None,
    ) -> DecoderTrajectory:
        """Run the base model and project all 6 decoder layers to logits and boxes."""
        context = torch.no_grad() if self.freeze else torch.enable_grad()
        with context:
            outputs = self.base_model.model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                token_type_ids=token_type_ids,
                attention_mask=attention_mask,
                pixel_mask=pixel_mask,
                return_dict=True,
            )

            enc_text_hidden_state = outputs.encoder_last_hidden_state_text
            hidden_states = outputs.intermediate_hidden_states          # (B, L, Q, D)
            init_reference_points = outputs.init_reference_points       # (B, Q, 4)
            inter_reference_points = outputs.intermediate_reference_points  # (B, L, Q, 4)

            if attention_mask is None:
                text_token_mask = torch.ones(
                    input_ids.shape, dtype=torch.bool, device=input_ids.device
                )
            else:
                text_token_mask = attention_mask.bool()

            num_levels = hidden_states.shape[1]
            layer_classes: list[torch.Tensor] = []
            layer_coords: list[torch.Tensor] = []

            for level in range(num_levels):
                if level == 0:
                    reference = init_reference_points
                else:
                    reference = inter_reference_points[:, level - 1]
                reference_logit = torch.special.logit(reference, eps=1e-5)

                outputs_class = self.base_model.class_embed[level](
                    vision_hidden_state=hidden_states[:, level],
                    text_hidden_state=enc_text_hidden_state,
                    text_token_mask=text_token_mask,
                )
                delta_bbox = self.base_model.bbox_embed[level](hidden_states[:, level])

                ref_dims = reference_logit.shape[-1]
                if ref_dims == 4:
                    outputs_coord_logits = delta_bbox + reference_logit
                elif ref_dims == 2:
                    delta_bbox = delta_bbox.clone()
                    delta_bbox[..., :2] = delta_bbox[..., :2] + reference_logit
                    outputs_coord_logits = delta_bbox
                else:
                    raise ValueError(f"Unexpected reference coordinate dimension: {ref_dims}")

                outputs_coord = outputs_coord_logits.sigmoid()
                layer_classes.append(outputs_class)
                layer_coords.append(outputs_coord)

            # Stack along layer dimension -> (B, L, Q, ...)
            layer_logits = torch.stack(layer_classes, dim=1)
            layer_boxes = torch.stack(layer_coords, dim=1)

            # MMGroundingDinoContrastiveEmbedding pads logits to max_text_len (e.g. 256);
            # align text_token_mask to match layer_logits.shape[-1] so downstream masking is exact.
            logit_text_len = layer_logits.shape[-1]
            if text_token_mask.shape[-1] < logit_text_len:
                pad_len = logit_text_len - text_token_mask.shape[-1]
                pad = torch.zeros(
                    (text_token_mask.shape[0], pad_len),
                    dtype=torch.bool,
                    device=text_token_mask.device,
                )
                text_token_mask = torch.cat([text_token_mask, pad], dim=-1)
            elif text_token_mask.shape[-1] > logit_text_len:
                text_token_mask = text_token_mask[:, :logit_text_len]

        return DecoderTrajectory(
            layer_logits=layer_logits,
            layer_boxes=layer_boxes,
            layer_hidden_states=hidden_states,
            init_reference_points=init_reference_points,
            text_token_mask=text_token_mask,
            input_ids=input_ids,
            encoder_text_hidden_state=enc_text_hidden_state,
        )

    @staticmethod
    def match_label_token_spans(
        input_ids: torch.Tensor,
        tokenizer: Any,
        text_labels: Sequence[str],
    ) -> list[list[int]]:
        """Return token index spans in ``input_ids[0]`` for each phrase in ``text_labels``."""
        if tokenizer is None or len(text_labels) == 0:
            return []

        ids_seq = input_ids[0].tolist() if input_ids.ndim >= 2 else input_ids.tolist()
        boundary_ids = {
            getattr(tokenizer, "cls_token_id", 101),
            getattr(tokenizer, "sep_token_id", 102),
            1012,  # '.' separator in BERT
        }
        spans: list[list[int]] = []

        for label in text_labels:
            clean_label = str(label).replace("_", " ").strip().lower()
            label_ids = tokenizer.encode(clean_label, add_special_tokens=False)
            matched_indices: list[int] = []
            if label_ids:
                span_len = len(label_ids)
                # First try exact phrase-boundary match (prevents 'helmet' matching inside 'no helmet')
                for start in range(len(ids_seq) - span_len + 1):
                    if ids_seq[start : start + span_len] == label_ids:
                        prev_ok = start == 0 or ids_seq[start - 1] in boundary_ids
                        next_ok = (start + span_len >= len(ids_seq)) or (ids_seq[start + span_len] in boundary_ids)
                        if prev_ok and next_ok:
                            matched_indices.extend(range(start, start + span_len))
                            break
                # Fallback to substring match if custom tokenizer uses different separators
                if not matched_indices:
                    for start in range(len(ids_seq) - span_len + 1):
                        if ids_seq[start : start + span_len] == label_ids:
                            matched_indices.extend(range(start, start + span_len))
                            break
            spans.append(matched_indices)
        return spans

    @staticmethod
    def aggregate_phrase_scores(
        logits: torch.Tensor,
        input_ids: torch.Tensor,
        tokenizer: Any,
        text_labels: Sequence[str],
    ) -> torch.Tensor:
        """Map token-level logits (..., T) to per-label probabilities (..., C) via max-pooling over label token spans.

        This allows clean per-class evaluation and HMM observation extraction on open-vocabulary prompts.
        """
        probs = logits.sigmoid()
        if probs.ndim < 2:
            raise ValueError("Expected logits with at least 2 dimensions (..., T).")

        # Fallback if tokenizer is unavailable: return max over all tokens as single score
        if tokenizer is None or len(text_labels) == 0:
            return probs.max(dim=-1, keepdim=True).values

        spans = LLMDetBackboneExtractor.match_label_token_spans(input_ids, tokenizer, text_labels)
        per_class_probs: list[torch.Tensor] = []

        for matched_indices in spans:
            valid_idx = [i for i in matched_indices if i < probs.shape[-1]]
            if valid_idx:
                idx_tensor = torch.tensor(valid_idx, dtype=torch.long, device=logits.device)
                cls_prob = probs.index_select(-1, idx_tensor).max(dim=-1).values
            else:
                cls_prob = probs.new_zeros(probs.shape[:-1])
            per_class_probs.append(cls_prob)

        return torch.stack(per_class_probs, dim=-1)
