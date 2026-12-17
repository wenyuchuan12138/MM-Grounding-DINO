"""Frozen LLMDet-Tiny / MM-Grounding-DINO backbone wrapper with 6-layer decoder trajectory extraction."""

from .llmdet_extractor import DecoderTrajectory, LLMDetBackboneExtractor

__all__ = ["DecoderTrajectory", "LLMDetBackboneExtractor"]
