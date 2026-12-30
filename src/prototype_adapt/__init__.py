"""Training-Free Geometry-Gated Visual Prototype Adaptation (0 Params, 1x Speed)."""

from src.prototype_adapt.geometry_gated_tda import (
    AdaptationMode,
    GGTDAConfig,
    GGTDAStepDiagnostics,
    GeometryGatedPrototypeAdapter,
)

__all__ = [
    "AdaptationMode",
    "GGTDAConfig",
    "GGTDAStepDiagnostics",
    "GeometryGatedPrototypeAdapter",
]
