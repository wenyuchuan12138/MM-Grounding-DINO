"""Minimalist Scheme 1: Plug-in 1-to-1 Localization Quality Calibrators (Strict 1x Speed)."""

from src.iou_calibrator.geo_iou_head import (
    BaseIoUQualityCalibrator,
    ContinuousIoUQualityLoss,
    GeoIoUResidualHead,
    GeoIoUTinyHead,
    SRGeoIoUHead,
    extract_geometric_competition_24d,
    extract_self_ratio_26d,
    stabilize_converged_boxes_l56,
)

__all__ = [
    "BaseIoUQualityCalibrator",
    "ContinuousIoUQualityLoss",
    "GeoIoUResidualHead",
    "GeoIoUTinyHead",
    "SRGeoIoUHead",
    "extract_geometric_competition_24d",
    "extract_self_ratio_26d",
    "stabilize_converged_boxes_l56",
]
