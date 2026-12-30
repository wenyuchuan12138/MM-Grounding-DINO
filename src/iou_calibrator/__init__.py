"""Minimalist Scheme 1: Plug-in 1-to-1 Localization Quality Calibrators (2.3K & 12.5K Params)."""

from src.iou_calibrator.geo_iou_head import (
    BaseIoUQualityCalibrator,
    ContinuousIoUQualityLoss,
    GeoIoUResidualHead,
    GeoIoUTinyHead,
    extract_geometric_competition_24d,
)

__all__ = [
    "BaseIoUQualityCalibrator",
    "ContinuousIoUQualityLoss",
    "GeoIoUResidualHead",
    "GeoIoUTinyHead",
    "extract_geometric_competition_24d",
]
