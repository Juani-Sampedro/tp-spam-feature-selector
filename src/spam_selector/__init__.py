"""Biblioteca compartida para carga determinista, extracción y selección de features SMS Spam."""

from .data import load_dataset, split_dataset
from .features import (
    STRUCTURAL_FEATURE_CATALOG,
    analyze_encoding_artifacts,
    extract_structural_features,
)
from .selection import run_deterministic_selection

__all__ = [
    "STRUCTURAL_FEATURE_CATALOG",
    "analyze_encoding_artifacts",
    "extract_structural_features",
    "load_dataset",
    "run_deterministic_selection",
    "split_dataset",
]
