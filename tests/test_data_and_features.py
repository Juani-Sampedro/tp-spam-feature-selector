"""Pruebas de determinismo, partición sin leakage y extracción de features."""

from __future__ import annotations

from pathlib import Path
import zipfile

import pandas as pd

from spam_selector.data import load_dataset, split_dataset
from spam_selector.features import (
    STRUCTURAL_FEATURE_CATALOG,
    analyze_encoding_artifacts,
    extract_structural_features,
)

DATA_ZIP = Path(__file__).resolve().parents[1] / "data" / "jsons-spam.zip"


def test_load_dataset_deterministic_zip_vs_directory(tmp_path: Path) -> None:
    """Cargar desde .zip o desde carpeta extraída debe dar exactamente el mismo DataFrame."""
    df_zip, stats_zip = load_dataset(str(DATA_ZIP))

    extract_dir = tmp_path / "extracted"
    with zipfile.ZipFile(DATA_ZIP, "r") as zf:
        zf.extractall(extract_dir)

    df_dir, stats_dir = load_dataset(str(extract_dir))

    assert stats_zip == stats_dir
    assert stats_zip["raw_messages"] == 5572
    assert stats_zip["duplicates_removed"] == 403
    assert stats_zip["total_unique_messages"] == 5169
    assert df_zip["v2"].is_unique
    pd.testing.assert_frame_equal(df_zip, df_dir)


def test_split_dataset_disjoint_and_stratified() -> None:
    """Train y test deben ser disjuntos en v2 y mantener la proporción de spam."""
    df, _ = load_dataset(str(DATA_ZIP))
    train_df, test_df = split_dataset(df, test_size=0.4, random_state=20)

    assert len(train_df) == 3101
    assert len(test_df) == 2068
    assert set(train_df["v2"]).isdisjoint(set(test_df["v2"]))
    assert abs(train_df["target"].mean() - test_df["target"].mean()) < 0.002


def test_extract_structural_features_reports_unknown_columns() -> None:
    """Debe extraer solo features válidas del catálogo y reportar las desconocidas."""
    sample = pd.Series(
        [
            "FREE PRIZE!! Call 0800123456 now at www.example.com for £100",
            "Hey, are you coming to dinner tonight?",
        ]
    )
    feats, unknown = extract_structural_features(
        sample, ["char_len", "has_currency", "has_url", "invented_col"]
    )

    assert list(feats.columns) == ["char_len", "has_currency", "has_url"]
    assert unknown == ["invented_col"]
    assert feats.loc[0, "has_currency"] == 1
    assert feats.loc[1, "has_currency"] == 0
    assert feats.loc[0, "has_url"] == 1
    assert feats.loc[1, "has_url"] == 0


def test_has_currency_does_not_conflate_promo_keywords() -> None:
    """has_currency solo debe detectar símbolos monetarios reales ($, £, €)."""
    sample = pd.Series(["Free win prize today", "Win $50 now", "Claim £100", "Pay €20"])
    feats, _ = extract_structural_features(sample, ["has_currency"])
    assert feats["has_currency"].tolist() == [0, 1, 1, 1]


def test_encoding_diagnostics_detects_mojibake_in_train() -> None:
    """Confirma que el diagnóstico detecta la corrupción de £ -> тБ en el dataset real."""
    df, _ = load_dataset(str(DATA_ZIP))
    train_df, _ = split_dataset(df, test_size=0.4, random_state=20)
    diag = analyze_encoding_artifacts(train_df["v2"], train_df["target"].values)

    assert diag["spam"]["valid_currency_counts"]["£"] == 0
    assert diag["spam"]["valid_currency_counts"]["€"] == 0
    top_seq = diag["spam"]["top_non_ascii_sequences_by_msg"][0]
    assert top_seq["sequence"] == "тБ"
    assert top_seq["message_count"] > 100
    assert len(STRUCTURAL_FEATURE_CATALOG) == 10
