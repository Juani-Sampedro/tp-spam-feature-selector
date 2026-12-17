"""Pruebas unitarias para el pipeline de benchmark."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_PATH = REPO_ROOT / "scripts" / "benchmark.py"


def _load_benchmark():
    spec = importlib.util.spec_from_file_location("benchmark", BENCHMARK_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def test_load_selection_spec_tracks_unknown_structural_features(tmp_path: Path) -> None:
    bench = _load_benchmark()
    json_path = tmp_path / "selected.json"
    json_path.write_text(
        json.dumps(
            {
                "structural_features": ["char_len", "digit_count", "length", "num_digits"],
                "approved_ngrams": ["Free", "free", "prize"],
            }
        ),
        encoding="utf-8",
    )

    spec = bench.load_selection_spec(str(json_path))
    assert spec["approved_ngrams"] == ["free", "prize"]
    assert spec["valid_struct_cols"] == ("char_len", "digit_count")
    assert spec["unknown_struct_cols"] == ["length", "num_digits"]
    assert spec["requested_struct_count"] == 4


def test_evaluate_variant_pipeline_runs_with_cv_and_recall_ham() -> None:
    bench = _load_benchmark()
    spam_texts = [
        f"FREE prize claim now call 080012345{i} at www.spam{i}.com!!"
        for i in range(15)
    ]
    ham_texts = [
        f"Hey are you coming to lunch today at noon number {i}?"
        for i in range(25)
    ]
    df = pd.DataFrame(
        {
            "v2": spam_texts + ham_texts,
            "target": [1] * len(spam_texts) + [0] * len(ham_texts),
        }
    )
    train_df = df.iloc[::2].reset_index(drop=True)
    test_df = df.iloc[1::2].reset_index(drop=True)

    spec = {
        "kind": "selected",
        "approved_ngrams": ["free", "prize", "claim"],
        "valid_struct_cols": ("digit_count", "has_url", "exclamation_count"),
        "unknown_struct_cols": [],
        "requested_struct_count": 3,
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    row = bench.evaluate_variant(
        model_name="LogisticRegression (MaxAbsScaler)",
        variant_name="Test Variant",
        spec=spec,
        clf_factory=lambda: LogisticRegression(max_iter=1000, random_state=42),
        scale_structural=True,
        X_train_df=train_df[["v2"]],
        y_train=train_df["target"].values,
        X_test_df=test_df[["v2"]],
        y_test=test_df["target"].values,
        cv=cv,
    )

    assert row["Features"] == 6
    assert "±" in row["CV F1 Spam (5-fold)"]
    assert float(row["Recall (Ham)"]) >= 0.0
    assert float(row["F1-Score (Spam)"]) > 0.8
