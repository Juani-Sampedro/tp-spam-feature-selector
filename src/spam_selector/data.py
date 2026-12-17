"""Carga determinista y partición estratificada fija del dataset SMS Spam."""

from __future__ import annotations

import glob
import json
import os
import zipfile
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split


def load_dataset(input_path: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Carga mensajes desde un .zip o carpeta de .json en orden determinista.

    Los archivos se ordenan por nombre base (y ruta completa como desempate) para
    garantizar exactamente el mismo orden de filas entre .zip, carpetas locales y
    distintos sistemas operativos antes de deduplicar y dividir en train/test.
    """
    records: list[dict[str, Any]] = []

    if input_path.endswith(".zip"):
        with zipfile.ZipFile(input_path, "r") as zf:
            json_names = sorted(
                (name for name in zf.namelist() if name.endswith(".json")),
                key=lambda p: (os.path.basename(p), p),
            )
            for name in json_names:
                with zf.open(name) as f:
                    records.append(json.load(f))
    else:
        json_paths = sorted(
            glob.glob(os.path.join(input_path, "**", "*.json"), recursive=True),
            key=lambda p: (os.path.basename(p), p),
        )
        for path in json_paths:
            with open(path, "r", encoding="utf-8") as f:
                records.append(json.load(f))

    if not records:
        raise ValueError(f"No se encontraron archivos .json válidos en: {input_path}")

    df_raw = pd.DataFrame(records).dropna(subset=["v1", "v2"]).copy()
    raw_count = int(len(df_raw))
    df = df_raw.drop_duplicates(subset=["v2"], keep="first").reset_index(drop=True)
    duplicates_removed = raw_count - int(len(df))
    df["target"] = (df["v1"].astype(str).str.strip().str.lower() == "spam").astype(int)

    stats = {
        "raw_messages": raw_count,
        "duplicates_removed": duplicates_removed,
        "total_unique_messages": int(len(df)),
        "spam_count_total": int(df["target"].sum()),
        "ham_count_total": int((df["target"] == 0).sum()),
        "spam_ratio_total": round(float(df["target"].mean()), 4),
    }
    return df, stats


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.4,
    random_state: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide el dataset deduplicado en train/test estratificados y reproducibles."""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["target"].values,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)
