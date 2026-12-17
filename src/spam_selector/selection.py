"""Selección estadística determinista (Mutual Information + Chi-Cuadrado) sin data leakage."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import chi2, mutual_info_classif

from .data import load_dataset, split_dataset
from .features import (
    STRUCTURAL_FEATURE_CATALOG,
    analyze_encoding_artifacts,
    extract_structural_features,
)


def run_deterministic_selection(
    input_path: str,
    top_k: int = 40,
    test_size: float = 0.4,
    split_seed: int = 20,
    random_state: int = 42,
    mi_threshold: float = 0.01,
) -> dict[str, Any]:
    """Ejecuta diagnóstico y ranking de features exclusivamente sobre el split de train."""
    df, load_stats = load_dataset(input_path)
    train_df, test_df = split_dataset(df, test_size=test_size, random_state=split_seed)

    X_train_txt = train_df["v2"]
    y_train = train_df["target"].values

    # 1. Features estructurales (Mutual Information SOLO en train)
    X_struct, _ = extract_structural_features(X_train_txt)
    mi_scores = mutual_info_classif(X_struct, y_train, random_state=random_state)

    struct_ranking = [
        {
            "feature": col,
            "description": STRUCTURAL_FEATURE_CATALOG[col],
            "mutual_info": round(float(score), 4),
            "passes_mi_threshold": bool(score >= mi_threshold),
            "mean_spam": round(float(X_struct.loc[y_train == 1, col].mean()), 3),
            "mean_ham": round(float(X_struct.loc[y_train == 0, col].mean()), 3),
        }
        for col, score in sorted(zip(X_struct.columns, mi_scores), key=lambda x: -x[1])
    ]

    # 2. N-gramas TF-IDF + Chi-Cuadrado SOLO en train
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=5,
        max_features=5000,
        stop_words="english",
    )
    X_tfidf = vec.fit_transform(X_train_txt)
    feature_names = np.array(vec.get_feature_names_out())

    chi2_scores, p_values = chi2(X_tfidf, y_train)
    actual_k = min(top_k, len(feature_names))
    top_idx = np.argsort(chi2_scores)[::-1][:actual_k]

    spam_mask = y_train == 1
    ngram_ranking = []
    for idx in top_idx:
        col_vals = X_tfidf[:, idx].toarray().ravel()
        spam_rate = float((col_vals[spam_mask] > 0).mean())
        ham_rate = float((col_vals[~spam_mask] > 0).mean())
        ngram_ranking.append(
            {
                "term": str(feature_names[idx]),
                "chi2_score": round(float(chi2_scores[idx]), 2),
                "p_value": round(float(p_values[idx]), 6),
                "spam_doc_rate": round(spam_rate, 4),
                "ham_doc_rate": round(ham_rate, 4),
            }
        )

    # 3. Diagnóstico determinista de encoding/mojibake SOLO en train
    encoding_diag = analyze_encoding_artifacts(X_train_txt, y_train)

    return {
        "dataset_summary": {
            **load_stats,
            "split_policy": {
                "test_size": test_size,
                "split_seed": split_seed,
                "stratified": True,
                "selection_scope": "train_only",
            },
            "train_messages": int(len(train_df)),
            "test_messages_held_out": int(len(test_df)),
            "train_spam_count": int(y_train.sum()),
            "train_ham_count": int((y_train == 0).sum()),
            "train_spam_ratio": round(float(y_train.mean()), 4),
            "total_candidate_ngrams": int(X_tfidf.shape[1]),
            "mi_threshold": mi_threshold,
            "top_k_requested": top_k,
        },
        "encoding_diagnostics": encoding_diag,
        "structural_features": struct_ranking,
        "top_ngrams_chi2": ngram_ranking,
    }
