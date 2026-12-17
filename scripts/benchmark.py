"""Benchmark reproducible: TP4 Baseline vs Solo Script vs Sin Skill vs Con Skill."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

from nltk.stem import PorterStemmer
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction import text
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.tree import DecisionTreeClassifier


def _ensure_src_on_path() -> None:
    script_path = Path(__file__).resolve()
    for parent in script_path.parents:
        candidate = parent / "src"
        if (candidate / "spam_selector").is_dir():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            return


_ensure_src_on_path()

from spam_selector.data import load_dataset, split_dataset  # noqa: E402
from spam_selector.features import (  # noqa: E402
    STRUCTURAL_FEATURE_CATALOG,
    extract_structural_features,
)
from spam_selector.selection import run_deterministic_selection  # noqa: E402


# Tokenizer del TP4 original
_stemmer = PorterStemmer()
_stop_words = text.ENGLISH_STOP_WORDS
_tokenizer_base = TfidfVectorizer().build_tokenizer()


def stem_tokenizer(doc: str) -> list[str]:
    tokens = _tokenizer_base(doc)
    return [_stemmer.stem(w) for w in tokens if w not in _stop_words]


class StructuralFeatureTransformer(BaseEstimator, TransformerMixin):
    """Transformador compatible con scikit-learn Pipeline/ColumnTransformer."""

    def __init__(self, selected_cols: tuple[str, ...] = ()) -> None:
        self.selected_cols = selected_cols

    def fit(self, X: Any, y: Any = None) -> "StructuralFeatureTransformer":
        return self

    def transform(self, X: Any) -> csr_matrix:
        series = X if isinstance(X, pd.Series) else pd.Series(X)
        feats_df, _ = extract_structural_features(series, list(self.selected_cols))
        return csr_matrix(feats_df.values.astype(float))


def load_selection_spec(json_path: str) -> dict[str, Any]:
    """Lee un selected_features.json y separa features válidas vs. no reconocidas."""
    with open(json_path, "r", encoding="utf-8") as f:
        selected = json.load(f)

    approved_ngrams = sorted(
        {
            str(t).lower().strip()
            for t in selected.get("approved_ngrams", [])
            if str(t).strip()
        }
    )
    raw_struct_cols = [str(c).strip() for c in selected.get("structural_features", []) if str(c).strip()]
    valid_struct_cols = [c for c in dict.fromkeys(raw_struct_cols) if c in STRUCTURAL_FEATURE_CATALOG]
    unknown_struct_cols = [c for c in dict.fromkeys(raw_struct_cols) if c not in STRUCTURAL_FEATURE_CATALOG]

    if not approved_ngrams and not valid_struct_cols:
        raise ValueError(f"No se encontraron features válidas en {json_path}")

    return {
        "approved_ngrams": approved_ngrams,
        "valid_struct_cols": tuple(valid_struct_cols),
        "unknown_struct_cols": unknown_struct_cols,
        "requested_struct_count": len(dict.fromkeys(raw_struct_cols)),
    }


def build_feature_transformer(spec: dict[str, Any], scale_structural: bool) -> ColumnTransformer:
    """Construye un ColumnTransformer sin data leakage sobre la columna 'v2'."""
    if spec.get("kind") == "tp4_baseline":
        return ColumnTransformer(
            transformers=[
                (
                    "bow",
                    CountVectorizer(
                        tokenizer=stem_tokenizer,
                        token_pattern=None,
                        min_df=5,
                    ),
                    "v2",
                )
            ]
        )

    transformers = []
    if spec["approved_ngrams"]:
        transformers.append(
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    vocabulary=spec["approved_ngrams"],
                ),
                "v2",
            )
        )

    if spec["valid_struct_cols"]:
        if scale_structural:
            struct_step: Any = Pipeline(
                [
                    ("extract", StructuralFeatureTransformer(spec["valid_struct_cols"])),
                    ("scale", MaxAbsScaler()),
                ]
            )
        else:
            struct_step = StructuralFeatureTransformer(spec["valid_struct_cols"])
        transformers.append(("struct", struct_step, "v2"))

    return ColumnTransformer(transformers=transformers)


def evaluate_variant(
    model_name: str,
    variant_name: str,
    spec: dict[str, Any],
    clf_factory,
    scale_structural: bool,
    X_train_df: pd.DataFrame,
    y_train: np.ndarray,
    X_test_df: pd.DataFrame,
    y_test: np.ndarray,
    cv: StratifiedKFold,
) -> dict[str, Any]:
    """Evalúa con 5-fold CV en train y medición final única en test holdout."""
    pipe_cv = Pipeline(
        [
            ("features", build_feature_transformer(spec, scale_structural=scale_structural)),
            ("clf", clf_factory()),
        ]
    )
    cv_scores = cross_val_score(pipe_cv, X_train_df, y_train, cv=cv, scoring="f1")

    pipe_final = Pipeline(
        [
            ("features", build_feature_transformer(spec, scale_structural=scale_structural)),
            ("clf", clf_factory()),
        ]
    )
    t0 = time.perf_counter()
    pipe_final.fit(X_train_df, y_train)
    train_ms = (time.perf_counter() - t0) * 1000.0

    n_features = int(pipe_final.named_steps["features"].transform(X_train_df[:1]).shape[1])
    y_pred = pipe_final.predict(X_test_df)

    recall_spam = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
    recall_ham = recall_score(y_test, y_pred, pos_label=0, zero_division=0)

    return {
        "Modelo": model_name,
        "Variante": variant_name,
        "Features": n_features,
        "Accuracy": f"{accuracy_score(y_test, y_pred):.4f}",
        "Precision (Spam)": f"{precision_score(y_test, y_pred, pos_label=1, zero_division=0):.4f}",
        "Recall (Spam)": f"{recall_spam:.4f}",
        "F1-Score (Spam)": f"{f1_score(y_test, y_pred, pos_label=1, zero_division=0):.4f}",
        "Recall (Ham)": f"{recall_ham:.4f}",
        "CV F1 Spam (5-fold)": f"{cv_scores.mean():.4f} ± {cv_scores.std():.4f}",
        "Pipeline Fit (ms)": f"{train_ms:.1f}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark reproducible: TP4 vs Solo Script vs Sin Skill vs Con Skill"
    )
    parser.add_argument("--input", required=True, help="Ruta a data/jsons-spam.zip")
    parser.add_argument("--sin-skill", default="outputs/sin_skill/selected_features.json")
    parser.add_argument("--con-skill", default="outputs/con_skill/selected_features.json")
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--test-size", type=float, default=0.4)
    parser.add_argument("--split-seed", type=int, default=20)
    parser.add_argument("--save-markdown", default=None, help="Ruta opcional para guardar la tabla MD")
    parser.add_argument("--save-json", default=None, help="Ruta opcional para guardar resultados JSON")
    args = parser.parse_args()

    df, load_stats = load_dataset(args.input)
    train_df, test_df = split_dataset(df, test_size=args.test_size, random_state=args.split_seed)

    X_train_df = train_df[["v2"]]
    y_train = train_df["target"].values
    X_test_df = test_df[["v2"]]
    y_test = test_df["target"].values

    print(
        f"[INFO] Dataset cargado: {load_stats['raw_messages']} crudos -> "
        f"{load_stats['total_unique_messages']} únicos "
        f"({load_stats['duplicates_removed']} duplicados eliminados) | "
        f"Split estratificado (seed={args.split_seed}): "
        f"train={len(train_df)}, test={len(test_df)}."
    )

    # 1. Baseline TP4
    variants: list[tuple[str, dict[str, Any]]] = [
        ("TP4 Baseline", {"kind": "tp4_baseline"}),
    ]

    # 2. Ablación: Solo Script Determinista (MI >= 0.01 + top-k Chi2 en train, SIN auditoría LLM)
    det = run_deterministic_selection(
        input_path=args.input,
        top_k=args.top_k,
        test_size=args.test_size,
        split_seed=args.split_seed,
        random_state=42,
    )
    det_struct = tuple(
        row["feature"] for row in det["structural_features"] if row["passes_mi_threshold"]
    )
    det_ngrams = sorted(row["term"] for row in det["top_ngrams_chi2"])
    variants.append(
        (
            "Solo Script (sin LLM)",
            {
                "kind": "selected",
                "approved_ngrams": det_ngrams,
                "valid_struct_cols": det_struct,
                "unknown_struct_cols": [],
                "requested_struct_count": len(det_struct),
            },
        )
    )

    # 3. Agente Sin Skill (si existe)
    if Path(args.sin_skill).is_file():
        sin_spec = load_selection_spec(args.sin_skill)
        if sin_spec["unknown_struct_cols"]:
            print(
                f"[WARN] Sin Skill ({args.sin_skill}): "
                f"{len(sin_spec['unknown_struct_cols'])}/{sin_spec['requested_struct_count']} "
                f"features estructurales no pertenecen al catálogo y fueron omitidas: "
                f"{sin_spec['unknown_struct_cols']}"
            )
        variants.append(("Gemini Sin Skill", {"kind": "selected", **sin_spec}))

    # 4. Agente Con Skill (si existe)
    if Path(args.con_skill).is_file():
        con_spec = load_selection_spec(args.con_skill)
        if con_spec["unknown_struct_cols"]:
            print(
                f"[WARN] Con Skill ({args.con_skill}): "
                f"{len(con_spec['unknown_struct_cols'])}/{con_spec['requested_struct_count']} "
                f"features estructurales no pertenecen al catálogo y fueron omitidas: "
                f"{con_spec['unknown_struct_cols']}"
            )
        variants.append(("Gemini Con Skill", {"kind": "selected", **con_spec}))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = [
        (
            "DecisionTree (max_depth=27)",
            lambda: DecisionTreeClassifier(max_depth=27, random_state=42),
            False,
        ),
        (
            "MultinomialNB",
            lambda: MultinomialNB(),
            False,
        ),
        (
            "LogisticRegression (MaxAbsScaler)",
            lambda: LogisticRegression(max_iter=1000, random_state=42),
            True,
        ),
    ]

    results = []
    for model_name, clf_factory, scale_structural in models:
        for var_name, spec in variants:
            results.append(
                evaluate_variant(
                    model_name=model_name,
                    variant_name=var_name,
                    spec=spec,
                    clf_factory=clf_factory,
                    scale_structural=scale_structural,
                    X_train_df=X_train_df,
                    y_train=y_train,
                    X_test_df=X_test_df,
                    y_test=y_test,
                    cv=cv,
                )
            )

    res_df = pd.DataFrame(results)
    markdown_table = res_df.to_markdown(index=False, disable_numparse=True)
    print("\n### Resultados Comparativos: TP4 vs. Solo Script vs. Sin Skill vs. Con Skill\n")
    print(markdown_table)

    if args.save_markdown:
        out_md = Path(args.save_markdown)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(markdown_table + "\n", encoding="utf-8")

    if args.save_json:
        out_json = Path(args.save_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
