import argparse
import glob
import json
import os
import re
import zipfile
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import chi2, mutual_info_classif


def load_dataset(input_path: str) -> tuple[pd.DataFrame, int, int]:
    records = []
    if input_path.endswith(".zip"):
        with zipfile.ZipFile(input_path, "r") as z:
            for name in z.namelist():
                if name.endswith(".json"):
                    with z.open(name) as f:
                        records.append(json.load(f))
    else:
        for path in glob.glob(os.path.join(input_path, "**", "*.json"), recursive=True):
            with open(path, "r", encoding="utf-8") as f:
                records.append(json.load(f))

    df_raw = pd.DataFrame(records).dropna(subset=["v1", "v2"])
    raw_count = len(df_raw)
    df = df_raw.drop_duplicates(subset=["v2"]).reset_index(drop=True)
    duplicates_removed = raw_count - len(df)
    df["target"] = (df["v1"].str.lower() == "spam").astype(int)
    return df, raw_count, duplicates_removed


def extract_structural_features(texts: pd.Series) -> pd.DataFrame:
    feats = pd.DataFrame(index=texts.index)
    feats["char_len"] = texts.str.len()
    feats["word_count"] = texts.str.split().str.len()
    feats["digit_count"] = texts.apply(lambda s: sum(c.isdigit() for c in s))
    feats["upper_ratio"] = texts.apply(
        lambda s: sum(c.isupper() for c in s) / max(len(s), 1)
    )
    feats["exclamation_count"] = texts.str.count("!")
    feats["has_currency"] = texts.apply(
        lambda s: int(bool(re.search(r"[$£€]|free|win|prize", s, re.IGNORECASE)))
    )
    feats["has_phone_or_code"] = texts.apply(
        lambda s: int(bool(re.search(r"\b\d{5,}\b", s)))
    )
    feats["non_ascii_count"] = texts.apply(
        lambda s: sum(ord(c) > 127 for c in s)
    )
    return feats


def main():
    parser = argparse.ArgumentParser(
        description="Feature Selection determinista para SMS Spam"
    )
    parser.add_argument(
        "--input", required=True, help="Ruta al archivo .zip o carpeta con JSONs"
    )
    parser.add_argument(
        "--top-k", type=int, default=40, help="Cantidad de n-gramas a devolver"
    )
    args = parser.parse_args()

    df, raw_count, duplicates_removed = load_dataset(args.input)
    y = df["target"].values

    # 1. Features estructurales (Mutual Information)
    X_struct = extract_structural_features(df["v2"])
    mi_struct = mutual_info_classif(X_struct, y, random_state=42)
    struct_ranking = [
        {
            "feature": col,
            "mutual_info": round(float(score), 4),
            "mean_spam": round(float(X_struct.loc[y == 1, col].mean()), 3),
            "mean_ham": round(float(X_struct.loc[y == 0, col].mean()), 3),
        }
        for col, score in sorted(zip(X_struct.columns, mi_struct), key=lambda x: -x[1])
    ]

    # 2. N-gramas TF-IDF (Chi-Cuadrado)
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=5,
        max_features=5000,
        stop_words="english",
    )
    X_tfidf = vec.fit_transform(df["v2"])
    feature_names = np.array(vec.get_feature_names_out())

    chi2_scores, p_values = chi2(X_tfidf, y)
    top_idx = np.argsort(chi2_scores)[::-1][: args.top_k]

    spam_mask = y == 1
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

    result = {
        "dataset_summary": {
            "raw_messages": int(raw_count),
            "duplicates_removed": int(duplicates_removed),
            "total_unique_messages": int(len(df)),
            "spam_count": int(y.sum()),
            "ham_count": int((y == 0).sum()),
            "spam_ratio": round(float(y.mean()), 4),
            "total_candidate_ngrams": int(X_tfidf.shape[1]),
        },
        "structural_features": struct_ranking,
        "top_ngrams_chi2": ngram_ranking,
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
