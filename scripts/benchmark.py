import argparse
import glob
import json
import os
import re
import time
import zipfile
import pandas as pd
from nltk.stem import PorterStemmer 
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import text
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier


def load_dataset(input_path: str) -> pd.DataFrame:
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

    df = pd.DataFrame(records)
    df = df.dropna(subset=["v1", "v2"]).drop_duplicates(subset=["v2"]).reset_index(drop=True)
    df["target"] = (df["v1"].str.lower() == "spam").astype(int)
    return df


def extract_structural_features(texts: pd.Series, selected_cols: list) -> pd.DataFrame:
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
    valid_cols = [c for c in selected_cols if c in feats.columns]
    return feats[valid_cols]


# Tokenizer del TP4 original
stemmer = PorterStemmer()
stop_words = text.ENGLISH_STOP_WORDS
tokenizer_base = TfidfVectorizer().build_tokenizer()


def stem_tokenizer(doc: str):
    tokens = tokenizer_base(doc)
    return [stemmer.stem(w) for w in tokens if w not in stop_words]


def build_feature_matrices(json_path: str, X_train_txt: pd.Series, X_test_txt: pd.Series):
    with open(json_path, "r", encoding="utf-8") as f:
        selected = json.load(f)

    approved_ngrams = sorted(
        set(str(t).lower().strip() for t in selected.get("approved_ngrams", []) if str(t).strip())
    )
    struct_cols = selected.get("structural_features", [])

    matrices_train = []
    matrices_test = []

    if approved_ngrams:
        vec = TfidfVectorizer(ngram_range=(1, 2), vocabulary=approved_ngrams)
        matrices_train.append(vec.fit_transform(X_train_txt))
        matrices_test.append(vec.transform(X_test_txt))

    if struct_cols:
        tr_df = extract_structural_features(X_train_txt, struct_cols)
        te_df = extract_structural_features(X_test_txt, struct_cols)
        if not tr_df.empty:
            matrices_train.append(csr_matrix(tr_df.values))
            matrices_test.append(csr_matrix(te_df.values))

    if not matrices_train:
        raise ValueError(f"No se encontraron features válidas en {json_path}")

    return hstack(matrices_train).tocsr(), hstack(matrices_test).tocsr()


def evaluate_model(name: str, variant: str, clf, X_tr, y_tr, X_te, y_te) -> dict:
    t0 = time.perf_counter()
    clf.fit(X_tr, y_tr)
    train_ms = (time.perf_counter() - t0) * 1000
    y_pred = clf.predict(X_te)

    return {
        "Modelo": name,
        "Variante": variant,
        "Features": X_tr.shape[1],
        "Accuracy": f"{accuracy_score(y_te, y_pred):.4f}",
        "Precision (Spam)": f"{precision_score(y_te, y_pred, zero_division=0):.4f}",
        "Recall (Spam)": f"{recall_score(y_te, y_pred, zero_division=0):.4f}",
        "F1-Score (Spam)": f"{f1_score(y_te, y_pred, zero_division=0):.4f}",
        "Train (ms)": f"{train_ms:.1f}",
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark: TP4 vs Sin Skill vs Con Skill")
    parser.add_argument("--input", required=True, help="Ruta a data/jsons-spam.zip")
    parser.add_argument("--sin-skill", default="outputs/sin_skill/selected_features.json")
    parser.add_argument("--con-skill", default="outputs/con_skill/selected_features.json")
    args = parser.parse_args()

    df = load_dataset(args.input)
    X_train_txt, X_test_txt, y_train, y_test = train_test_split(
        df["v2"],
        df["target"].values,
        test_size=0.4,
        random_state=20,
        stratify=df["target"].values,
    )

    # Preparar variantes disponibles
    variants = []

    # 1. Baseline TP4
    vec_base = CountVectorizer(tokenizer=stem_tokenizer, token_pattern=None, min_df=5)
    variants.append(("TP4 Baseline", vec_base.fit_transform(X_train_txt), vec_base.transform(X_test_txt)))

    # 2. LLM Sin Skill (si existe el JSON)
    if os.path.exists(args.sin_skill):
        X_tr_sin, X_te_sin = build_feature_matrices(args.sin_skill, X_train_txt, X_test_txt)
        variants.append(("Gemini Sin Skill", X_tr_sin, X_te_sin))

    # 3. LLM Con Skill (si existe el JSON)
    if os.path.exists(args.con_skill):
        X_tr_con, X_te_con = build_feature_matrices(args.con_skill, X_train_txt, X_test_txt)
        variants.append(("Gemini Con Skill", X_tr_con, X_te_con))

    results = []
    for clf_name, clf_factory in [
        ("DecisionTree (max_depth=27)", lambda: DecisionTreeClassifier(max_depth=27, random_state=42)),
        ("MultinomialNB", lambda: MultinomialNB()),
    ]:
        for var_name, X_tr, X_te in variants:
            results.append(evaluate_model(clf_name, var_name, clf_factory(), X_tr, y_train, X_te, y_test))

    res_df = pd.DataFrame(results)
    print("\n### Resultados Comparativos: TP4 vs. Sin Skill vs. Con Skill\n")
    print(res_df.to_markdown(index=False))


if __name__ == "__main__":
    main()
