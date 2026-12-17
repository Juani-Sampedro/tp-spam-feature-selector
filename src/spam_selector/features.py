"""Catálogo contractual de features estructurales y diagnóstico de encoding."""

from __future__ import annotations

from collections import Counter
import re
from typing import Any, Sequence

import numpy as np
import pandas as pd

STRUCTURAL_FEATURE_CATALOG: dict[str, str] = {
    "char_len": "Longitud total del mensaje en caracteres.",
    "word_count": "Cantidad de palabras separadas por espacios.",
    "digit_count": "Cantidad total de dígitos numéricos (0-9).",
    "upper_ratio": "Proporción de letras en mayúscula respecto al largo del mensaje.",
    "exclamation_count": "Cantidad de signos de exclamación (!).",
    "question_count": "Cantidad de signos de interrogación (?).",
    "has_currency": "Presencia de símbolos monetarios UTF-8 válidos ($, £, €).",
    "has_phone_or_code": "Presencia de secuencias de 5 o más dígitos (teléfonos o shortcodes).",
    "has_url": "Presencia de URLs o referencias web (http, https, www., .com, .co.uk, .net).",
    "non_ascii_count": "Cantidad de caracteres fuera de ASCII (ord(c) > 127); auditar posible mojibake.",
}

_CURRENCY_RE = re.compile(r"[$£€]")
_PHONE_OR_CODE_RE = re.compile(r"\b\d{5,}\b")
_URL_RE = re.compile(r"(?:https?://|www\.|\b[a-z0-9-]+\.(?:com|co\.uk|net|org|uk)\b)", re.IGNORECASE)
_NON_ASCII_SEQ_RE = re.compile(r"[^\x00-\x7F]{2,}")


def extract_structural_features(
    texts: pd.Series,
    selected_cols: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Extrae features estructurales del catálogo oficial.

    Devuelve (dataframe_con_columnas_validas, lista_de_columnas_desconocidas).
    Si selected_cols es None, devuelve todas las features del catálogo.
    """
    s_texts = texts.astype(str)
    feats = pd.DataFrame(index=s_texts.index)

    feats["char_len"] = s_texts.str.len()
    feats["word_count"] = s_texts.str.split().str.len()
    feats["digit_count"] = s_texts.apply(lambda s: sum(c.isdigit() for c in s))
    feats["upper_ratio"] = s_texts.apply(
        lambda s: sum(c.isupper() for c in s) / max(len(s), 1)
    )
    feats["exclamation_count"] = s_texts.str.count("!")
    feats["question_count"] = s_texts.str.count(r"\?")
    feats["has_currency"] = s_texts.apply(lambda s: int(bool(_CURRENCY_RE.search(s))))
    feats["has_phone_or_code"] = s_texts.apply(
        lambda s: int(bool(_PHONE_OR_CODE_RE.search(s)))
    )
    feats["has_url"] = s_texts.apply(lambda s: int(bool(_URL_RE.search(s))))
    feats["non_ascii_count"] = s_texts.apply(lambda s: sum(ord(c) > 127 for c in s))

    if selected_cols is None:
        return feats[list(STRUCTURAL_FEATURE_CATALOG.keys())], []

    valid_cols: list[str] = []
    unknown_cols: list[str] = []
    seen: set[str] = set()
    for col in selected_cols:
        if col in seen:
            continue
        seen.add(col)
        if col in feats.columns:
            valid_cols.append(col)
        else:
            unknown_cols.append(col)

    return feats[valid_cols], unknown_cols


def analyze_encoding_artifacts(texts: pd.Series, y: np.ndarray) -> dict[str, Any]:
    """Audita símbolos monetarios reales y artefactos no-ASCII (mojibake) en train."""
    s_texts = texts.astype(str).tolist()
    spam_msgs = [m for m, label in zip(s_texts, y) if label == 1]
    ham_msgs = [m for m, label in zip(s_texts, y) if label == 0]

    def _summarize(msgs: list[str]) -> dict[str, Any]:
        non_ascii_msgs = sum(any(ord(c) > 127 for c in m) for m in msgs)
        char_counts = Counter(c for m in msgs for c in m if ord(c) > 127)
        seq_counts = Counter(
            seq for m in msgs for seq in set(_NON_ASCII_SEQ_RE.findall(m))
        )
        return {
            "messages_total": len(msgs),
            "messages_with_non_ascii": non_ascii_msgs,
            "non_ascii_msg_rate": round(non_ascii_msgs / max(len(msgs), 1), 4),
            "valid_currency_counts": {
                "$": sum("$" in m for m in msgs),
                "£": sum("£" in m for m in msgs),
                "€": sum("€" in m for m in msgs),
            },
            "top_non_ascii_chars": [
                {"char": ch, "codepoint": f"U+{ord(ch):04X}", "count": cnt}
                for ch, cnt in char_counts.most_common(6)
            ],
            "top_non_ascii_sequences_by_msg": [
                {"sequence": seq, "message_count": cnt}
                for seq, cnt in seq_counts.most_common(5)
            ],
        }

    return {
        "spam": _summarize(spam_msgs),
        "ham": _summarize(ham_msgs),
    }
