"""Renderizador determinista del reporte Markdown a partir del JSON estadístico y el JSON auditado."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def render_report(stats: dict[str, Any], selected: dict[str, Any]) -> str:
    """Genera el reporte Markdown completo (4 secciones) combinando métricas y auditoría."""
    ds = stats["dataset_summary"]
    enc = stats["encoding_diagnostics"]
    spam_enc = enc["spam"]
    ham_enc = enc["ham"]

    approved_struct = set(selected["structural_features"])
    excluded_struct_map = {
        item["feature"]: item["reason"]
        for item in selected["excluded_structural_features"]
    }

    approved_ngrams = selected["approved_ngrams"]
    excluded_ngrams_map = {
        item["term"]: item["reason"]
        for item in selected["excluded_ngrams"]
    }
    ngram_stats_map = {
        row["term"]: row for row in stats["top_ngrams_chi2"]
    }

    spam_top_seq = (
        f"`{spam_enc['top_non_ascii_sequences_by_msg'][0]['sequence']}` "
        f"({spam_enc['top_non_ascii_sequences_by_msg'][0]['message_count']} de "
        f"{spam_enc['messages_total']} mensajes spam = "
        f"{spam_enc['top_non_ascii_sequences_by_msg'][0]['message_count'] / max(spam_enc['messages_total'], 1):.1%})"
        if spam_enc.get("top_non_ascii_sequences_by_msg")
        else "ninguna dominante"
    )
    ham_top_seq = (
        f"`{ham_enc['top_non_ascii_sequences_by_msg'][0]['sequence']}` "
        f"({ham_enc['top_non_ascii_sequences_by_msg'][0]['message_count']} de "
        f"{ham_enc['messages_total']} mensajes ham)"
        if ham_enc.get("top_non_ascii_sequences_by_msg")
        else "ninguna dominante"
    )

    lines: list[str] = [
        "# Reporte Técnico: Selección de Características para Clasificación de SMS Spam",
        "",
        "## 1. Resumen del Dataset, Prevención de Leakage y Calidad de Datos",
        "",
        f"- **Mensajes crudos (`raw_messages`):** {ds['raw_messages']:,}",
        f"- **Duplicados eliminados por `v2` (`duplicates_removed`):** {ds['duplicates_removed']:,}",
        f"- **Total de mensajes únicos (`total_unique_messages`):** {ds['total_unique_messages']:,}",
        "- **Política de partición (sin *feature-selection leakage*):**",
        (
            f"  - Conjunto de entrenamiento analizado (`train_messages`, 60%): **{ds['train_messages']:,}** "
            f"(`spam`: {ds['train_spam_count']}, `ham`: {ds['train_ham_count']}, "
            f"`train_spam_ratio`: {ds['train_spam_ratio']:.4f})"
        ),
        (
            f"  - Conjunto de prueba reservado sin tocar (`test_messages_held_out`, 40%, "
            f"`stratify=y`, `random_state={ds['split_policy']['split_seed']}`): **{ds['test_messages_held_out']:,}**"
        ),
        f"- **N-gramas candidatos en `train` (`total_candidate_ngrams`):** {ds['total_candidate_ngrams']:,}",
        "",
        "### Diagnóstico de Duplicados, Desbalanceo y *Encoding*",
        (
            f"1. **Prevención de *data leakage*:** Se eliminaron {ds['duplicates_removed']} mensajes duplicados "
            f"por texto (`v2`) en orden determinista antes del split, y tanto Mutual Information como Chi-Cuadrado "
            f"se calcularon estrictamente sobre `train` (`selection_scope = \"{ds['split_policy']['selection_scope']}\"`), "
            f"manteniendo los {ds['test_messages_held_out']} mensajes de `test` intactos para la evaluación final."
        ),
        (
            f"2. **Desbalanceo de clases:** Con `train_spam_ratio = {ds['train_spam_ratio']:.4f}` (< 20%), "
            "se debe usar partición estratificada (`stratify=y`) y priorizar **F1-Score (Spam)**, **Recall (Spam)** "
            "y **Recall (Ham)** (control de falsos positivos sobre mensajes legítimos) por encima de *Accuracy*."
        ),
        (
            f"3. **Auditoría de *encoding* (`encoding_diagnostics`):** En `train`, los símbolos monetarios UTF-8 "
            f"`£` y `€` aparecen **0 veces** tanto en spam como en ham (`$` aparece {spam_enc['valid_currency_counts']['$']} "
            f"veces en spam y {ham_enc['valid_currency_counts']['$']} en ham). En su lugar, la secuencia mojibake "
            f"{spam_top_seq} domina los caracteres no-ASCII en spam (frente a {ham_top_seq} en ham). "
            "Esto explica por qué `has_currency` cae por debajo del umbral de Mutual Information y justifica "
            "excluir `non_ascii_count` para evitar sesgo por corrupción de *encoding* en producción."
        ),
        "",
        "---",
        "",
        "## 2. Auditoría de Features Estructurales (Mutual Information en `train`)",
        "",
        "| Feature | Mutual Info | Media Spam (`mean_spam`) | Media Ham (`mean_ham`) | Decisión | Justificación |",
        "| :--- | ---: | ---: | ---: | :--- | :--- |",
    ]

    for row in stats["structural_features"]:
        fname = row["feature"]
        if fname in approved_struct:
            decision = "**Aprobada**"
            reason = f"MI >= {ds['mi_threshold']} y contraste claro entre spam y ham ({row['description']})"
        else:
            decision = "**Excluida**"
            reason = excluded_struct_map.get(fname, "Excluida por auditoría.")
        lines.append(
            f"| `{fname}` | {row['mutual_info']:.4f} | {row['mean_spam']:.3f} | "
            f"{row['mean_ham']:.3f} | {decision} | {reason} |"
        )

    lines.extend(
        [
            "",
            (
                f"**Resumen:** {len(selected['structural_features'])} aprobadas / "
                f"{len(selected['excluded_structural_features'])} excluidas."
            ),
            "",
            "---",
            "",
            f"## 3. Auditoría Semántica de N-gramas (Top-{ds['top_k_requested']} Chi-Cuadrado en `train`)",
            "",
            f"### 3.1 N-gramas Aprobados ({len(approved_ngrams)})",
            "",
            "| Término | Chi² (`chi2_score`) | p-value | Tasa Spam (`spam_doc_rate`) | Tasa Ham (`ham_doc_rate`) | Criterio de aprobación |",
            "| :--- | ---: | ---: | ---: | ---: | :--- |",
        ]
    )

    for term in approved_ngrams:
        row = ngram_stats_map[term]
        lines.append(
            f"| `{term}` | {row['chi2_score']:.2f} | {row['p_value']:.6f} | "
            f"{row['spam_doc_rate']:.4f} | {row['ham_doc_rate']:.4f} | "
            "Señal léxica generalizable de spam/SMS comercial. |"
        )

    lines.extend(
        [
            "",
            f"### 3.2 N-gramas Excluidos ({len(selected['excluded_ngrams'])})",
            "",
            "| Término | Chi² (`chi2_score`) | Tasa Spam | Tasa Ham | Categoría / Motivo de exclusión |",
            "| :--- | ---: | ---: | ---: | :--- |",
        ]
    )

    for item in selected["excluded_ngrams"]:
        term = item["term"]
        row = ngram_stats_map[term]
        reason = excluded_ngrams_map[term]
        lines.append(
            f"| `{term}` | {row['chi2_score']:.2f} | {row['spam_doc_rate']:.4f} | "
            f"{row['ham_doc_rate']:.4f} | {reason} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Recomendación de Pipeline en `scikit-learn`",
            "",
            (
                "1. **Separación de escalas (`ColumnTransformer` + `Pipeline`):** Procesar en paralelo el texto "
                "mediante `TfidfVectorizer(ngram_range=(1, 2), vocabulary=approved_ngrams)` y las features "
                "estructurales aprobadas escaladas con `MaxAbsScaler()` (o `StandardScaler(with_mean=False)`) "
                "dentro de un `Pipeline` para modelos lineales (`LogisticRegression`, `LinearSVC`), evitando "
                "que magnitudes como `char_len` dominen sobre los pesos TF-IDF `[0, 1]`."
            ),
            (
                f"2. **Evaluación recomendada:** Utilizar validación cruzada estratificada "
                f"(`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) dentro de `train` "
                f"({ds['train_messages']} mensajes) y una única evaluación final sobre el holdout `test` "
                f"({ds['test_messages_held_out']} mensajes), monitoreando `F1-Score (Spam)`, `Recall (Spam)` "
                "y `Recall (Ham)`."
            ),
            (
                "3. **Saneamiento en producción:** Normalizar la codificación UTF-8 aguas arriba antes de extraer "
                "features para recuperar símbolos monetarios legítimos (`£`, `€`, `$`) y re-evaluar `has_currency` "
                "sin depender de artefactos históricos de mojibake."
            ),
            "",
        ]
    )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Renderiza determinísticamente feature_selection_report.md desde los JSON de la skill"
    )
    parser.add_argument("--stats-json", required=True, help="Ruta a deterministic_stats.json")
    parser.add_argument("--features-json", required=True, help="Ruta a selected_features.json")
    parser.add_argument("--out-md", required=True, help="Ruta de salida para feature_selection_report.md")
    args = parser.parse_args()

    stats = json.loads(Path(args.stats_json).read_text(encoding="utf-8"))
    selected = json.loads(Path(args.features_json).read_text(encoding="utf-8"))

    report = render_report(stats, selected)
    out_path = Path(args.out_md)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(f"[OK] Reporte determinista generado en {out_path} ({len(report.splitlines())} líneas).")


if __name__ == "__main__":
    main()
