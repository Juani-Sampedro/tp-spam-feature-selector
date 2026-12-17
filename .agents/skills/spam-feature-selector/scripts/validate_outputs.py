"""Validador determinista de contrato para los entregables de spam-feature-selector."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any


def _ensure_src_on_path() -> None:
    script_path = Path(__file__).resolve()
    for parent in script_path.parents:
        candidate = parent / "src"
        if (candidate / "spam_selector").is_dir():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            return


_ensure_src_on_path()

from spam_selector.features import STRUCTURAL_FEATURE_CATALOG  # noqa: E402


def _number_variants(value: int) -> list[str]:
    return [
        str(value),
        f"{value:,}",
        f"{value:,}".replace(",", "."),
    ]


def validate_outputs(
    features_json_path: Path,
    report_md_path: Path,
    stats_json_path: Path | None = None,
) -> tuple[list[str], list[str]]:
    """Valida JSON de features y reporte Markdown contra el contrato de la skill.

    Devuelve (errores, advertencias).
    """
    errors: list[str] = []
    warnings: list[str] = []

    stats: dict[str, Any] | None = None
    if stats_json_path is not None:
        if not stats_json_path.is_file():
            errors.append(f"No existe el archivo --stats-json: {stats_json_path}")
        else:
            try:
                stats = json.loads(stats_json_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                errors.append(f"JSON inválido en --stats-json ({stats_json_path}): {exc}")

    # 1. Validar selected_features.json
    if not features_json_path.is_file():
        errors.append(f"No existe el archivo JSON de features: {features_json_path}")
        selected = None
    else:
        try:
            selected = json.loads(features_json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"JSON inválido en {features_json_path}: {exc}")
            selected = None

    if isinstance(selected, dict):
        required_keys = [
            "structural_features",
            "excluded_structural_features",
            "approved_ngrams",
            "excluded_ngrams",
        ]
        for key in required_keys:
            if key not in selected:
                errors.append(f"Falta la clave obligatoria '{key}' en {features_json_path}.")

        approved_struct = selected.get("structural_features", [])
        excluded_struct_raw = selected.get("excluded_structural_features", [])
        approved_ngrams = selected.get("approved_ngrams", [])
        excluded_ngrams_raw = selected.get("excluded_ngrams", [])

        if not isinstance(approved_struct, list) or not all(isinstance(x, str) for x in approved_struct):
            errors.append("'structural_features' debe ser una lista de strings.")
            approved_struct = []
        if not isinstance(approved_ngrams, list) or not all(isinstance(x, str) for x in approved_ngrams):
            errors.append("'approved_ngrams' debe ser una lista de strings.")
            approved_ngrams = []
        if not isinstance(excluded_struct_raw, list):
            errors.append("'excluded_structural_features' debe ser una lista de objetos {feature, reason}.")
            excluded_struct_raw = []
        if not isinstance(excluded_ngrams_raw, list):
            errors.append("'excluded_ngrams' debe ser una lista de objetos {term, reason}.")
            excluded_ngrams_raw = []

        # Duplicados y catálogo de estructurales
        if len(approved_struct) != len(set(approved_struct)):
            errors.append("Hay features duplicadas dentro de 'structural_features'.")

        unknown_struct = [f for f in approved_struct if f not in STRUCTURAL_FEATURE_CATALOG]
        if unknown_struct:
            errors.append(
                f"Features estructurales fuera del catálogo oficial: {unknown_struct}."
            )

        excluded_struct_names: list[str] = []
        for idx, item in enumerate(excluded_struct_raw):
            if not isinstance(item, dict) or not item.get("feature") or not str(item.get("reason", "")).strip():
                errors.append(
                    f"Elemento #{idx} de 'excluded_structural_features' debe tener 'feature' y 'reason' no vacíos."
                )
                continue
            fname = str(item["feature"])
            if fname not in STRUCTURAL_FEATURE_CATALOG:
                errors.append(
                    f"Feature excluida fuera del catálogo oficial: '{fname}'."
                )
            excluded_struct_names.append(fname)

        if len(excluded_struct_names) != len(set(excluded_struct_names)):
            errors.append("Hay features duplicadas dentro de 'excluded_structural_features'.")

        struct_overlap = set(approved_struct) & set(excluded_struct_names)
        if struct_overlap:
            errors.append(
                f"Features presentes a la vez en aprobadas y excluidas: {sorted(struct_overlap)}."
            )

        # Verificar cobertura total del catálogo estructural
        expected_struct = set(STRUCTURAL_FEATURE_CATALOG.keys())
        covered_struct = set(approved_struct) | set(excluded_struct_names)
        missing_struct = sorted(expected_struct - covered_struct)
        if missing_struct:
            errors.append(
                f"Faltan auditar features estructurales del catálogo: {missing_struct}."
            )

        # N-gramas: duplicados y estructura
        if len(approved_ngrams) != len(set(approved_ngrams)):
            errors.append("Hay n-gramas duplicados dentro de 'approved_ngrams'.")
        if not approved_ngrams:
            errors.append("'approved_ngrams' no puede estar vacío.")

        excluded_ngram_terms: list[str] = []
        for idx, item in enumerate(excluded_ngrams_raw):
            if not isinstance(item, dict) or not item.get("term") or not str(item.get("reason", "")).strip():
                errors.append(
                    f"Elemento #{idx} de 'excluded_ngrams' debe tener 'term' y 'reason' no vacíos."
                )
                continue
            excluded_ngram_terms.append(str(item["term"]))

        if len(excluded_ngram_terms) != len(set(excluded_ngram_terms)):
            errors.append("Hay términos duplicados dentro de 'excluded_ngrams'.")

        ngram_overlap = set(approved_ngrams) & set(excluded_ngram_terms)
        if ngram_overlap:
            errors.append(
                f"N-gramas presentes a la vez en aprobados y excluidos: {sorted(ngram_overlap)}."
            )

        # Cruce anti-alucinación contra deterministic_stats.json
        if stats is not None:
            mi_threshold = float(stats.get("dataset_summary", {}).get("mi_threshold", 0.01))
            mi_by_feat = {
                row["feature"]: float(row["mutual_info"])
                for row in stats.get("structural_features", [])
            }
            for feat in approved_struct:
                if feat in mi_by_feat and mi_by_feat[feat] < mi_threshold:
                    errors.append(
                        f"La feature '{feat}' tiene mutual_info={mi_by_feat[feat]} < {mi_threshold} y debe ir en 'excluded_structural_features'."
                    )

            # Regla de encoding para non_ascii_count
            spam_diag = stats.get("encoding_diagnostics", {}).get("spam", {})
            spam_total = max(int(spam_diag.get("messages_total", 0)), 1)
            gbp_count = int(spam_diag.get("valid_currency_counts", {}).get("£", 0))
            top_seqs = spam_diag.get("top_non_ascii_sequences_by_msg", [])
            top_seq_rate = (
                int(top_seqs[0]["message_count"]) / spam_total if top_seqs else 0.0
            )
            if top_seq_rate >= 0.15 and gbp_count == 0 and "non_ascii_count" in approved_struct:
                errors.append(
                    f"encoding_diagnostics detectó mojibake dominante en spam "
                    f"('{top_seqs[0]['sequence']}' en {top_seq_rate:.1%} del spam con £ válido=0), "
                    f"pero 'non_ascii_count' fue aprobada en lugar de excluida."
                )

            candidate_terms = {
                str(row["term"]) for row in stats.get("top_ngrams_chi2", [])
            }
            classified_terms = set(approved_ngrams) | set(excluded_ngram_terms)
            hallucinated = sorted(classified_terms - candidate_terms)
            omitted = sorted(candidate_terms - classified_terms)
            if hallucinated:
                errors.append(
                    f"N-gramas que NO provienen de top_ngrams_chi2 (posible alucinación): {hallucinated}."
                )
            if omitted:
                errors.append(
                    f"N-gramas de top_ngrams_chi2 sin clasificar (faltan en aprobados o excluidos): {omitted}."
                )

            # Aviso si quedaron tokens con caracteres no-ASCII corruptos en approved_ngrams
            corrupt_approved = [
                t for t in approved_ngrams if any(ord(c) > 127 for c in t)
            ]
            if corrupt_approved:
                errors.append(
                    f"Hay tokens no-ASCII/mojibake en 'approved_ngrams': {corrupt_approved}."
                )
    elif selected is not None:
        errors.append(f"La raíz de {features_json_path} debe ser un objeto JSON.")

    # 2. Validar feature_selection_report.md
    if not report_md_path.is_file():
        errors.append(f"No existe el reporte Markdown: {report_md_path}")
    else:
        report_text = report_md_path.read_text(encoding="utf-8")
        if not report_text.strip():
            errors.append("El reporte Markdown está vacío.")

        required_sections = [
            (r"^##\s+1\.", "Sección '## 1.' (Resumen del dataset)"),
            (r"^##\s+2\.", "Sección '## 2.' (Auditoría de features estructurales)"),
            (r"^##\s+3\.", "Sección '## 3.' (Auditoría semántica de n-gramas)"),
            (r"^##\s+4\.", "Sección '## 4.' (Recomendación de pipeline en scikit-learn)"),
        ]
        for pattern, label in required_sections:
            if not re.search(pattern, report_text, flags=re.MULTILINE):
                errors.append(f"Falta la sección obligatoria en el reporte: {label}.")

        if "{{" in report_text or "}}" in report_text:
            errors.append("El reporte Markdown todavía contiene placeholders sin completar ('{{...}}').")

        if "stratified=True" in report_text:
            errors.append("El reporte menciona 'stratified=True' (en scikit-learn el parámetro correcto es 'stratify=y').")

        # Detectar caracteres de control inesperados en el Markdown
        control_chars = sorted(
            {repr(ch) for ch in report_text if ord(ch) < 32 and ch not in ("\n", "\r")}
        )
        if control_chars:
            errors.append(
                f"El reporte Markdown contiene caracteres de control inesperados (posible corrupción de escape en shell): {control_chars}."
            )

        if not re.search(r"(ColumnTransformer|Pipeline)", report_text):
            warnings.append(
                "La sección 4 debería mencionar explícitamente ColumnTransformer o Pipeline de scikit-learn."
            )

        if stats is not None:
            ds = stats.get("dataset_summary", {})
            for key in ("raw_messages", "duplicates_removed", "train_messages"):
                val = ds.get(key)
                if val is not None and not any(v in report_text for v in _number_variants(int(val))):
                    errors.append(
                        f"El reporte no incluye el valor determinista '{key}={val}' del script."
                    )

        # Verificar que el reporte incluya todas las features estructurales y n-gramas auditados (sin tablas abreviadas a 1 fila)
        if isinstance(selected, dict):
            all_struct = list(selected.get("structural_features", [])) + [
                str(item.get("feature", ""))
                for item in selected.get("excluded_structural_features", [])
                if isinstance(item, dict) and item.get("feature")
            ]
            missing_struct_in_md = [f for f in all_struct if f not in report_text]
            if missing_struct_in_md:
                errors.append(
                    f"Faltan features estructurales en las tablas del reporte Markdown: {missing_struct_in_md}."
                )

            all_ngrams = list(selected.get("approved_ngrams", [])) + [
                str(item.get("term", ""))
                for item in selected.get("excluded_ngrams", [])
                if isinstance(item, dict) and item.get("term")
            ]
            missing_ngrams_in_md = [
                t for t in all_ngrams if f"`{t}`" not in report_text and f"| {t} |" not in report_text
            ]
            if missing_ngrams_in_md:
                errors.append(
                    f"Faltan {len(missing_ngrams_in_md)} n-gramas en las tablas del reporte Markdown (ej.: {missing_ngrams_in_md[:5]})."
                )

    return errors, warnings


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Valida los archivos generados por la skill spam-feature-selector"
    )
    parser.add_argument("--features-json", required=True, help="Ruta a selected_features.json")
    parser.add_argument("--report-md", required=True, help="Ruta a feature_selection_report.md")
    parser.add_argument(
        "--stats-json",
        default=None,
        help="Ruta opcional a deterministic_stats.json para validación anti-alucinación",
    )
    args = parser.parse_args()

    errors, warnings = validate_outputs(
        features_json_path=Path(args.features_json),
        report_md_path=Path(args.report_md),
        stats_json_path=Path(args.stats_json) if args.stats_json else None,
    )

    for w in warnings:
        print(f"[WARN] {w}")

    if errors:
        print(f"[FAIL] Se encontraron {len(errors)} errores de contrato:")
        for err in errors:
            print(f"  - {err}")
        sys.exit(1)

    print("[PASS] Contrato JSON, auditoría y reporte Markdown validados correctamente.")


if __name__ == "__main__":
    main()
