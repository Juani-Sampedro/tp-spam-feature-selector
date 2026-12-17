"""Pruebas de ausencia de data leakage en selección y validación de contrato."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from spam_selector.selection import run_deterministic_selection

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ZIP = REPO_ROOT / "data" / "jsons-spam.zip"
VALIDATOR_PATH = (
    REPO_ROOT
    / ".agents"
    / "skills"
    / "spam-feature-selector"
    / "scripts"
    / "validate_outputs.py"
)
RENDERER_PATH = (
    REPO_ROOT
    / ".agents"
    / "skills"
    / "spam-feature-selector"
    / "scripts"
    / "render_report.py"
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def _load_validator():
    return _load_module("validate_outputs", VALIDATOR_PATH)


def _load_renderer():
    return _load_module("render_report", RENDERER_PATH)


def test_deterministic_selection_is_train_only() -> None:
    """Verifica que select_features solo usa train y reporta test retenido."""
    res = run_deterministic_selection(
        input_path=str(DATA_ZIP),
        top_k=40,
        test_size=0.4,
        split_seed=20,
        random_state=42,
    )
    ds = res["dataset_summary"]
    assert ds["split_policy"]["selection_scope"] == "train_only"
    assert ds["train_messages"] == 3101
    assert ds["test_messages_held_out"] == 2068
    assert ds["train_messages"] + ds["test_messages_held_out"] == ds["total_unique_messages"]
    assert len(res["structural_features"]) == 10
    assert len(res["top_ngrams_chi2"]) == 40


def test_selection_is_invariant_to_test_split_mutations(tmp_path: Path) -> None:
    """Si alteramos textos/etiquetas del 40% de test, la selección sobre train no cambia."""
    from spam_selector.data import load_dataset, split_dataset

    base_dir = tmp_path / "base"
    mutated_dir = tmp_path / "mutated"
    base_dir.mkdir()
    mutated_dir.mkdir()

    # Construir un dataset sintético reproducible de 100 mensajes
    records = []
    for i in range(100):
        is_spam = i < 20
        msg = (
            f"FREE prize claim urgent txt mobile call 0800123{i:03d}!!"
            if is_spam
            else f"Hi friend let us meet for coffee tomorrow around noon {i}"
        )
        records.append({"v1": "spam" if is_spam else "ham", "v2": msg})
        (base_dir / f"{i:03d}.json").write_text(json.dumps(records[-1]), encoding="utf-8")

    df, _ = load_dataset(str(base_dir))
    _, test_df = split_dataset(df, test_size=0.4, random_state=20)
    test_texts = set(test_df["v2"])

    for i, rec in enumerate(records):
        if rec["v2"] in test_texts:
            # Invertir texto y etiqueta en test (manteniendo misma proporción estratificada al invertir ambos o inyectando texto único)
            mutated = {"v1": rec["v1"], "v2": f"MUTATED_LEAK_TOKEN_{i} " + rec["v2"]}
        else:
            mutated = rec
        (mutated_dir / f"{i:03d}.json").write_text(json.dumps(mutated), encoding="utf-8")

    res_base = run_deterministic_selection(str(base_dir), top_k=10, test_size=0.4, split_seed=20)
    res_mut = run_deterministic_selection(str(mutated_dir), top_k=10, test_size=0.4, split_seed=20)

    assert res_base["structural_features"] == res_mut["structural_features"]
    assert res_base["top_ngrams_chi2"] == res_mut["top_ngrams_chi2"]
    assert all("mutated_leak_token" not in r["term"] for r in res_mut["top_ngrams_chi2"])


def _make_valid_fixtures(tmp_path: Path) -> tuple[Path, Path, Path]:
    stats = run_deterministic_selection(str(DATA_ZIP), top_k=10)
    stats_path = tmp_path / "deterministic_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    approved_struct = [
        r["feature"]
        for r in stats["structural_features"]
        if r["passes_mi_threshold"] and r["feature"] != "non_ascii_count"
    ]
    excluded_struct = [
        {"feature": r["feature"], "reason": "Excluida por MI < 0.01 o sesgo de encoding (mojibake)."}
        for r in stats["structural_features"]
        if r["feature"] not in approved_struct
    ]

    approved_ngrams = [
        r["term"]
        for r in stats["top_ngrams_chi2"]
        if not any(ord(c) > 127 for c in r["term"]) and not r["term"].isdigit()
    ]
    excluded_ngrams = [
        {"term": r["term"], "reason": "Ruido de encoding o cifra puntual."}
        for r in stats["top_ngrams_chi2"]
        if r["term"] not in approved_ngrams
    ]

    selected_payload = {
        "structural_features": approved_struct,
        "excluded_structural_features": excluded_struct,
        "approved_ngrams": approved_ngrams,
        "excluded_ngrams": excluded_ngrams,
    }
    features_path = tmp_path / "selected_features.json"
    features_path.write_text(
        json.dumps(selected_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    renderer = _load_renderer()
    report_path = tmp_path / "feature_selection_report.md"
    report_path.write_text(renderer.render_report(stats, selected_payload), encoding="utf-8")
    return features_path, report_path, stats_path


def test_validator_passes_valid_outputs(tmp_path: Path) -> None:
    validator = _load_validator()
    features_path, report_path, stats_path = _make_valid_fixtures(tmp_path)
    errors, _ = validator.validate_outputs(features_path, report_path, stats_path)
    assert errors == []


def test_validator_catches_shell_control_chars_and_abbreviated_tables(tmp_path: Path) -> None:
    """Verifica detección de caracteres de control y tablas incompletas en el reporte."""
    validator = _load_validator()
    features_path, report_path, stats_path = _make_valid_fixtures(tmp_path)

    report_path.write_text(
        "\n".join(
            [
                "## 1. Resumen",
                "5572 crudos, 403 duplicados, \train 3101 mensajes.",
                "## 2. Estructurales",
                "| digit_count | 0.2879 |",
                "## 3. N-gramas",
                "| \txt | 94.85 |",
                "## 4. Pipeline",
                "Usar ColumnTransformer y Pipeline.",
            ]
        ),
        encoding="utf-8",
    )

    errors, _ = validator.validate_outputs(features_path, report_path, stats_path)
    joined = "\n".join(errors)
    assert "caracteres de control" in joined
    assert "Faltan features estructurales" in joined
    assert "n-gramas en las tablas" in joined


def test_repo_con_skill_outputs_pass_contract() -> None:
    """Verifica que los entregables versionados en outputs/con_skill/ cumplan el contrato."""
    validator = _load_validator()
    con_dir = REPO_ROOT / "outputs" / "con_skill"
    errors, warnings = validator.validate_outputs(
        features_json_path=con_dir / "selected_features.json",
        report_md_path=con_dir / "feature_selection_report.md",
        stats_json_path=con_dir / "deterministic_stats.json",
    )
    assert errors == []
    assert warnings == []


def test_validator_catches_truncated_report_and_mojibake_approval(tmp_path: Path) -> None:
    """Verifica detección de reporte truncado, mojibake aprobado y tokens alucinados."""
    validator = _load_validator()
    features_path, report_path, stats_path = _make_valid_fixtures(tmp_path)

    # Simular aprobación indebida de non_ascii_count + término alucinado
    data = json.loads(features_path.read_text(encoding="utf-8"))
    data["structural_features"].append("non_ascii_count")
    data["excluded_structural_features"] = [
        item for item in data["excluded_structural_features"] if item["feature"] != "non_ascii_count"
    ]
    data["approved_ngrams"].append("invented_hallucinated_token")
    features_path.write_text(json.dumps(data), encoding="utf-8")

    # Simular reporte truncado (sin secciones 3 y 4) + error stratified=True
    report_path.write_text(
        "## 1. Resumen\n5572 crudos, 403 duplicados, 3101 train, stratified=True.\n## 2. Estructurales\n",
        encoding="utf-8",
    )

    errors, _ = validator.validate_outputs(features_path, report_path, stats_path)
    joined = "\n".join(errors)
    assert "non_ascii_count" in joined
    assert "invented_hallucinated_token" in joined
    assert "## 3." in joined
    assert "## 4." in joined
    assert "stratified=True" in joined
