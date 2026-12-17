# AGENTS.md — Clasificación de SMS Spam

## Objetivo
Automatizar la etapa de selección de características (*Feature Selection*) sobre el dataset `data/jsons-spam.zip` (archivos JSON con claves `v1`: etiqueta `ham`/`spam` y `v2`: texto del mensaje) y evaluar su impacto frente al baseline manual del TP4 y al filtro determinista puro.

## Estructura
- `data/`: datos crudos (solo lectura, nunca modificar).
- `src/spam_selector/`: biblioteca Python compartida (`data.py` para carga determinista y split fijo, `features.py` con el catálogo oficial de features estructurales y diagnóstico de *encoding*, `selection.py` para cálculo determinista sobre `train`).
- `.agents/skills/spam-feature-selector/`: skill reutilizable (`SKILL.md`, `references/`, `templates/`, `scripts/`).
- `scripts/benchmark.py`: evaluación comparativa reproducible (holdout + 5-fold CV + ablación).
- `tests/`: pruebas automatizadas con `pytest` (determinismo, ausencia de *leakage*, contrato de salida).
- `outputs/sin_skill/`: salidas generadas sin utilizar la skill.
- `outputs/con_skill/`: salidas generadas utilizando la skill `spam-feature-selector`.

## Convenciones obligatorias
- Usar siempre `random_state=42` en cálculos estocásticos y `test_size=0.4` estratificado con `random_state=20` (`stratify=y`) para la partición `train/test`.
- **Nunca mirar ni usar el conjunto de `test` fuera de la evaluación final (`benchmark.py`).** Toda selección de características y diagnóstico estadístico debe calcularse únicamente sobre `train`.
- Deduplicar los mensajes por `v2` en orden determinista (ordenados por nombre base de archivo) antes de dividir en `train/test` para evitar *data leakage*.
- Todo número reportado en Markdown debe provenir de la salida real de un script Python del repositorio; nunca estimar ni inventar métricas.
- Guardar siempre la selección final en formato JSON con las claves `structural_features` y `approved_ngrams` (y, al usar la skill, incluir `excluded_structural_features` y `excluded_ngrams`).
- Usar los nombres del catálogo oficial definido en `src/spam_selector/features.py` (`STRUCTURAL_FEATURE_CATALOG`) para `structural_features`.
