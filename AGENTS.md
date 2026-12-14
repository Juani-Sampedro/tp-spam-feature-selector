# AGENTS.md — Clasificación de SMS Spam

## Objetivo
Automatizar la etapa de selección de características (*Feature Selection*) sobre el dataset `data/jsons-spam.zip` (archivos JSON con claves `v1`: etiqueta `ham`/`spam` y `v2`: texto del mensaje) y evaluar su impacto frente al baseline manual del TP4.

## Estructura
- `data/`: datos crudos (solo lectura, nunca modificar).
- `.agents/skills/`: skills reutilizables del proyecto.
- `scripts/benchmark.py`: evaluación comparativa reproducible.
- `outputs/sin_skill/`: salidas generadas sin utilizar la skill.
- `outputs/con_skill/`: salidas generadas utilizando la skill `spam-feature-selector`.

## Convenciones obligatorias
- Usar siempre `random_state=42` en cálculos estocásticos y `random_state=20` con `test_size=0.4` estratificado en el benchmark.
- Deduplicar los mensajes por `v2` antes de dividir en *train/test* para evitar *data leakage*.
- Todo número reportado en Markdown debe provenir de la salida real de un script Python; nunca estimar ni inventar métricas.
- Guardar siempre la selección final en formato JSON con las claves `structural_features` y `approved_ngrams`.
