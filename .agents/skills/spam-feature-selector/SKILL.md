---
name: spam-feature-selector
description: Usar para ejecutar selección de características determinista (sin data leakage) y auditoría semántica sobre datasets de mensajes SMS en formato .zip o carpeta de .json (claves v1/v2), generando un JSON contractual de features seleccionadas, un reporte técnico completo y su validación automática. No usar para datasets tabulares genéricos ni para entrenar modelos finales.
---

# Procedimiento: Selección de Características para SMS Spam

Cuando el usuario solicite seleccionar características sobre un dataset de mensajes SMS (`.zip` o carpeta de `.json`), sigue estos pasos en orden exacto.

> **Directorio de salida:** Usa el directorio indicado por el usuario; si no especifica uno, guarda en `outputs/con_skill/`.
> **Referencia contractual:** Antes de auditar y generar archivos, lee `references/feature_contract.md` y `templates/report.md` dentro de la carpeta de esta skill.

## Paso 1 — Ejecución determinista sobre `train` (sin *data leakage*)

Ejecuta el script de esta skill (resuelve su ruta relativa a la carpeta donde está instalada la skill; en este repo es `.agents/skills/spam-feature-selector/scripts/select_features.py`):

```bash
python .agents/skills/spam-feature-selector/scripts/select_features.py \
  --input <ruta_datos> \
  --top-k 40 \
  --test-size 0.4 \
  --split-seed 20 \
  --random-state 42 \
  --save-json <output_dir>/deterministic_stats.json
```

Lee el JSON completo impreso por consola (y guardado en `deterministic_stats.json`).
**Reglas estrictas:**
- Nunca abras los archivos JSON crudos individuales ni calcules estadísticas a mano.
- Todos los conteos, ratios, Mutual Information y Chi-Cuadrado provienen exclusivamente del split `train` (`selection_scope = "train_only"`). Nunca mires `test`.

## Paso 2 — Lectura del contrato y plantilla (*progressive disclosure*)

Lee ambos archivos de apoyo dentro de la carpeta de esta skill:
1. `references/feature_contract.md` (catálogo oficial de nombres estructurales, esquema JSON y criterios de auditoría).
2. `templates/report.md` (plantilla obligatoria de 4 secciones para el reporte Markdown).

## Paso 3 — Diagnóstico de calidad, desbalanceo y *encoding*

Analiza `dataset_summary` y `encoding_diagnostics` del JSON del Paso 1:
- Documenta totales crudos, duplicados eliminados por `v2` (prevención de *leakage* por duplicados) y el tamaño del split `train` vs. `test` retenido (prevención de *feature-selection leakage*).
- Revisa `train_spam_ratio`: si es menor a `0.20`, recomienda *split* estratificado (`stratify=y`, nunca `stratified=True`) y evaluar con **F1-Score**, **Recall (Spam)** y **Recall (Ham)** / Falsos Positivos, no solo *Accuracy*.
- Revisa `encoding_diagnostics`: verifica si los símbolos de moneda válidos (`£`, `€`, `$`) están ausentes o corrompidos por mojibake (p. ej. `тБ` en spam) y documenta el hallazgo explícitamente.

## Paso 4 — Auditoría de Features Estructurales y N-gramas

Aplica las reglas de `references/feature_contract.md` sobre **todas** las features candidatas (sin omitir ninguna ni inventar nombres):
1. **Features estructurales (`structural_features` vs. `excluded_structural_features`):**
   - Usa únicamente los nombres exactos del catálogo (`char_len`, `word_count`, `digit_count`, `upper_ratio`, `exclamation_count`, `question_count`, `has_currency`, `has_phone_or_code`, `has_url`, `non_ascii_count`).
   - Descarta obligatoriamente toda feature con `mutual_info < 0.01` (`passes_mi_threshold == false`), explicando la causa (p. ej. `has_currency` afectada por mojibake de `£`).
   - **Regla de encoding para `non_ascii_count`:** Si `encoding_diagnostics` muestra que la señal no-ASCII en spam está dominada por secuencias corruptas/mojibake (una secuencia no-ASCII presente en ≥15% del spam de `train` con `£` válido = 0), **excluye `non_ascii_count`** en `excluded_structural_features` para evitar sesgo por *encoding* en producción.
   - Aprueba el resto de las features con `mutual_info >= 0.01` y contraste claro entre `mean_spam` y `mean_ham`.
2. **N-gramas (`approved_ngrams` vs. `excluded_ngrams`):**
   - Clasifica **cada uno** de los `top_k` términos de `top_ngrams_chi2` (sin inventar términos ni saltear ninguno) en aprobado o excluido (por *overfitting*/temporalidad, tarifas/cifras puntuales o ruido de *encoding*) con justificación concisa.

## Paso 5 — Generación de entregables

Genera los entregables en `<output_dir>/`:
1. Escribe `<output_dir>/selected_features.json` siguiendo el esquema exacto de `references/feature_contract.md` (`structural_features`, `excluded_structural_features`, `approved_ngrams`, `excluded_ngrams`).
2. Genera `<output_dir>/feature_selection_report.md` de forma determinista (evitando errores de escape en shell o tablas truncadas) ejecutando:

```bash
python .agents/skills/spam-feature-selector/scripts/render_report.py \
  --stats-json <output_dir>/deterministic_stats.json \
  --features-json <output_dir>/selected_features.json \
  --out-md <output_dir>/feature_selection_report.md
```

(El script rellena todas las secciones de `templates/report.md` combinando los números exactos del Paso 1 con tus decisiones y justificaciones de `selected_features.json`.)

## Paso 6 — Validación automática obligatoria (verificación antes de finalizar)

Antes de dar la tarea por terminada, ejecuta el validador determinista:

```bash
python .agents/skills/spam-feature-selector/scripts/validate_outputs.py \
  --features-json <output_dir>/selected_features.json \
  --report-md <output_dir>/feature_selection_report.md \
  --stats-json <output_dir>/deterministic_stats.json
```

Si el validador devuelve algún error, corrige los archivos generados y vuelve a ejecutarlo hasta obtener código de salida `0` (`PASS`).
