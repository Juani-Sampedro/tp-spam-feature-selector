---
name: spam-feature-selector
description: Usar para ejecutar selección de características determinista y auditoría semántica sobre datasets de mensajes SMS en formato JSON o ZIP (claves v1/v2), generando un JSON de features seleccionadas y un reporte técnico.
---

# Procedimiento: Selección de Características para Spam

Cuando el usuario solicite seleccionar características sobre un dataset de mensajes SMS (`.zip` o carpeta de `.json`):

1. **Ejecución determinista (no calcular a mano):**
   Ejecuta en terminal:
   `python .agents/skills/spam-feature-selector/scripts/select_features.py --input <ruta_datos> --top-k 40`
   Lee el JSON completo que imprime por consola. Nunca abras los archivos JSON individuales ni calcules estadísticas manualmente.

2. **Diagnóstico de calidad y desbalanceo:**
   Revisa `dataset_summary` y documenta:
   - Cantidad de duplicados eliminados y por qué hacerlo evita *data leakage*.
   - Proporción de spam (`spam_ratio`): si es menor al 20%, recomienda *split* estratificado y evaluar con **F1-Score y Recall** de la clase `spam`, no solo *Accuracy*.

3. **Auditoría de Features Estructurales:**
   - Aprueba las variables de `structural_features` con `mutual_info >= 0.01` y diferencia clara entre `mean_spam` y `mean_ham`.
   - Descarta las que tengan `mutual_info < 0.01`.
   - Si `non_ascii_count` tiene importancia alta, analiza si corresponde a errores de *encoding* del dataset y decide si excluirla para evitar sesgo en producción.

4. **Auditoría Semántica de N-gramas:**
   Revisa cada término en `top_ngrams_chi2` y clasifícalo en:
   - **Aprobado:** señales generalizables de spam/ham (ej. `free`, `claim`, `prize`, `txt`, `urgent`, `mobile`, `call`).
   - **Excluido por Overfitting / Temporalidad:** años específicos (ej. `2004`, `2005`), teléfonos concretos, códigos de sorteos puntuales o nombres propios.
   - **Excluido por Ruido:** tokens corruptos por *encoding* o sin valor semántico.

5. **Generación de entregables:**
   Crea exactamente estos dos archivos en `outputs/con_skill/`:
   - `outputs/con_skill/selected_features.json` con este esquema exacto:
     ```json
     {
       "structural_features": ["..."],
       "approved_ngrams": ["..."],
       "excluded_ngrams": [
         {"term": "...", "reason": "..."}
       ]
     }
     ```
   - `outputs/con_skill/feature_selection_report.md` con:
     1. Resumen del dataset (totales, duplicados y desbalanceo).
     2. Tabla de features estructurales (aprobadas vs. descartadas).
     3. Auditoría semántica de n-gramas (aprobados vs. excluidos con justificación).
     4. Recomendación de pipeline en `scikit-learn`.
