# Reporte Técnico: Selección de Características para Clasificación de SMS Spam

## 1. Resumen del Dataset, Prevención de Leakage y Calidad de Datos

- **Mensajes crudos (`raw_messages`):** {{RAW_MESSAGES}}
- **Duplicados eliminados por `v2` (`duplicates_removed`):** {{DUPLICATES_REMOVED}}
- **Total de mensajes únicos (`total_unique_messages`):** {{TOTAL_UNIQUE_MESSAGES}}
- **Política de partición (sin *feature-selection leakage*):**
  - Conjunto de entrenamiento analizado (`train_messages`, 60%): {{TRAIN_MESSAGES}} (`spam`: {{TRAIN_SPAM_COUNT}}, `ham`: {{TRAIN_HAM_COUNT}}, `train_spam_ratio`: {{TRAIN_SPAM_RATIO}})
  - Conjunto de prueba reservado sin tocar (`test_messages_held_out`, 40%, `stratify=y`, `random_state=20`): {{TEST_MESSAGES_HELD_OUT}}
- **N-gramas candidatos en `train` (`total_candidate_ngrams`):** {{TOTAL_CANDIDATE_NGRAMS}}

### Diagnóstico de Duplicados, Desbalanceo y *Encoding*
1. **Prevención de *data leakage*:** Explicar tanto la deduplicación previa por `v2` como el cálculo estricto de Mutual Information y Chi-Cuadrado solo sobre `train`.
2. **Desbalanceo de clases:** Explicar por qué con `train_spam_ratio < 0.20` corresponde usar *split* estratificado (`stratify=y`) y evaluar con **F1-Score (Spam)**, **Recall (Spam)** y **Recall (Ham)** / tasa de falsos positivos en lugar de depender solo de *Accuracy*.
3. **Auditoría de *encoding* (`encoding_diagnostics`):** Reportar los conteos exactos de símbolos monetarios válidos (`$`, `£`, `€`) y de secuencias no-ASCII corruptas (p. ej. `тБ` en spam vs. ham) y su impacto en `non_ascii_count` y `has_currency`.

---

## 2. Auditoría de Features Estructurales (Mutual Information en `train`)

| Feature | Mutual Info | Media Spam (`mean_spam`) | Media Ham (`mean_ham`) | Decisión | Justificación |
| :--- | ---: | ---: | ---: | :--- | :--- |
| {{FEATURE_ROWS}} | | | | | |

**Resumen:** {{APPROVED_STRUCT_COUNT}} aprobadas / {{EXCLUDED_STRUCT_COUNT}} descartadas.

---

## 3. Auditoría Semántica de N-gramas (Top-{{TOP_K}} Chi-Cuadrado en `train`)

### 3.1 N-gramas Aprobados ({{APPROVED_NGRAM_COUNT}})

| Término | Chi² (`chi2_score`) | p-value | Tasa Spam (`spam_doc_rate`) | Tasa Ham (`ham_doc_rate`) | Criterio de aprobación |
| :--- | ---: | ---: | ---: | ---: | :--- |
| {{APPROVED_NGRAM_ROWS}} | | | | | |

### 3.2 N-gramas Excluidos ({{EXCLUDED_NGRAM_COUNT}})

| Término | Chi² (`chi2_score`) | Tasa Spam | Tasa Ham | Categoría / Motivo de exclusión |
| :--- | ---: | ---: | ---: | :--- |
| {{EXCLUDED_NGRAM_ROWS}} | | | | |

---

## 4. Recomendación de Pipeline en `scikit-learn`

1. **Separación de escalas (`ColumnTransformer` + `Pipeline`):** Explicar por qué conviene transformar texto (`TfidfVectorizer(ngram_range=(1, 2), vocabulary=approved_ngrams)`) y features estructurales por separado, escalando las numéricas (`MaxAbsScaler` o `StandardScaler(with_mean=False)`) dentro del `Pipeline` para modelos lineales (`LogisticRegression`, `LinearSVC`) y evitando distorsiones de escala en `MultinomialNB`.
2. **Evaluación recomendada:** Validación cruzada estratificada (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) sobre `train` y evaluación final única sobre el `test` retenido, monitoreando `F1-Score (Spam)`, `Recall (Spam)` y `Recall (Ham)`.
3. **Saneamiento en producción:** Recomendar normalización de *encoding* UTF-8 previa a la extracción de features para recuperar símbolos monetarios reales (`£`, `€`, `$`) sin depender de artefactos históricos del dataset.
