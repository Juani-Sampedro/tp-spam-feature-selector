# Reporte Técnico: Selección de Características para Clasificación de SMS Spam

## 1. Resumen del Dataset, Prevención de Leakage y Calidad de Datos

- **Mensajes crudos (`raw_messages`):** 5,572
- **Duplicados eliminados por `v2` (`duplicates_removed`):** 403
- **Total de mensajes únicos (`total_unique_messages`):** 5,169
- **Política de partición (sin *feature-selection leakage*):**
  - Conjunto de entrenamiento analizado (`train_messages`, 60%): **3,101** (`spam`: 392, `ham`: 2709, `train_spam_ratio`: 0.1264)
  - Conjunto de prueba reservado sin tocar (`test_messages_held_out`, 40%, `stratify=y`, `random_state=20`): **2,068**
- **N-gramas candidatos en `train` (`total_candidate_ngrams`):** 1,151

### Diagnóstico de Duplicados, Desbalanceo y *Encoding*
1. **Prevención de *data leakage*:** Se eliminaron 403 mensajes duplicados por texto (`v2`) en orden determinista antes del split, y tanto Mutual Information como Chi-Cuadrado se calcularon estrictamente sobre `train` (`selection_scope = "train_only"`), manteniendo los 2068 mensajes de `test` intactos para la evaluación final.
2. **Desbalanceo de clases:** Con `train_spam_ratio = 0.1264` (< 20%), se debe usar partición estratificada (`stratify=y`) y priorizar **F1-Score (Spam)**, **Recall (Spam)** y **Recall (Ham)** (control de falsos positivos sobre mensajes legítimos) por encima de *Accuracy*.
3. **Auditoría de *encoding* (`encoding_diagnostics`):** En `train`, los símbolos monetarios UTF-8 `£` y `€` aparecen **0 veces** tanto en spam como en ham (`$` aparece 2 veces en spam y 8 en ham). En su lugar, la secuencia mojibake `тБ` (126 de 392 mensajes spam = 32.1%) domina los caracteres no-ASCII en spam (frente a `╠¤` (28 de 2709 mensajes ham) en ham). Esto explica por qué `has_currency` cae por debajo del umbral de Mutual Information y justifica excluir `non_ascii_count` para evitar sesgo por corrupción de *encoding* en producción.

---

## 2. Auditoría de Features Estructurales (Mutual Information en `train`)

| Feature | Mutual Info | Media Spam (`mean_spam`) | Media Ham (`mean_ham`) | Decisión | Justificación |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `digit_count` | 0.2879 | 15.737 | 0.303 | **Aprobada** | MI >= 0.01 y contraste claro entre spam y ham (Cantidad total de dígitos numéricos (0-9).) |
| `has_phone_or_code` | 0.2425 | 0.760 | 0.001 | **Aprobada** | MI >= 0.01 y contraste claro entre spam y ham (Presencia de secuencias de 5 o más dígitos (teléfonos o shortcodes).) |
| `upper_ratio` | 0.1457 | 0.114 | 0.058 | **Aprobada** | MI >= 0.01 y contraste claro entre spam y ham (Proporción de letras en mayúscula respecto al largo del mensaje.) |
| `char_len` | 0.1446 | 139.015 | 69.861 | **Aprobada** | MI >= 0.01 y contraste claro entre spam y ham (Longitud total del mensaje en caracteres.) |
| `word_count` | 0.1079 | 23.788 | 13.987 | **Aprobada** | MI >= 0.01 y contraste claro entre spam y ham (Cantidad de palabras separadas por espacios.) |
| `non_ascii_count` | 0.0539 | 0.855 | 0.121 | **Excluida** | Captura corrupción de encoding (mojibake тБ en lugar de £) propia del dataset histórico; generaría sesgo en producción a pesar de superar el umbral de MI. |
| `exclamation_count` | 0.0433 | 0.704 | 0.181 | **Aprobada** | MI >= 0.01 y contraste claro entre spam y ham (Cantidad de signos de exclamación (!).) |
| `has_url` | 0.0419 | 0.186 | 0.002 | **Aprobada** | MI >= 0.01 y contraste claro entre spam y ham (Presencia de URLs o referencias web (http, https, www., .com, .co.uk, .net).) |
| `question_count` | 0.0050 | 0.242 | 0.301 | **Excluida** | Mutual Information menor a 0.01 (0.0050) y frecuencia superior en mensajes ham (0.301 vs 0.242). |
| `has_currency` | 0.0024 | 0.005 | 0.003 | **Excluida** | Mutual Information menor a 0.01 (0.0024) porque los símbolos de moneda como £ están corrompidos como тБ en los datos históricos. |

**Resumen:** 7 aprobadas / 3 excluidas.

---

## 3. Auditoría Semántica de N-gramas (Top-40 Chi-Cuadrado en `train`)

### 3.1 N-gramas Aprobados (33)

| Término | Chi² (`chi2_score`) | p-value | Tasa Spam (`spam_doc_rate`) | Tasa Ham (`ham_doc_rate`) | Criterio de aprobación |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `txt` | 94.85 | 0.000000 | 0.1913 | 0.0030 | Señal léxica generalizable de spam/SMS comercial. |
| `www` | 84.79 | 0.000000 | 0.1327 | 0.0004 | Señal léxica generalizable de spam/SMS comercial. |
| `prize` | 82.95 | 0.000000 | 0.1276 | 0.0000 | Señal léxica generalizable de spam/SMS comercial. |
| `claim` | 79.67 | 0.000000 | 0.1327 | 0.0000 | Señal léxica generalizable de spam/SMS comercial. |
| `free` | 75.08 | 0.000000 | 0.2168 | 0.0122 | Señal léxica generalizable de spam/SMS comercial. |
| `mobile` | 74.40 | 0.000000 | 0.1556 | 0.0033 | Señal léxica generalizable de spam/SMS comercial. |
| `uk` | 63.16 | 0.000000 | 0.0842 | 0.0004 | Señal léxica generalizable de spam/SMS comercial. |
| `stop` | 61.96 | 0.000000 | 0.1531 | 0.0070 | Señal léxica generalizable de spam/SMS comercial. |
| `service` | 60.10 | 0.000000 | 0.0791 | 0.0004 | Señal léxica generalizable de spam/SMS comercial. |
| `text` | 53.66 | 0.000000 | 0.1505 | 0.0100 | Señal léxica generalizable de spam/SMS comercial. |
| `urgent` | 50.60 | 0.000000 | 0.1020 | 0.0011 | Señal léxica generalizable de spam/SMS comercial. |
| `nokia` | 46.88 | 0.000000 | 0.0587 | 0.0004 | Señal léxica generalizable de spam/SMS comercial. |
| `com` | 45.91 | 0.000000 | 0.0791 | 0.0018 | Señal léxica generalizable de spam/SMS comercial. |
| `reply` | 44.21 | 0.000000 | 0.1173 | 0.0070 | Señal léxica generalizable de spam/SMS comercial. |
| `tone` | 40.89 | 0.000000 | 0.0434 | 0.0000 | Señal léxica generalizable de spam/SMS comercial. |
| `guaranteed` | 40.19 | 0.000000 | 0.0689 | 0.0000 | Señal léxica generalizable de spam/SMS comercial. |
| `landline` | 39.93 | 0.000000 | 0.0561 | 0.0004 | Señal léxica generalizable de spam/SMS comercial. |
| `cash` | 39.03 | 0.000000 | 0.0893 | 0.0030 | Señal léxica generalizable de spam/SMS comercial. |
| `win` | 38.75 | 0.000000 | 0.0740 | 0.0007 | Señal léxica generalizable de spam/SMS comercial. |
| `ringtone` | 38.49 | 0.000000 | 0.0332 | 0.0000 | Señal léxica generalizable de spam/SMS comercial. |
| `awarded` | 38.37 | 0.000000 | 0.0587 | 0.0000 | Señal léxica generalizable de spam/SMS comercial. |
| `video` | 35.34 | 0.000000 | 0.0485 | 0.0004 | Señal léxica generalizable de spam/SMS comercial. |
| `contact` | 33.17 | 0.000000 | 0.0816 | 0.0026 | Señal léxica generalizable de spam/SMS comercial. |
| `http` | 32.63 | 0.000000 | 0.0332 | 0.0000 | Señal léxica generalizable de spam/SMS comercial. |
| `won` | 32.53 | 0.000000 | 0.0893 | 0.0033 | Señal léxica generalizable de spam/SMS comercial. |
| `chat` | 32.12 | 0.000000 | 0.0536 | 0.0015 | Señal léxica generalizable de spam/SMS comercial. |
| `sms` | 32.04 | 0.000000 | 0.0663 | 0.0026 | Señal léxica generalizable de spam/SMS comercial. |
| `apply` | 31.64 | 0.000000 | 0.0408 | 0.0000 | Señal léxica generalizable de spam/SMS comercial. |
| `tones` | 31.61 | 0.000000 | 0.0332 | 0.0000 | Señal léxica generalizable de spam/SMS comercial. |
| `draw` | 29.10 | 0.000000 | 0.0587 | 0.0011 | Señal léxica generalizable de spam/SMS comercial. |
| `code` | 28.89 | 0.000000 | 0.0459 | 0.0000 | Señal léxica generalizable de spam/SMS comercial. |
| `valid` | 28.06 | 0.000000 | 0.0434 | 0.0000 | Señal léxica generalizable de spam/SMS comercial. |
| `unsubscribe` | 27.89 | 0.000000 | 0.0332 | 0.0000 | Señal léxica generalizable de spam/SMS comercial. |

### 3.2 N-gramas Excluidos (7)

| Término | Chi² (`chi2_score`) | Tasa Spam | Tasa Ham | Categoría / Motivo de exclusión |
| :--- | ---: | ---: | ---: | :--- |
| `150p` | 61.00 | 0.0969 | 0.0000 | Tarifa específica de campaña premium obsoleta (temporalidad / overfitting). |
| `18` | 52.90 | 0.0765 | 0.0000 | Restricción de edad específica de campañas puntuales (overfitting). |
| `тб1` | 41.99 | 0.0561 | 0.0000 | Ruido por error de encoding (mojibake de £1). |
| `50` | 39.45 | 0.0638 | 0.0011 | Cifra numérica puntual de campaña (overfitting). |
| `cs` | 34.63 | 0.0510 | 0.0000 | Abreviatura opaca de servicio al cliente específica de campañas (overfitting). |
| `16` | 34.56 | 0.0485 | 0.0000 | Restricción de edad numérica específica (overfitting). |
| `150ppm` | 32.86 | 0.0485 | 0.0000 | Tarifa específica de campaña premium obsoleta (temporalidad / overfitting). |

---

## 4. Recomendación de Pipeline en `scikit-learn`

1. **Separación de escalas (`ColumnTransformer` + `Pipeline`):** Procesar en paralelo el texto mediante `TfidfVectorizer(ngram_range=(1, 2), vocabulary=approved_ngrams)` y las features estructurales aprobadas escaladas con `MaxAbsScaler()` (o `StandardScaler(with_mean=False)`) dentro de un `Pipeline` para modelos lineales (`LogisticRegression`, `LinearSVC`), evitando que magnitudes como `char_len` dominen sobre los pesos TF-IDF `[0, 1]`.
2. **Evaluación recomendada:** Utilizar validación cruzada estratificada (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) dentro de `train` (3101 mensajes) y una única evaluación final sobre el holdout `test` (2068 mensajes), monitoreando `F1-Score (Spam)`, `Recall (Spam)` y `Recall (Ham)`.
3. **Saneamiento en producción:** Normalizar la codificación UTF-8 aguas arriba antes de extraer features para recuperar símbolos monetarios legítimos (`£`, `€`, `$`) y re-evaluar `has_currency` sin depender de artefactos históricos de mojibake.
