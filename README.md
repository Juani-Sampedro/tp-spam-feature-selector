# Automatización de Feature Selection con Agent Skills y Biblioteca Python (SMS Spam)

**Seminario 2: GenAI para Ciencia de Datos, DUIA 2026 (UNICEN)**  
**Grupo 5:** Clara Murillo, Juan Ignacio Sampedro y Juan Cruz Muñóz  
**Consigna 3:** Automatizar una fase o técnica conocida del pipeline de ML implementando una **Skill (`SKILL.md`) + Biblioteca Python (`src/spam_selector/`)**, ejecutado con **VS Code + Cline + Gemini (`gemini-3.5-flash-lite`)**.

---

## Introducción y Contexto

En los flujos tradicionales de Ciencia de Datos en notebooks, decisiones clave como qué variables conservar, cómo evitar *data leakage* o qué tokens descartar por ruido suelen quedar como conocimiento tácito difícil de reproducir. Este trabajo retoma el problema de **clasificación de mensajes SMS (`ham` vs. `spam`)** trabajado previamente en la diplomatura (**TP4 de Clasificación de Texto**) para automatizar específicamente la etapa de **selección de características (*Feature Selection*)** mediante una **Agent Skill** acoplada a una biblioteca Python determinista.

### Origen y características del dataset

Los datos (`data/jsons-spam.zip`) provienen de la versión en archivos JSON del *UCI SMS Spam Collection* utilizada en la cátedra: **5.572 archivos `.json`** individuales donde cada registro tiene dos claves:
* `v1`: etiqueta de clase (`ham` o `spam`).
* `v2`: texto crudo del mensaje SMS.

El dataset presenta tres desafíos típicos de datos reales que condicionan el diseño del pipeline:
1. **Duplicados exactos:** existen **403 mensajes repetidos** por texto (`v2`), que deben eliminarse en orden determinista antes de particionar para evitar *data leakage* entre `train` y `test`.
2. **Desbalanceo de clases:** tras deduplicar quedan **5.169 mensajes únicos** (`653` spam y `4.516` ham, equivalente a un **`12,63%` de spam**). En este escenario, *Accuracy* por sí sola resulta engañosa y se requiere partición estratificada junto con métricas enfocadas en la clase minoritaria y en el control de falsos positivos.
3. **Artefactos de *encoding* (mojibake):** los símbolos de libra esterlina (`£`) del corpus original aparecen decodificados erróneamente como `тБ` (*mojibake*: corrupción de caracteres al mezclar codificaciones de texto), contaminando tanto el vocabulario de n-gramas (`тб1`) como los conteos de caracteres no ASCII (`non_ascii_count`).

### Objetivo del trabajo

Evaluar si encapsular la etapa de *Feature Selection* en una **Agent Skill (`SKILL.md` + scripts deterministas + validador de contrato)** mejora la reproducibilidad, la calidad de las features seleccionadas y el rendimiento de los clasificadores frente a tres referencias: el **pipeline manual del TP4**, un **filtro estadístico puro sin LLM** y el **mismo agente ejecutando la tarea sin la skill**.

---

## Conceptos, Catálogo de Features y Métricas

### Arquitectura de Agent Skill (*Progressive Disclosure*)
Una **Agent Skill** es una carpeta versionada en el repositorio (`.agents/skills/spam-feature-selector/`) con instrucciones y scripts para una tarea específica. Al iniciar una sesión, el agente solo carga en su ventana de contexto `name` y `description` del frontmatter de `SKILL.md`. Únicamente cuando el pedido coincide con la descripción carga el cuerpo completo, las referencias (`references/`) y la plantilla (`templates/`), ejecutando los scripts externamente (*progressive disclosure*).

### Flujo híbrido: qué hace Python vs. qué hace el LLM

```text
data/jsons-spam.zip
   │
   ▼  (1) Python determinista: select_features.py (solo sobre train, 3.101 msgs)
deterministic_stats.json  (MI, χ², tasas por clase y encoding_diagnostics)
   │
   ▼  (2) LLM (Cline + Gemini): auditoría semántica y de calidad de datos
selected_features.json    (aprobadas vs. excluidas con justificación contractual)
   │
   ▼  (3) Python determinista: render_report.py + validate_outputs.py
feature_selection_report.md + validación automática [PASS]
```

### Catálogo oficial de features estructurales (`src/spam_selector/features.py`)
Además de los n-gramas TF-IDF `(1, 2)` extraídos del texto, la biblioteca define **10 features estructurales** contractuales:
* **Longitud y composición:** `char_len` (caracteres), `word_count` (palabras), `digit_count` (dígitos `0-9`), `upper_ratio` (proporción de mayúsculas).
* **Puntuación:** `exclamation_count` (`!`), `question_count` (`?`).
* **Patrones de dominio:** `has_phone_or_code` (secuencias de ≥5 dígitos, teléfonos o *shortcodes*), `has_url` (`http`, `www.`, `.com`, `.co.uk`, `.net`), `has_currency` (símbolos monetarios UTF-8 válidos: `$`, `£`, `€`).
* **Calidad de codificación:** `non_ascii_count` (caracteres con `ord(c) > 127`, sujeta a auditoría obligatoria de *mojibake*).

### Métricas utilizadas

**1. En la etapa de selección (calculadas estrictamente sobre `train`):**
* **Mutual Information (MI):** mide dependencia lineal y no lineal entre cada feature estructural (numérica o binaria) y la etiqueta `spam`/`ham`. Se exige un umbral mínimo `MI >= 0.01`.
* **Chi-Cuadrado (`χ²`) y `p-value`:** evalúan la asociación estadística entre cada n-grama TF-IDF (no negativo) y la clase `spam`, seleccionando los `top-40` candidatos para auditoría semántica.
* **Tasas documentales (`spam_doc_rate`, `ham_doc_rate`) y `encoding_diagnostics`:** permiten verificar contraste entre clases y detectar secuencias corruptas antes de aprobar variables.

**2. En la evaluación comparativa (`scripts/benchmark.py`):**
* **Accuracy:** proporción global de predicciones correctas (referencia secundaria por el desbalanceo de clases).
* **Precision (Spam):** proporción de mensajes marcados como spam que realmente lo son.
* **Recall (Spam):** proporción de mensajes spam reales detectados por el modelo.
* **F1-Score (Spam):** media armónica entre Precision y Recall de `spam`. Es la métrica principal para evaluar la clase minoritaria.
* **Recall (Ham):** proporción de mensajes legítimos correctamente clasificados como `ham` (complemento de la tasa de falsos positivos). Resulta crítica en filtros antispam para evitar bloquear mensajes válidos.
* **CV F1 Spam (5-fold):** media ± desvío estándar de F1-Score de spam en validación cruzada estratificada (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) dentro de `train`, ajustando vectorizadores y escaladores dentro de cada *fold* sin tocar `test`.
* **Pipeline Fit (ms):** tiempo total de ajuste del pipeline completo (extracción + vectorización + entrenamiento).

---

## Arquitectura del Repositorio

```text
tp-spam-feature-selector/
├── AGENTS.md                              # Reglas permanentes del proyecto (split fijo, anti-leakage, catálogo)
├── pyproject.toml                         # Configuración del paquete Python y pytest
├── requirements.txt                       # Dependencias con versiones fijadas (Python 3.10+)
├── data/jsons-spam.zip                    # Dataset crudo (solo lectura, 5.572 JSONs con claves v1/v2)
├── src/spam_selector/                     # Biblioteca Python reutilizable
│   ├── data.py                            # Carga ordenada determinista + deduplicación + split fijo 60/40
│   ├── features.py                        # Catálogo oficial (10 features) + diagnóstico de encoding/mojibake
│   └── selection.py                       # Mutual Information + χ² estrictamente sobre train (train_only)
├── .agents/skills/spam-feature-selector/  # Agent Skill (progressive disclosure)
│   ├── SKILL.md                           # Frontmatter de activación y procedimiento en 6 pasos
│   ├── references/feature_contract.md     # Esquema JSON, catálogo oficial y criterios semánticos
│   ├── templates/report.md                # Plantilla de 4 secciones obligatorias
│   └── scripts/
│       ├── select_features.py             # CLI determinista sobre train (MI + χ² + encoding_diagnostics)
│       ├── render_report.py               # Renderizado determinista del reporte Markdown desde los JSON
│       └── validate_outputs.py            # Validador de contrato, anti-alucinación y completitud
├── scripts/benchmark.py                   # Evaluación reproducible: holdout + 5-fold CV + ablación
├── tests/                                 # Suite automatizada con pytest (13 tests)
└── outputs/
    ├── sin_skill/                         # Salidas generadas por Cline sin utilizar .agents/
    └── con_skill/                         # Salidas generadas por Cline utilizando la skill
```

**Entregables finales generados con la skill:**
* Selección contractual: [outputs/con_skill/selected_features.json](outputs/con_skill/selected_features.json)
* Reporte técnico completo: [outputs/con_skill/feature_selection_report.md](outputs/con_skill/feature_selection_report.md)
* Estadísticas deterministas de `train`: [outputs/con_skill/deterministic_stats.json](outputs/con_skill/deterministic_stats.json)

> **Nota sobre `outputs/sin_skill/`:** Los archivos [outputs/sin_skill/selected_features.json](outputs/sin_skill/selected_features.json) y [outputs/sin_skill/feature_selection_report.md](outputs/sin_skill/feature_selection_report.md) se conservan deliberadamente intactos tal como los dejó Cline al cerrar la corrida *Sin Skill*, de modo que el evaluador pueda inspeccionar directamente las inconsistencias documentadas en el análisis.

---

## Instalación y Reproducción

Requiere **Python 3.10+** (verificado en Python 3.12). Los scripts del repositorio resuelven automáticamente `src/` sin pasos extra de instalación editable.

```bash
python -m venv .venv
source .venv/bin/activate      # En Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Comandos principales (compatibles con Bash y PowerShell)

```bash
# 1. Ejecutar suite de pruebas (determinismo, ausencia de leakage, contrato y benchmark)
pytest -v

# 2. Ejecutar selección determinista (solo sobre train, 3.101 mensajes)
python .agents/skills/spam-feature-selector/scripts/select_features.py --input data/jsons-spam.zip --top-k 40 --save-json outputs/con_skill/deterministic_stats.json

# 3. Validar entregables contractuales (JSON + reporte completo)
python .agents/skills/spam-feature-selector/scripts/validate_outputs.py --features-json outputs/con_skill/selected_features.json --report-md outputs/con_skill/feature_selection_report.md --stats-json outputs/con_skill/deterministic_stats.json

# 4. Ejecutar benchmark completo (4 variantes × 3 modelos, holdout + 5-fold CV)
python scripts/benchmark.py --input data/jsons-spam.zip
```

---

## Protocolo Experimental

1. **Carga determinista y split fijo (`src/spam_selector/data.py`):** Los 5.572 archivos JSON se ordenan por nombre base antes de deduplicar por `v2` (`403` duplicados removidos → `5.169` mensajes únicos: `653` spam / `4.516` ham, `12,63%` spam). Luego se divide de forma estratificada (`test_size=0.4`, `random_state=20`, `stratify=y`) en **`3.101` mensajes de `train`** (`392` spam / `2.709` ham) y **`2.068` mensajes de `test`** (`261` spam / `1.807` ham) reservados sin tocar hasta `scripts/benchmark.py`.
2. **Cuatro variantes comparadas:**
   * **TP4 Baseline:** Pipeline manual original (`CountVectorizer` + `PorterStemmer` + `min_df=5`, `930` tokens).
   * **Solo Script (sin LLM):** Ablación determinista pura (`src/spam_selector/selection.py` sobre `train`: las `8` features estructurales con `MI >= 0.01` + los `40` n-gramas top `χ²` sin auditoría semántica, `48` features).
   * **Gemini Sin Skill:** Sesión limpia en VS Code + Cline (`Act mode`, `gemini-3.5-flash-lite`) realizando la selección desde cero sin acceso a `.agents/` ni `selection.py`, guardando en `outputs/sin_skill/`.
   * **Gemini Con Skill:** Sesión limpia en VS Code + Cline (`Act mode`, `gemini-3.5-flash-lite`) usando la skill `spam-feature-selector`, guardando y validando los entregables en `outputs/con_skill/`.

### Prompts exactos utilizados en Cline (`gemini-3.5-flash-lite`)

Se abrió una sesión nueva (`+ New Task`) para cada corrida con el mismo modelo y configuración:

* **Prompt de la corrida Sin Skill:**
  > Realizá una selección de características desde cero sobre `data/jsons-spam.zip` para clasificar mensajes SMS (spam vs ham), SIN leer ni usar nada dentro de `.agents/` ni `src/spam_selector/selection.py`. Usá el intérprete Python `.venv\Scripts\python.exe` y respetá las reglas de `AGENTS.md` (deduplicación por `v2`, split estratificado 60/40 con `random_state=20` y `random_state=42`, nunca mirar `test` durante la selección). Guardá en `outputs/sin_skill/`: `select_sin_skill.py`, `selected_features.json` y `feature_selection_report.md`.

* **Prompt de la corrida Con Skill:**
  > Ejecutá la selección de características determinista y la auditoría semántica sobre `data/jsons-spam.zip` usando el intérprete `.venv\Scripts\python.exe`, guardando todos los entregables en `outputs/con_skill/` y validándolos con el script validador antes de terminar.

### Comportamiento observado en las corridas de Cline

| Aspecto auditado | Corrida Sin Skill (`outputs/sin_skill/`) | Corrida Con Skill (`outputs/con_skill/`) |
| :--- | :--- | :--- |
| **Activación y foco** | Escribió un script propio (`select_sin_skill.py`), luego lo eliminó y terminó ejecutando `scripts/benchmark.py` (fuera del alcance pedido, tocando `test`). | Activó automáticamente `.agents/skills/spam-feature-selector/SKILL.md` por su `description` sin nombrarla en el prompt y ejecutó `select_features.py` únicamente sobre `train`. |
| **Consistencia entre lo declarado y el disco** | Declaró `COMPLETED` afirmando haber guardado `select_sin_skill.py` y actualizado `feature_selection_report.md`, pero en disco el script no existe y el reporte `.md` quedó sin actualizar respecto a `selected_features.json`. | Generó `deterministic_stats.json`, `selected_features.json` (10/10 estructurales y 40/40 n-gramas clasificados sin omisiones ni alucinaciones) y `feature_selection_report.md` completo. |
| **Calidad de las decisiones** | Excluyó erróneamente `has_phone_or_code` (`MI=0.2425`) y `has_url` (`MI=0.0419`) alegando `MI < 0.01`, se contradijo al excluir `www` *"por estar cubierto por `has_url`"* y aprobó `non_ascii_count` (mojibake). | Aprobó las 7 estructurales limpias, excluyó `non_ascii_count` por mojibake `тБ` (`32,1%` del spam), descartó `has_currency` y `question_count` (`MI < 0.01`) y filtró los 7 n-gramas de ruido y tarifas obsoletas (`150p`, `150ppm`, `тб1`, `18`, `50`, `16`, `cs`). |
| **Validación y consumo** | No contó con validador de contrato. Consumió `118.8k` tokens en pasos redundantes y sufrió múltiples pausas por límite de tokens por minuto. | Contexto acotado por *progressive disclosure* (nunca leyó los 5.572 JSONs crudos) y verificación determinista aprobada (`validate_outputs.py` → `[PASS]`). |

---

## Resultados Comparativos (`scripts/benchmark.py`)

Evaluación reproducible sobre `test` (`2.068` mensajes) y validación cruzada estratificada `5-fold` dentro de `train` (`3.101` mensajes, con vectorizadores y escaladores ajustados dentro de cada *fold* mediante `Pipeline` + `ColumnTransformer`):

| Modelo | Variante | Features | Accuracy | Precision (Spam) | Recall (Spam) | F1-Score (Spam) | Recall (Ham) | CV F1 Spam (5-fold) | Pipeline Fit (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| DecisionTree (max_depth=27) | TP4 Baseline | 930 | 0.9584 | 0.8692 | 0.7893 | 0.8273 | 0.9828 | 0.8352 ± 0.0329 | 331.1 |
| DecisionTree (max_depth=27) | Solo Script (sin LLM) | 48 | 0.9753 | 0.9339 | 0.8659 | 0.8986 | 0.9911 | 0.8992 ± 0.0146 | 135.0 |
| DecisionTree (max_depth=27) | Gemini Sin Skill | 31 | 0.9700 | 0.8996 | 0.8582 | 0.8784 | 0.9862 | 0.8657 ± 0.0244 | 176.0 |
| **DecisionTree (max_depth=27)** | **Gemini Con Skill** | **40** | **0.9758** | **0.9451** | **0.8582** | **0.8996** | **0.9928** | **0.8987 ± 0.0131** | **190.3** |
| MultinomialNB | TP4 Baseline | 930 | 0.9773 | 0.9023 | 0.9195 | 0.9108 | 0.9856 | 0.9219 ± 0.0265 | 354.1 |
| MultinomialNB | Solo Script (sin LLM) | 48 | 0.9676 | 0.8849 | 0.8544 | 0.8694 | 0.9840 | 0.8810 ± 0.0164 | 123.0 |
| MultinomialNB | Gemini Sin Skill | 31 | 0.9652 | 0.8735 | 0.8467 | 0.8599 | 0.9823 | 0.8667 ± 0.0130 | 122.9 |
| **MultinomialNB** | **Gemini Con Skill** | **40** | **0.9691** | **0.8988** | **0.8506** | **0.8740** | **0.9862** | **0.8790 ± 0.0076** | **126.7** |
| LogisticRegression (MaxAbsScaler) | TP4 Baseline | 930 | 0.9749 | 0.9772 | 0.8199 | 0.8917 | 0.9972 | 0.8966 ± 0.0181 | 409.7 |
| LogisticRegression (MaxAbsScaler) | Solo Script (sin LLM) | 48 | 0.9778 | 1.0000 | 0.8238 | 0.9034 | 1.0000 | 0.9051 ± 0.0266 | 139.9 |
| LogisticRegression (MaxAbsScaler) | Gemini Sin Skill | 31 | 0.9724 | 0.9811 | 0.7969 | 0.8795 | 0.9978 | 0.8785 ± 0.0263 | 130.5 |
| **LogisticRegression (MaxAbsScaler)** | **Gemini Con Skill** | **40** | **0.9753** | **0.9953** | **0.8084** | **0.8922** | **0.9994** | **0.9067 ± 0.0246** | **131.6** |

---

## Análisis de Resultados

1. **Reducción de dimensionalidad (95,7% menos variables) y desempeño predictivo:** La Skill redujo las `930` features del TP4 Baseline a **`40` variables limpias** (`7` estructurales + `33` n-gramas auditados), acortando el tiempo de ajuste del pipeline y alcanzando en `DecisionTree` el mejor desempeño global entre todas las variantes (**F1 Score Spam = `0.8996`**, **Precision = `0.9451`**, **Recall Ham = `0.9928`**, **Accuracy = `0.9758`**).
2. **Superioridad de *Con Skill* frente a *Sin Skill* en los 3 clasificadores:** Aunque el agente **Sin Skill** leyó `AGENTS.md` y usó nombres válidos del catálogo de `features.py`, los errores de auditoría observados arriba (descartar `has_phone_or_code` y `has_url`, contradecirse en `www` y aprobar `non_ascii_count`) degradaron su rendimiento en todos los clasificadores (`0.8784` vs `0.8996` en `DecisionTree`, `0.8599` vs `0.8740` en `MultinomialNB`, y `0.8795` vs `0.8922` en `LogisticRegression`).
3. **Ablación *Solo Script (48)* vs. *Con Skill (40)* y hallazgo de *encoding* (`£ → тБ`):**
   * El diagnóstico determinista (`encoding_diagnostics`) detectó que en `train` los símbolos monetarios `£` y `€` válidos aparecen **0 veces**, mientras que el mojibake `тБ` aparece en **126 de 392 mensajes spam (`32,1%`)**.
   * A partir de esa evidencia, **Con Skill** excluyó `non_ascii_count` (`MI = 0.0539`), descartó `has_currency` (`MI = 0.0024`) y `question_count` (`MI = 0.0050`), y filtró `7` n-gramas por ruido de *encoding* o temporalidad (`150p`, `150ppm`, `тб1`, `18`, `50`, `16`, `cs`). Con **8 features menos**, superó a *Solo Script* en `DecisionTree` (`0.8996` vs `0.8986`), en `MultinomialNB` (`0.8740` vs `0.8694`, con `Recall Ham = 0.9862` superior incluso al baseline) y en 5-fold CV de `LogisticRegression` (`0.9067` vs `0.9051`).
4. **Sensibilidad a escalas por familia de modelos:** Al concatenar pesos TF-IDF en `[0, 1]` con conteos enteros (`char_len`, `digit_count`) sin escalar, `MultinomialNB` sobrepondera las variables de mayor magnitud frente a los n-gramas. Incorporar `ColumnTransformer` + `MaxAbsScaler` + `LogisticRegression` corrige la disparidad de escalas y eleva `Recall (Ham)` a **`0.9994`** (apenas 1 falso positivo en 1.807 mensajes *ham* de test).

---

## Discusión y Limitaciones

* **¿Cuándo aporta el LLM sobre el filtro estadístico puro?** La ablación demuestra que el principal valor agregado de la auditoría semántica no es superar por un margen amplio al filtro estadístico sobre el mismo conjunto histórico, sino **aportar criterio de dominio y sanidad de datos** que un estadístico ciego no ve. En el holdout de `LogisticRegression`, *Solo Script* obtiene `0.9034` frente a `0.8922` de *Con Skill* precisamente porque el holdout comparte el mismo mojibake `тБ` de `train` (donde `non_ascii_count` y `тб1` siguen correlacionando). Ceder ~0,011 de F1 *in-distribution* evita construir un filtro dependiente de errores de *encoding* y tarifas obsoletas (`150p`, `150ppm`) que fallaría al recibir mensajes UTF-8 limpios en producción.
* **Arquitectura híbrida y verificación (*Diffs, no confianza*):** Lo ocurrido en la corrida *Sin Skill* confirma que un agente sin procedimiento ni verificación determinista puede entregar resultados con contradicciones internas y declarar la tarea completada sin haber actualizado todos los artefactos. Separar **cómputo exacto en Python** (`src/spam_selector/` + `select_features.py` + `render_report.py`), **criterio semántico en `SKILL.md`** y **verificación contractual en `validate_outputs.py`** convierte el conocimiento tácito de una notebook en un flujo reproducible, testeable y auditable.
* **Conexión con la literatura (*LLM Select* y *LLM Lasso*) y riesgo de memorización:** El enfoque se alinea con los marcos híbridos que combinan conocimiento de dominio del LLM con evidencia empírica (*LLM Select*, arXiv 2407.02694 y *LLM Lasso*, arXiv 2502.10648), pero acotando el rol del LLM a la auditoría sobre candidatos y métricas calculadas únicamente sobre `train`. Como limitación, dado que el *UCI SMS Spam Collection* es un corpus público ampliamente difundido en el entrenamiento de LLMs, evaluar generalización pura requeriría aplicar exactamente la misma skill sobre un dataset privado o en otro idioma (la skill ya soporta cualquier `.zip` o carpeta de JSONs `v1/v2`).
* **Saneamiento futuro en producción:** Para recuperar la señal monetaria real (`has_currency`), el paso previo recomendado en un sistema productivo es incorporar una capa de normalización de codificación UTF-8 aguas arriba antes de extraer features estructurales y n-gramas.

---

## Conclusiones

1. **Automatización reproducible de *Feature Selection*:** La combinación de **Agent Skill (`SKILL.md` + referencias + plantilla + scripts)** y **biblioteca Python (`src/spam_selector/`)** automatiza de punta a punta la selección de características sobre SMS Spam garantizando orden determinista, ausencia de *data leakage* (`train_only`) y cumplimiento contractual validado automáticamente (`pytest`: 13/13 tests aprobados).
2. **Impacto práctico:** Con solo **40 features limpias** (una reducción del 95,7% respecto al baseline del TP4), el pipeline logra el mejor F1 en `DecisionTree` (`0.8996`), la mejor estabilidad en validación cruzada 5 folds en `LogisticRegression` (`0.9067 ± 0.0246`) y `Recall (Ham) = 0.9994`, minimizando el riesgo crítico de clasificar mensajes legítimos como spam.
3. **Lección principal para Ciencia de Datos con GenAI:** Delegar la ejecución repetitiva al agente solo funciona cuando **el criterio metodológico y las verificaciones quedan codificados en el repositorio** (`AGENTS.md`, `SKILL.md`, validadores y tests). De este modo, el rol del científico de datos se desplaza de escribir celdas aisladas a diseñar el procedimiento, auditar la calidad de los datos y desafiar las salidas con evidencia reproducible.
