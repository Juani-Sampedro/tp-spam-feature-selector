# Automatización de Feature Selection con Agent Skills y Biblioteca Python (SMS Spam)

**Seminario 2: GenAI para Ciencia de Datos — DUIA 2026 (UNICEN)**  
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
2. **Desbalanceo de clases:** tras deduplicar quedan **5.169 mensajes únicos** (`653` spam y `4.516` ham; **`12,63%` de spam**). En este escenario, *Accuracy* por sí sola resulta engañosa y se requiere partición estratificada junto con métricas como **F1-Score (Spam)**, **Recall (Spam)** y **Recall (Ham)** (control de falsos positivos sobre mensajes legítimos).
3. **Artefactos de *encoding* (mojibake):** los símbolos de libra esterlina (`£`) del corpus original aparecen corrompidos como `тБ` en los JSON, contaminando tanto el vocabulario de n-gramas (`тб1`) como conteos de caracteres no-ASCII (`non_ascii_count`).

### Objetivo del trabajo

Evaluar si encapsular la etapa de *Feature Selection* en una **Agent Skill (`SKILL.md` + scripts deterministas + validador de contrato)** mejora la reproducibilidad, la calidad de las features seleccionadas y el rendimiento de los clasificadores frente a tres referencias: el **pipeline manual del TP4**, un **filtro estadístico puro sin LLM** y el **mismo agente ejecutando la tarea sin la skill**.

---

## Arquitectura del Repositorio

El proyecto separa el contexto permanente, el procedimiento bajo demanda y el cálculo determinista en capas versionadas:

```text
tp-spam-feature-selector/
├── AGENTS.md                              # Reglas permanentes del proyecto (split fijo, anti-leakage, catálogo)
├── data/jsons-spam.zip                    # Dataset crudo (solo lectura, 5.572 JSONs con claves v1/v2)
├── src/spam_selector/                     # Biblioteca Python reutilizable
│   ├── data.py                            # Carga ordenada determinista + deduplicación + split fijo 60/40
│   ├── features.py                        # Catálogo oficial (10 features) + diagnóstico de encoding/mojibake
│   └── selection.py                       # Mutual Information + Chi² estrictamente sobre train (train_only)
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
    ├── sin_skill/                         # Corrida del agente sin utilizar .agents/
    └── con_skill/                         # Corrida del agente con la skill spam-feature-selector
```

---

## Instalación y Reproducción

```bash
python -m venv .venv
source .venv/bin/activate      # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Comandos principales

```bash
# 1. Ejecutar suite de pruebas (determinismo, ausencia de leakage, contrato y benchmark)
pytest -v

# 2. Ejecutar selección determinista (solo sobre train, 3.101 mensajes)
python .agents/skills/spam-feature-selector/scripts/select_features.py \
  --input data/jsons-spam.zip --top-k 40 --save-json outputs/con_skill/deterministic_stats.json

# 3. Validar entregables contractuales (JSON + reporte completo)
python .agents/skills/spam-feature-selector/scripts/validate_outputs.py \
  --features-json outputs/con_skill/selected_features.json \
  --report-md outputs/con_skill/feature_selection_report.md \
  --stats-json outputs/con_skill/deterministic_stats.json

# 4. Ejecutar benchmark completo (4 variantes × 3 modelos, holdout + 5-fold CV)
python scripts/benchmark.py --input data/jsons-spam.zip
```

---

## Protocolo Experimental

1. **Carga determinista y split fijo (`src/spam_selector/data.py`):** Los 5.572 archivos JSON se ordenan por nombre base antes de deduplicar por `v2` (`403` duplicados removidos → `5.169` mensajes únicos: `653` spam / `4.516` ham, `12,63%` spam). Luego se divide de forma estratificada (`test_size=0.4`, `random_state=20`, `stratify=y`) en **`3.101` mensajes de `train`** (`392` spam / `2.709` ham) y **`2.068` mensajes de `test`** reservados sin tocar hasta la evaluación final en `scripts/benchmark.py`.
2. **Variantes comparadas:**
   - **TP4 Baseline:** Pipeline manual original (`CountVectorizer` + `PorterStemmer` + `min_df=5`, `930` tokens).
   - **Solo Script (sin LLM):** Ablación determinista pura (`src/spam_selector/selection.py` sobre `train`: las `8` features estructurales con `MI >= 0.01` + los `40` n-gramas top $\chi^2$ sin auditoría semántica, `48` features).
   - **Gemini Sin Skill:** Sesión limpia en VS Code + Cline (`gemini-3.5-flash-lite`) realizando la selección desde cero sin acceso a `.agents/` ni `selection.py`, guardando en `outputs/sin_skill/`.
   - **Gemini Con Skill:** Sesión limpia en VS Code + Cline (`gemini-3.5-flash-lite`) donde la skill `spam-feature-selector` se activó automáticamente por su `description`, guardando y validando los entregables en `outputs/con_skill/`.
3. **Prompts utilizados en Cline (`Act mode`, sesión limpia por corrida):**
   - **Sin Skill:** *"Realizá una selección de características desde cero sobre `data/jsons-spam.zip` para clasificar mensajes SMS (spam vs ham), SIN leer ni usar nada dentro de `.agents/` ni `src/spam_selector/selection.py`. Usá el intérprete Python `.venv\Scripts\python.exe` y respetá las reglas de `AGENTS.md` (deduplicación por `v2`, split estratificado 60/40 con `random_state=20` y `random_state=42`, nunca mirar `test` durante la selección). Guardá en `outputs/sin_skill/`: `select_sin_skill.py`, `selected_features.json` y `feature_selection_report.md`."*
   - **Con Skill:** *"Ejecutá la selección de características determinista y la auditoría semántica sobre `data/jsons-spam.zip` usando el intérprete `.venv\Scripts\python.exe`, guardando todos los entregables en `outputs/con_skill/` y validándolos con el script validador antes de terminar."*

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

1. **Reducción de dimensionalidad (`-95,7%`) y desempeño predictivo:** La Skill redujo las `930` features del TP4 Baseline a **`40` variables limpias** (`7` estructurales + `33` n-gramas auditados), reduciendo además el tiempo de ajuste del pipeline y alcanzando en `DecisionTree` el mejor desempeño global entre todas las variantes (**F1-Score Spam = `0.8996`**, **Precision = `0.9451`**, **Recall Ham = `0.9928`**, **Accuracy = `0.9758`**).
2. **Superioridad de *Con Skill* frente a *Sin Skill* en los 3 clasificadores:** Aunque el agente **Sin Skill** leyó `AGENTS.md` y respetó los nombres del catálogo de `features.py`, cometió errores silenciosos que degradaron su desempeño en los tres modelos (`0.8784` vs `0.8996` en `DecisionTree`; `0.8599` vs `0.8740` en `MultinomialNB`; `0.8795` vs `0.8922` en `LogisticRegression`):
   - Excluyó erróneamente `has_phone_or_code` (`MI = 0.2425`, la 2da feature más informativa) y `has_url` (`MI = 0.0419`) alegando *"MI < 0.01"*.
   - Se contradijo al excluir `"www"` con el argumento *"ya cubierto por `has_url`"* pese a haber descartado `has_url`.
   - Aprobó `non_ascii_count` sin auditar el problema de *encoding*, borró su script auxiliar, ejecutó `benchmark.py` fuera de alcance y marcó la tarea como completada sin actualizar `outputs/sin_skill/feature_selection_report.md` (consumiendo `118.8k` tokens).
   - En contraste, **Con Skill** activó el procedimiento automáticamente por su `description`, delegó todos los cálculos en `select_features.py`, auditó el 100% de las candidatas sin omisiones ni alucinaciones y superó `validate_outputs.py` sin errores.
3. **Ablación *Solo Script (48)* vs. *Con Skill (40)* y hallazgo de *encoding* (`£ → тБ`):**
   - El diagnóstico determinista (`encoding_diagnostics`) detectó que en `train` los símbolos monetarios `£` y `€` válidos aparecen **0 veces**, mientras que el mojibake `тБ` (corrupción histórica de `£`) aparece en **126 de 392 mensajes spam (`32,1%`)**.
   - A partir de esa evidencia, **Con Skill** excluyó `non_ascii_count` (`MI = 0.0539`), descartó `has_currency` (`MI = 0.0024`) y `question_count` (`MI = 0.0050`), y filtró `7` n-gramas por ruido de *encoding* o temporalidad (`150p`, `150ppm`, `тб1`, `18`, `50`, `16`, `cs`). Con **8 features menos**, superó a *Solo Script* en `DecisionTree` (`0.8996` vs `0.8986`), en `MultinomialNB` (`0.8740` vs `0.8694`, con `Recall Ham = 0.9862` superior incluso al baseline) y en 5-fold CV de `LogisticRegression` (`0.9067` vs `0.9051`).
4. **Sensibilidad a escalas por familia de modelos:** Al concatenar pesos TF-IDF en `[0, 1]` con conteos enteros (`char_len`, `digit_count`) sin escalar, `MultinomialNB` sobrepondera las variables de mayor magnitud frente a los n-gramas. Incorporar `ColumnTransformer` + `MaxAbsScaler` + `LogisticRegression` corrige la disparidad de escalas y eleva `Recall (Ham)` a **`0.9994`** (apenas 1 falso positivo en 1.807 mensajes *ham* de test).

---

## Discusión y Limitaciones

* **¿Cuándo aporta el LLM sobre el filtro estadístico puro?** La ablación demuestra que el principal valor agregado de la auditoría semántica no es superar por un margen amplio al filtro estadístico sobre el mismo conjunto histórico, sino **aportar criterio de dominio y sanidad de datos** que un estadístico ciego no ve. En el holdout de `LogisticRegression`, *Solo Script* obtiene `0.9034` frente a `0.8922` de *Con Skill* precisamente porque el holdout comparte el mismo mojibake `тБ` de `train` (donde `non_ascii_count` y `тб1` siguen correlacionando). Ceder ~0,011 de F1 *in-distribution* evita construir un filtro dependiente de errores de *encoding* y tarifas obsoletas (`150p`, `150ppm`) que fallaría al recibir mensajes UTF-8 limpios en producción.
* **Arquitectura híbrida y verificación (*Diffs, no confianza*):** Lo ocurrido en la corrida *Sin Skill* confirma que un agente sin procedimiento ni verificación determinista puede entregar resultados con contradicciones internas y declarar la tarea completada sin haber actualizado todos los artefactos. Separar **cómputo exacto en Python** (`src/spam_selector/` + `select_features.py` + `render_report.py`), **criterio semántico en `SKILL.md`** y **verificación contractual en `validate_outputs.py`** convierte el conocimiento tácito de una notebook en un flujo reproducible, testeable y auditable.
* **Conexión con la literatura (*LLM-Select* / *LLM-Lasso*) y riesgo de memorización:** El enfoque se alinea con los marcos híbridos que combinan conocimiento de dominio del LLM con evidencia empírica (*LLM-Select*, arXiv 2407.02694; *LLM-Lasso*, arXiv 2502.10648), pero acotando el rol del LLM a la auditoría sobre candidatos y métricas calculadas únicamente sobre `train`. Como limitación, dado que el *UCI SMS Spam Collection* es un corpus público ampliamente difundido en el entrenamiento de LLMs, evaluar generalización pura requeriría aplicar exactamente la misma skill sobre un dataset privado o en otro idioma (la skill ya soporta cualquier `.zip` o carpeta de JSONs `v1/v2`).
* **Saneamiento futuro en producción:** Para recuperar la señal monetaria real (`has_currency`), el paso previo recomendado en un sistema productivo es incorporar una capa de normalización de codificación UTF-8 aguas arriba antes de extraer features estructurales y n-gramas.

---

## Conclusiones

1. **Automatización reproducible de *Feature Selection*:** La combinación de **Agent Skill (`SKILL.md` + referencias + plantilla + scripts)** y **biblioteca Python (`src/spam_selector/`)** automatiza de punta a punta la selección de características sobre SMS Spam garantizando orden determinista, ausencia de *data leakage* (`train_only`) y cumplimiento contractual validado automáticamente (`pytest`: 13/13 tests aprobados).
2. **Impacto práctico:** Con solo **40 features limpias** (`-95,7%` respecto al baseline del TP4), el pipeline logra el mejor F1 en `DecisionTree` (`0.8996`), la mejor estabilidad en 5-fold CV en `LogisticRegression` (`0.9067 ± 0.0246`) y `Recall (Ham) = 0.9994`, minimizando el riesgo crítico de clasificar mensajes legítimos como spam.
3. **Lección principal para Ciencia de Datos con GenAI:** Delegar la ejecución repetitiva al agente solo funciona cuando **el criterio metodológico y las verificaciones quedan codificados en el repositorio** (`AGENTS.md`, `SKILL.md`, validadores y tests); el rol del científico de datos se desplaza de escribir celdas aisladas a diseñar el procedimiento, auditar la calidad de los datos y desafiar las salidas con evidencia reproducible.
