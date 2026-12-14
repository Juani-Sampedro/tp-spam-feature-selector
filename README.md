# Automatización de Feature Selection con Agent Skills (SMS Spam)

Trabajo Práctico Final — Grupo 5: Clara Murillo, Juan Ignacio Sampedro y Juan Cruz Muñóz - Consigna 3: Automatización de una fase del pipeline de Machine Learning combinando **Skill (`SKILL.md`) + Script determinista en Python**, ejecutado con **VS Code + Cline + Gemini (`gemini-3.5-flash-lite`)**.

## Entorno

```bash
python -m venv .venv
source .venv/bin/activate   # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Protocolo Experimental

1. **TP4 Baseline:** Pipeline manual original (`CountVectorizer` + `PorterStemmer` + `min_df=5`).
2. **Agente Sin Skill:** Se solicitó al agente realizar la selección de características desde cero sobre `data/jsons-spam.zip` sin utilizar `.agents/`, guardando en `outputs/sin_skill/`.
3. **Agente Con Skill:** Se ejecutó la skill `spam-feature-selector` (`.agents/skills/spam-feature-selector/SKILL.md` + `select_features.py`) en una sesión limpia, guardando en `outputs/con_skill/`.
4. **Evaluación reproducible:**
```bash
python scripts/benchmark.py --input data/jsons-spam.zip
```

## Resultados Comparativos

| Modelo | Variante | Features | Accuracy | Precision (Spam) | Recall (Spam) | F1-Score (Spam) | Train (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| DecisionTree (max_depth=27) | TP4 Baseline | 924 | 0.9541 | 0.8578 | 0.7625 | 0.8073 | 22.8 |
| DecisionTree (max_depth=27) | Gemini Sin Skill | 100 | 0.9666 | 0.9286 | 0.7969 | 0.8577 | 5.1 |
| DecisionTree (max_depth=27) | Gemini Con Skill | 39 | 0.9739 | 0.9027 | 0.8889 | 0.8958 | 13.9 |
| MultinomialNB | TP4 Baseline | 924 | 0.9792 | 0.9325 | 0.9004 | 0.9162 | 2.5 |
| MultinomialNB | Gemini Sin Skill | 100 | 0.9101 | 0.9870 | 0.2912 | 0.4497 | 2.1 |
| MultinomialNB | Gemini Con Skill | 39 | 0.9700 | 0.8996 | 0.8582 | 0.8784 | 2.1 |

## Análisis de Resultados y Conclusiones

1. **Reducción de dimensionalidad (95,8%):** La Skill redujo el espacio de características de 924 tokens (TP4 Baseline) a solo 39 variables (8 estructurales + 31 n-gramas auditados semánticamente), eliminando 9 términos asociados a *overfitting*, tarifas obsoletas y ruido de *encoding* (ej. `тб1`).
2. **Impacto en `DecisionTreeClassifier`:** La combinación de métricas deterministas (*Mutual Information* + Chi-Cuadrado 2) y auditoría semántica elevó el **F1-Score de spam de 0.8073 a 0.8958** y el **Recall de 0.7625 a 0.8889**, superando ampliamente tanto al baseline manual como a la corrida sin Skill.
3. **Impacto en `MultinomialNB` y cumplimiento de contrato:** En la corrida **Sin Skill**, el agente inventó nombres propios para las features estructurales (`length`, `num_digits`, etc.) que rompieron la integración con `benchmark.py`, provocando una caída severa del Recall (`0.2912`). Con la Skill, el contrato de salida se respetó al 100% y `MultinomialNB` recuperó un **F1-Score de 0.8784** usando solo el 4% de las features del baseline (`0.9162`).
4. **Lección arquitectónica:** Separar el cálculo exacto en Python (`select_features.py`) del criterio semántico y de negocio en `SKILL.md` elimina alucinaciones numéricas, evita *data leakage* (403 duplicados removidos) y vuelve reproducible una etapa que antes dependía de decisiones manuales en una notebook.
