import zipfile
import json
import os
import re
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score

print("Loading dataset...")
z = zipfile.ZipFile('data/jsons-spam.zip')
files = [f for f in z.namelist() if f.endswith('.json')]
records = [json.load(z.open(f)) for f in files]
df = pd.DataFrame(records)

print(f"Total records loaded: {len(df)}")
df = df.drop_duplicates(subset=['v2'])
print(f"Records after deduplication by v2: {len(df)}")

df['target'] = df['v1'].apply(lambda x: 1 if x == 'spam' else 0)

train_df, test_df = train_test_split(
    df, test_size=0.4, random_state=20, stratify=df['target']
)
print(f"Train set size: {len(train_df)}, Test set size: {len(test_df)}")

def extract_structural_features(texts):
    features = []
    for text in texts:
        features.append({
            'length': len(text),
            'num_digits': sum(c.isdigit() for c in text),
            'num_caps': sum(c.isupper() for c in text),
            'num_excl': text.count('!'),
            'num_quest': text.count('?'),
            'num_words': len(text.split())
        })
    return pd.DataFrame(features)

X_train_struct = extract_structural_features(train_df['v2'])
X_test_struct = extract_structural_features(test_df['v2'])

lr_struct = LogisticRegression(random_state=42, max_iter=1000)
lr_struct.fit(X_train_struct, train_df['target'])
struct_preds = lr_struct.predict(X_test_struct)
struct_proba = lr_struct.predict_proba(X_test_struct)[:, 1]

print("Structural Accuracy:", accuracy_score(test_df['target'], struct_preds))
print("Structural ROC-AUC:", roc_auc_score(test_df['target'], struct_proba))

structural_features_list = list(X_train_struct.columns)

tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=10000, stop_words='english')
X_train_tfidf = tfidf.fit_transform(train_df['v2'])
X_test_tfidf = tfidf.transform(test_df['v2'])

lr_tfidf = LogisticRegression(random_state=42, max_iter=1000, C=1.0)
lr_tfidf.fit(X_train_tfidf, train_df['target'])

tfidf_preds = lr_tfidf.predict(X_test_tfidf)
tfidf_proba = lr_tfidf.predict_proba(X_test_tfidf)[:, 1]

print("TF-IDF Accuracy:", accuracy_score(test_df['target'], tfidf_preds))
print("TF-IDF ROC-AUC:", roc_auc_score(test_df['target'], tfidf_proba))

feature_names = tfidf.get_feature_names_out()
coefficients = lr_tfidf.coef_[0]

coef_df = pd.DataFrame({'ngram': feature_names, 'coef': coefficients})
spam_ngrams = coef_df[coef_df['coef'] > 0.5].sort_values(by='coef', ascending=False)
approved_ngrams = list(spam_ngrams['ngram'].head(100).values)

os.makedirs('outputs/sin_skill', exist_ok=True)

output_json = {
    "structural_features": structural_features_list,
    "approved_ngrams": approved_ngrams
}

with open('outputs/sin_skill/selected_features.json', 'w', encoding='utf-8') as f:
    json.dump(output_json, f, indent=4, ensure_ascii=False)

print("Saved selected_features.json successfully.")

report_content = f"""# Reporte de Selección de Características (Sin Skill)

## 1. Metodología y Configuración
- **Dataset**: Mensajes SMS (`data/jsons-spam.zip`), claves `v1` (etiqueta) y `v2` (texto).
- **Preprocesamiento**: Deduplicación estricta de mensajes por texto (`v2`) para evitar *data leakage*.
  - Total de registros iniciales: {len(files)}
  - Total de registros tras deduplicación: {len(df)}
- **Partición**: Train/Test con `test_size=0.4`, `random_state=20` y estratificación por clase (`target`).
  - Muestras de entrenamiento: {len(train_df)}
  - Muestras de prueba: {len(test_df)}

## 2. Características Estructurales (`structural_features`)
Se extrajeron 6 características heurísticas basadas en la estructura del mensaje:
1. `length`: Longitud total del mensaje en caracteres.
2. `num_digits`: Cantidad de dígitos numéricos en el mensaje.
3. `num_caps`: Cantidad de letras mayúsculas.
4. `num_excl`: Cantidad de signos de exclamación (`!`).
5. `num_quest`: Cantidad de signos de interrogación (`?`).
6. `num_words`: Cantidad de palabras en el mensaje.

**Rendimiento en Test (Regresión Logística con solo características estructurales):**
- **Exactitud (Accuracy)**: {accuracy_score(test_df['target'], struct_preds):.4f}
- **ROC-AUC**: {roc_auc_score(test_df['target'], struct_proba):.4f}

## 3. N-gramas Aprobados (`approved_ngrams`)
Se utilizó un vectorizador `TfidfVectorizer` con un rango de n-gramas `(1, 2)`, `min_df=5` y exclusión de palabras vacías. Posteriormente, se entrenó un modelo de Regresión Logística (`random_state=42`) para identificar los n-gramas más fuertemente asociados a la clase spam (coeficientes positivos con mayor peso predictivo, filtrados con coef > 0.5).

Se seleccionaron los **{len(approved_ngrams)}** n-gramas más relevantes.

**Rendimiento en Test (Modelo TF-IDF completo):**
- **Exactitud (Accuracy)**: {accuracy_score(test_df['target'], tfidf_preds):.4f}
- **ROC-AUC**: {roc_auc_score(test_df['target'], tfidf_proba):.4f}

## 4. Archivo de Salida
La selección final de características se ha guardado en `outputs/sin_skill/selected_features.json` conteniendo:
- `structural_features`
- `approved_ngrams`
"""

with open('outputs/sin_skill/feature_selection_report.md', 'w', encoding='utf-8') as f:
    f.write(report_content)

print("Saved feature_selection_report.md successfully.")
