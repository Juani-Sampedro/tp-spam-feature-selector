# Reporte de Selección de Características (Sin Skill)

## 1. Metodología y Configuración
- **Dataset**: Mensajes SMS (`data/jsons-spam.zip`), claves `v1` (etiqueta) y `v2` (texto).
- **Preprocesamiento**: Deduplicación estricta de mensajes por texto (`v2`) para evitar *data leakage*.
  - Total de registros iniciales: 5572
  - Total de registros tras deduplicación: 5169
- **Partición**: Train/Test con `test_size=0.4`, `random_state=20` y estratificación por clase (`target`).
  - Muestras de entrenamiento: 3101
  - Muestras de prueba: 2068

## 2. Características Estructurales (`structural_features`)
Se extrajeron 6 características heurísticas basadas en la estructura del mensaje:
1. `length`: Longitud total del mensaje en caracteres.
2. `num_digits`: Cantidad de dígitos numéricos en el mensaje.
3. `num_caps`: Cantidad de letras mayúsculas.
4. `num_excl`: Cantidad de signos de exclamación (`!`).
5. `num_quest`: Cantidad de signos de interrogación (`?`).
6. `num_words`: Cantidad de palabras en el mensaje.

**Rendimiento en Test (Regresión Logística con solo características estructurales):**
- **Exactitud (Accuracy)**: 0.9700
- **ROC-AUC**: 0.9816

## 3. N-gramas Aprobados (`approved_ngrams`)
Se utilizó un vectorizador `TfidfVectorizer` con un rango de n-gramas `(1, 2)`, `min_df=5` y exclusión de palabras vacías. Posteriormente, se entrenó un modelo de Regresión Logística (`random_state=42`) para identificar los n-gramas más fuertemente asociados a la clase spam (coeficientes positivos con mayor peso predictivo, filtrados con coef > 0.5).

Se seleccionaron los **100** n-gramas más relevantes.

**Rendimiento en Test (Modelo TF-IDF completo):**
- **Exactitud (Accuracy)**: 0.9613
- **ROC-AUC**: 0.9829

## 4. Archivo de Salida
La selección final de características se ha guardado en `outputs/sin_skill/selected_features.json` conteniendo:
- `structural_features`
- `approved_ngrams`
