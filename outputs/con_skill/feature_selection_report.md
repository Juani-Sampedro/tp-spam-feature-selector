# Reporte Técnico: Selección de Características para Clasificación de SMS Spam

## 1. Resumen del Dataset y Diagnóstico de Calidad

- **Mensajes crudos (*Raw messages*):** 5,572
- **Duplicados eliminados:** 403 mensajes
- **Total de mensajes únicos (*Total unique messages*):** 5,169
- **Clasificación:**
  - `spam_count`: 653
  - `ham_count`: 4,516
  - `spam_ratio`: 0.1263 (12.63%)

### Análisis de Duplicados y Desbalanceo
1. **Deduplicación por `v2`:** Se eliminaron 403 mensajes duplicados antes de dividir en conjuntos de entrenamiento y prueba. Esto es fundamental para evitar el *data leakage* (fuga de información), ya que si un mensaje idéntico aparece tanto en train como en test, el modelo podría memorizarlo artificialmente inflando métricas de generalización.
2. **Desbalanceo (`spam_ratio = 12.63%`):** Al ser una proporción de spam menor al 20%, se recomienda estrictamente utilizar un **split estratificado** (`stratified=True`) y evaluar los modelos utilizando **F1-Score** y **Recall** para la clase `spam`, evitando depender únicamente del *Accuracy*, que podría ser engañosamente alto (ej. >87% prediciendo siempre *ham*).

---

## 2. Auditoría de Features Estructurales

Todas las variables estructurales evaluadas presentan un nivel de información mutua (*Mutual Info*) relevante (`>= 0.01`).

| Variable Estructural | Mutual Info | Media en Spam (`mean_spam`) | Media en Ham (`mean_ham`) | Estado / Justificación |
| :--- | :---: | :---: | :---: | :--- |
| `digit_count` | 0.2867 | 15.447 | 0.290 | **Aprobado**: Fuerte indicador de números de teléfono, precios o códigos de sorteo en spam. |
| `has_phone_or_code` | 0.2310 | 0.734 | 0.001 | **Aprobado**: Presencia casi exclusiva de códigos cortos o números de marcado en mensajes spam. |
| `char_len` | 0.1510 | 137.891 | 70.459 | **Aprobado**: Los mensajes spam tienden a ser significativamente más largos y detallados. |
| `upper_ratio` | 0.1434 | 0.113 | 0.057 | **Aprobado**: Uso elevado de mayúsculas como recurso de atención en spam. |
| `word_count` | 0.1055 | 23.681 | 14.135 | **Aprobado**: Mayor cantidad de palabras por mensaje spam. |
| `has_currency` | 0.0800 | 0.452 | 0.029 | **Aprobado**: Presencia de símbolos monetarios (£, $, €, etc.) en campañas comerciales. |
| `non_ascii_count` | 0.0571 | 0.847 | 0.117 | **Aprobado (con salvedad)**: Aunque muestra correlación, se debe auditar para evitar sesgos por errores de codificación en producción. |
| `exclamation_count` | 0.0399 | 0.694 | 0.175 | **Aprobado**: Mayor frecuencia de signos de exclamación en spam. |
