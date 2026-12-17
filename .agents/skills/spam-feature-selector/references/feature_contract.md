# Contrato de Features y Criterios de Auditoría Semántica

Este documento complementa `SKILL.md` (carga bajo demanda / *progressive disclosure*).

## 1. Catálogo oficial de `structural_features`

Solo se permiten estos nombres exactos (definidos en `src/spam_selector/features.py`):

| Feature | Definición determinista | Nota de auditoría |
| :--- | :--- | :--- |
| `char_len` | Longitud del mensaje en caracteres | Señal estructural estable (el spam suele ser más largo). |
| `word_count` | Cantidad de palabras separadas por espacios | Señal estructural estable. |
| `digit_count` | Cantidad total de dígitos `0-9` | Fuerte señal de teléfonos, precios o códigos SMS. |
| `upper_ratio` | Proporción de mayúsculas sobre el largo total | Recurso típico de urgencia comercial en spam. |
| `exclamation_count` | Cantidad de signos `!` | Señal promocional generalizable. |
| `question_count` | Cantidad de signos `?` | Suele tener baja MI o ser más común en `ham`; aplicar umbral `MI >= 0.01`. |
| `has_currency` | Presencia de símbolos monetarios UTF-8 (`$`, `£`, `€`) | Verificar `encoding_diagnostics`: si `£` está corrupto por mojibake, su MI caerá por debajo de `0.01`. |
| `has_phone_or_code` | Presencia de secuencias de 5 o más dígitos (`\b\d{5,}\b`) | Muy discriminativa para teléfonos y *shortcodes* SMS. |
| `has_url` | Presencia de URLs o dominios web (`http`, `www.`, `.com`, `.co.uk`, `.net`) | Señal generalizable de spam/phishing. |
| `non_ascii_count` | Cantidad de caracteres con `ord(c) > 127` | **Auditoría obligatoria:** excluir si proviene de mojibake del dataset (ej. `тБ` en lugar de `£`). |

## 2. Esquema exacto de `selected_features.json`

```json
{
  "structural_features": [
    "digit_count",
    "has_phone_or_code"
  ],
  "excluded_structural_features": [
    {
      "feature": "non_ascii_count",
      "reason": "Captura corrupción de encoding (mojibake 'тБ' en lugar de '£') propia del dataset histórico; generaría sesgo en producción."
    },
    {
      "feature": "has_currency",
      "reason": "Mutual Information < 0.01 porque los símbolos £ están corruptos como 'тБ' en los datos."
    }
  ],
  "approved_ngrams": [
    "free",
    "claim",
    "prize",
    "txt"
  ],
  "excluded_ngrams": [
    {
      "term": "150p",
      "reason": "Tarifa específica de campaña premium obsoleta (temporalidad / overfitting)."
    },
    {
      "term": "тб1",
      "reason": "Ruido por error de encoding (mojibake de £1)."
    }
  ]
}
```

### Reglas de integridad del JSON
1. **Partición completa de estructurales:** las 10 features del catálogo deben quedar asignadas, sin repeticiones, entre `structural_features` y `excluded_structural_features`.
2. **Partición completa de n-gramas:** los `top_k` términos de `top_ngrams_chi2` deben quedar asignados, sin repeticiones ni omisiones, entre `approved_ngrams` y `excluded_ngrams`.
3. **Cero alucinaciones:** no agregar términos que no figuren en `top_ngrams_chi2` ni nombres de features fuera del catálogo.
4. **Umbral determinista:** ninguna feature con `mutual_info < 0.01` puede incluirse en `structural_features`.

## 3. Taxonomía para auditoría semántica de n-gramas

Clasifica cada candidato de `top_ngrams_chi2` con estos criterios:

- **Aprobado (señal generalizable):**
  - Verbos o sustantivos propios de spam/promociones/phishing: `free`, `claim`, `prize`, `win`, `won`, `award`, `awarded`, `urgent`, `cash`, `guaranteed`, `reply`, `stop`, `txt`, `text`, `mobile`, `service`, `customer`, `landline`, `contact`, `apply`, `collection`, `dating`, `tone`, `tones`, `ringtone`, `video`, `www`, `http`, `com`, `uk`, `sms`, `chat`, `subscribe`, `unsubscribe`, `rate`, `cost`, `min`, `mins`, `message`, `voucher`, `selected`.
  - Nota sobre marcas o entidades (`nokia`, `orange`): evaluar críticamente si dependen de una campaña de los años 2000 (excluir por temporalidad) o si reflejan una categoría más amplia; justificar siempre la decisión.
- **Excluido por Overfitting / Temporalidad / Cifras puntuales:**
  - Tarifas obsoletas o específicas de un país/época: `150p`, `150ppm`, `10p`, `20p`, `50p`.
  - Números sueltos o montos/edades de campañas concretas: `16`, `18`, `50`, `100`, `500`, `1000`, `000`, `2003`, `2004`, `2005`.
  - Códigos o teléfonos específicos, abreviaturas opacas o de campaña puntual: `cs`, `sae`, `pobox`, `po box`, `ac`.
- **Excluido por Ruido de *Encoding*:**
  - Cualquier token con caracteres corruptos/mojibake: `тб1`, `тб1000`, `тб100`, `тб5000`, `тб1 50`, etc.
