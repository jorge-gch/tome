# Recuperación Léxica: BM25 y SQLite FTS5

## Modelo BM25

BM25 pondera la frecuencia de término con saturación no lineal controlada por $k_1$ y normalización de longitud del documento controlada por $b$:

$$
\text{BM25}(D, Q) = \sum_{i=1}^{n} \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}
$$

Los valores estándar en recuperación de información son $k_1 \in [1.2, 2.0]$ y $b = 0.75$.

## Tokenización con FTS5 y unicode61

SQLite FTS5 con `tokenize='unicode61 remove_diacritics 2'` elimina diacríticos y tildes tanto en indexación como en consulta, permitiendo que `recuperacion` encuentre `recuperación` sin perder precisión sobre identificadores de código con guiones bajos como `bm25_idf`.

Para evitar errores de sintaxis en consultas con símbolos de código (`:`, `-`, `(`, `)`, `*`), cada token alfanumérico extraído se envuelve en comillas dobles antes de pasarlo a `MATCH`.
