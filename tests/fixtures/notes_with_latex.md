# Recuperación de Información

Introducción general al pipeline híbrido local.

## Modelo BM25

La puntuación BM25 pondera frecuencia de término y longitud del documento:

$$
\text{BM25}(D, Q) = \sum_{i=1}^{n} \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}
$$

### Ejemplo en Python

```python
# Este comentario con # NO es un encabezado Markdown
def rrf(rank: int, k: int = 60) -> float:
    return 1.0 / (k + rank)
```

## Fusión RRF

\begin{align}
\text{RRF}(d) &= \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)} \\
k &= 60
\end{align}
