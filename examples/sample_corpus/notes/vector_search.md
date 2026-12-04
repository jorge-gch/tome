# Búsqueda Vectorial Densa en CPU

## Embeddings Multilingües con ONNX

El modelo `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` produce vectores densos de 384 dimensiones en CPU usando ONNX Runtime a través de `fastembed`, con soporte para ~50 idiomas incluidos español e inglés.

A diferencia de modelos asimétricos como E5 (`intfloat/multilingual-e5-large`), los modelos MiniLM multilingües codifican consultas y pasajes en el mismo espacio vectorial sin requerir prefijos manuales.

## Vecinos Más Cercanos con sqlite-vec

La extensión `sqlite-vec` crea tablas virtuales `vec0` dentro del mismo archivo `.db` de SQLite. Configurar `distance_metric=cosine` devuelve la distancia coseno $d \in [0, 2]$, por lo que la similitud coseno se calcula como $1 - d$.

Cuando se combinan filtros relacionales (`doc_type` o `path_prefix`) con búsqueda KNN en `vec0`, conviene sobre-muestrear `k` (over-fetching) antes de aplicar el `JOIN` y recortar a `top_k`.
