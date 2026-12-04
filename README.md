# Proyecto P13 - Temas emergentes en la literatura científica de PLN

**Instituto Politécnico Nacional - UPIIT**  
**Licenciatura en Ciencia de Datos | Procesamiento de Lenguaje Natural**  
**Equipo:** Luis Alfonso Cruz Flores, Ángel Sebastián Sierra Oropeza y Orlando Lomán Córdova  
**Docente:** Ricardo Ramos Aguilar  
**Periodo:** 1 de enero de 2020 a 24 de noviembre de 2026

> **Estado de esta carpeta:** protocolo, código y formatos preparados; el corpus real y los resultados permanecen pendientes de ejecutar en un entorno con acceso a internet y de validar por el equipo. No se incluyen datos sintéticos ni resultados inventados. El PDF de la consigna exige que el artículo y las tablas coincidan con una ejecución reproducible.

## 1. Pregunta y alcance

**Título de trabajo**  
*Evolución temporal y estabilidad de temas en la literatura científica sobre Procesamiento de Lenguaje Natural (2020-2026): comparación de LDA, NMF y BERTopic.*

**Pregunta refinada**  
¿En qué medida BERTopic, complementado con representaciones temporales por año, identifica temas de investigación en la literatura de PLN con coherencia, estabilidad entre semillas e interpretabilidad comparables o superiores a LDA y NMF, y qué temas muestran un aumento de frecuencia relativa entre 2020 y 2025?

La pregunta no presupone que BERTopic sea mejor. La comparación debe permitir que el resultado favorezca a cualquiera de los modelos o que no haya diferencias concluyentes. La interpretabilidad no se inferirá solamente de Cv/NPMI: requiere una revisión humana documentada.

## 2. Sistemas comparados

| Papel | Sistema | Representación | Qué permite contrastar |
|---|---|---|---|
| Baseline | LDA | Bolsa de palabras y frecuencias | Referencia probabilística clásica |
| Alternativa 1 | NMF | TF-IDF | Factorización no negativa y temas léxicos |
| Alternativa 2 | BERTopic | Embeddings de documentos, UMAP, HDBSCAN y c-TF-IDF | Agrupamiento semántico contextual |
| Extensión temporal | BERTopic `topics_over_time` | Representación por año de los clusters BERTopic | Cambios temporales de los términos de cada tópico |

**Precisión conceptual:** `topics_over_time` no vuelve a descubrir clusters independientes cada año. BERTopic obtiene primero tópicos globales; después calcula representaciones de palabras por periodo para esos tópicos. El análisis temporal de frecuencias y vocabulario se reportará como una extensión de BERTopic, no como un cuarto algoritmo independiente.

## 3. Datos y reglas de inclusión

- Fuente bibliográfica principal: OpenAlex Works API.
- Fuente complementaria: arXiv API, categoría `cs.CL`.
- Ventana cerrada: `2020-01-01` a `2026-11-24`, inclusive.
- Campos: título, resumen, fecha, año, autores, DOI, identificadores, fuente/venue, categorías y URL.
- Requisitos mínimos: título, resumen no vacío (al menos 30 palabras), fecha dentro del periodo y relación explícita con PLN/computación lingüística según los términos de consulta y filtro temático programado.
- Deduplicación jerárquica: DOI normalizado; ID de arXiv; título normalizado + año.
- Idioma del experimento principal: inglés, por la compatibilidad del modelo SBERT ligero y de los recursos léxicos. Se conserva un archivo con los registros de todos los idiomas detectados para reportar este sesgo y permitir una extensión multilingüe.
- Muestra inicial: piloto estratificado de hasta 100 registros. No equivale al universo.
- Corpus principal: objetivo de hasta 150 registros por año (máximo objetivo de 1,050); el tamaño real dependerá de la disponibilidad y los filtros. Se informará el tamaño conseguido, no se rellenará con registros inventados.
- 2026 está incompleto (hasta el 24 de noviembre). Sus conteos absolutos no se compararán como si fueran un año completo; se mostrarán de forma descriptiva. Las pendientes exploratorias se calculan sólo con 2020-2025.

### Uso y licencias

Se descarga y conserva metadata, títulos y resúmenes para el análisis académico; no se descargan ni redistribuyen PDFs de los artículos. OpenAlex declara su metadata CC0. arXiv publica metadata descriptiva bajo CC0, pero los derechos de cada manuscrito completo dependen de la licencia de su registro. Se conservan las URLs de las fichas originales y se respetan las condiciones de cada proveedor. Consultar `data/README.md`.

## 4. Diseño experimental

1. Extracción de candidatos por año en OpenAlex y arXiv.
2. Reconstrucción del resumen de OpenAlex desde `abstract_inverted_index`.
3. Normalización, detección de idioma, filtros y deduplicación.
4. Muestreo estratificado por año con semilla 2026.
5. Partición fija por año: 70% train, 15% validation y 15% test. Se comprueba que ningún `doc_id` aparezca en más de una partición.
6. Ajuste de cada sistema sobre train con semillas `13, 21, 42, 87, 2026`.
7. Selección y análisis de sensibilidad exclusivamente con validation.
8. Comparación de estabilidad de tópicos mediante Jaccard sobre los 15 términos principales y emparejamiento húngaro uno-a-uno.
9. Evaluación final de modelos reentrenados con train+validation; test se transforma y evalúa una sola vez.
10. Análisis temporal sobre predicciones de test: frecuencia relativa por año, términos por año con `topics_over_time`, candidatos emergentes y auditoría humana de asignaciones dudosas.

### Hiperparámetros de referencia

- LDA: `K=10`, `max_iter=30`, `learning_method=batch`, frecuencias de unigramas.
- NMF: `K=10`, TF-IDF, `init=nndsvda`, `max_iter=400`.
- BERTopic: `all-MiniLM-L6-v2`, UMAP (`n_neighbors=15`, `n_components=5`, `min_dist=0`, `metric=cosine`), HDBSCAN (`min_cluster_size=10`, `min_samples=1`) y representación c-TF-IDF.
- Sensibilidad en validation: `K ∈ {8,10,12}` para LDA/NMF; `min_topic_size ∈ {5,10,15}` para BERTopic.
- Coherencia: Gensim `c_v` y `c_npmi` (reportada como NPMI). Se usa el texto de validation para las cinco corridas y test para la evaluación final.

## 5. Métricas y análisis

**Coherencia Cv:** coherencia semántica de los términos principales a partir de coocurrencias en el conjunto de referencia.  
**NPMI:** información mutua puntual normalizada entre pares de palabras; valores mayores suelen indicar mayor asociación, pero no garantizan interpretabilidad.  
**Estabilidad:** similitud Jaccard de los conjuntos de términos principales de tópicos emparejados entre pares de semillas mediante el algoritmo húngaro. Se penalizan tópicos sin pareja para evitar ocultar fragmentación/fusión.  
**Evolución temporal:** `n(topic, year) / n(assignments, year)`, es decir, frecuencia relativa de documentos asignados al tópico dentro de cada año. Los años sin asignaciones para un tópico se completan con frecuencia cero; los outliers y su proporción anual se conservan por separado. También se contrastan los términos temporales de BERTopic.  
**Emergencia:** candidato exploratorio si la pendiente temporal (2020-2025) es positiva y la frecuencia media 2023-2025 supera la de 2020-2022. No se denomina “emergente” por un pico aislado; se revisan además los documentos representativos y la posible deriva del vocabulario.  
**Interpretabilidad:** etiqueta humana y puntuación independiente de dos revisores, con comentarios; se recomienda reportar acuerdo interanotador (kappa) cuando las categorías lo permitan.  
**Prueba estadística:** las mismas cinco semillas se usan en los tres modelos sobre las mismas particiones, por lo que las comparaciones se tratan como apareadas. Se aplica Friedman como contraste global y Wilcoxon de rangos con signo para comparaciones por pares, con corrección de Holm. Se reportan p sin ajustar y ajustadas, número de pares y dispersión. Con cinco semillas la potencia será baja: un resultado no significativo no demuestra equivalencia.

### Análisis de errores

El modelado no supervisado no tiene etiquetas de verdad de terreno. Por ello, el equipo revisará 30 **asignaciones dudosas** extraídas del conjunto de prueba (baja confianza, outliers o revisión aleatoria). Se clasificarán manualmente con una taxonomía como: tópico mixto, tópico demasiado general, tópico demasiado específico, outlier legítimo, vocabulario insuficiente, error de metadatos o asignación semánticamente incorrecta. La taxonomía final y sus frecuencias deben surgir de la revisión, no del código. El archivo `results/error_audit_30_to_review.csv` se genera con campos vacíos para completar; no se considera terminado hasta anotarlo.

## 6. Ejecución

### Entorno

Python 3.11. Crear un entorno virtual y fijar las versiones de `requirements.txt`. Instalar PyTorch conforme a CPU/GPU desde su página oficial si el entorno no lo trae instalado.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

OpenAlex funciona con consultas básicas sin clave, pero para un volumen de consultas mayor conviene crear una API key gratuita y definirla como variable de entorno:

```bash
export OPENALEX_API_KEY="TU_CLAVE"   # no subir .env ni la clave a Git
```

### Pipeline completo

```bash
python run_all.py --stage all
```

O por etapas:

```bash
python run_all.py --stage fetch       # descarga API + corpus + particiones
python run_all.py --stage validation # 5 semillas, pruebas y sensibilidad
python run_all.py --stage test       # test una sola vez + temporal + auditoría
python run_all.py --stage figures    # regeneración de figuras
```

Para abrir el notebook:

```bash
jupyter notebook notebooks/01_pipeline_p13.ipynb
```

La extracción puede tardar y dependerá de límites de servicio, respuesta de las API y conectividad. arXiv recomienda espaciar las consultas; el script espera 3 segundos entre años.

## 7. Archivos generados

- `data/raw/openalex_raw.csv`, `data/raw/arxiv_raw.csv`: resultados originales de las API.
- `data/processed/corpus_all_languages.csv`: corpus tras filtros para todos los idiomas detectados.
- `data/processed/corpus_main.csv`: corpus balanceado en el idioma principal.
- `data/processed/pilot_100.csv`: muestra piloto estratificada de hasta 100 registros.
- `data/processed/train.csv`, `validation.csv`, `test.csv`: particiones disjuntas.
- `data/processed/data_manifest.json`: fecha UTC, número de registros, distribuciones y parámetros de extracción.
- `results/validation_metrics_by_seed.csv`, `stability_by_seed.csv`, `statistical_tests_*.csv`, `sensitivity_validation.csv`.
- `results/test_metrics_once.csv`, `temporal_frequency_*.csv`, `bertopic_topics_over_time.csv`, `emerging_topic_candidates.csv`.
- `results/error_audit_30_to_review.csv`, `topic_interpretability_review.csv`: formatos de revisión humana.
- `results/figures/`: figuras regeneradas por código.

## 8. Qué falta para que la entrega sea final

1. Ejecutar la descarga en un entorno con internet y conservar el manifiesto de extracción.
2. Verificar manualmente la pertinencia de una muestra de los registros y anotar exclusiones.
3. Ejecutar validation, revisar sensibilidad y congelar hiperparámetros.
4. Ejecutar test una sola vez.
5. Completar las auditorías humanas (30 casos y evaluación de tópicos), taxonomía y cinco ejemplos comentados.
6. Sustituir los campos `PENDIENTE` de `docs/articulo_LNCS.tex` por resultados medidos, compilar, verificar que no exceda 10 páginas y comprobar que los números coincidan con CSV.
7. Grabar la demostración con una entrada nueva, confirmar las contribuciones y completar la bitácora real del equipo.

**No suban el manuscrito marcado como borrador como si fuera el artículo final.**
