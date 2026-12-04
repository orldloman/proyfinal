# Ficha del problema de investigación (H1) — P13

**Instituto Politécnico Nacional · Unidad Profesional Interdisciplinaria de Ingeniería Campus Tlaxcala**  
**Licenciatura en Ciencia de Datos · Procesamiento de Lenguaje Natural**  
**Docente:** Ricardo Ramos Aguilar  
**Equipo:** Luis Alfonso Cruz Flores; Ángel Sebastián Sierra Oropeza; Orlando Lomán Córdova  
**Periodo de estudio:** 1 de enero de 2020 – 24 de noviembre de 2026

## Nombre del proyecto

**Identificación y evolución de temas emergentes en la literatura científica sobre Procesamiento de Lenguaje Natural mediante modelado de tópicos.**

## Sector y problema

**Sector:** Investigación científica.

La producción académica en Procesamiento de Lenguaje Natural (PLN) crece y se distribuye entre revistas, congresos y repositorios de preprints. Esta dispersión dificulta reconocer de forma sistemática qué líneas temáticas están presentes, cuáles aumentan su actividad y cómo cambian sus términos y enfoques. La lectura manual de publicaciones aporta profundidad, pero no permite comparar con facilidad colecciones amplias y periodos sucesivos.

## Justificación e impacto

Un análisis reproducible de títulos y resúmenes puede apoyar la exploración bibliográfica, la identificación de líneas de investigación en expansión y la formulación de preguntas para trabajos posteriores. Se estudiarán registros publicados entre el 1 de enero de 2020 y el 24 de noviembre de 2026. La muestra piloto será de **hasta 100 registros abiertos y verificables**; servirá para comprobar cobertura, pertinencia y calidad de metadatos, y no se presentará como muestra representativa del universo de PLN.

## Pregunta de investigación

¿En qué medida BERTopic, complementado con representaciones temporales por año, identifica temas de investigación en la literatura de PLN con coherencia, estabilidad entre semillas e interpretabilidad comparables o superiores a LDA y NMF, y qué temas muestran un aumento de frecuencia relativa entre 2020 y 2025?

## Objetivo general

Identificar y caracterizar la evolución de los temas de investigación en PLN entre el 1 de enero de 2020 y el 24 de noviembre de 2026, mediante la comparación de LDA, NMF y BERTopic en coherencia temática, estabilidad entre semillas, evolución temporal e interpretabilidad revisada por personas.

## Datos y fuentes

Se consultarán **OpenAlex Works API** como fuente bibliográfica principal y **arXiv API** como fuente complementaria (categoría `cs.CL`). Se recuperarán título, resumen, fecha/año, autores, DOI o identificador, fuente/venue, URL y licencia cuando esté disponible. Se exigirán título, resumen utilizable y fecha dentro del periodo; se filtrarán registros relacionados con PLN y se deduplicarán por DOI normalizado, identificador arXiv y título normalizado más año. Se registrarán la fecha de extracción, consultas, distribuciones, campos faltantes, exclusiones y procedencia. Se conservarán metadatos y resúmenes, sin redistribuir PDFs de terceros. El corpus de análisis principal se restringirá al inglés por compatibilidad de recursos; se documentará el sesgo lingüístico y la distribución de otros idiomas.

## Técnicas de PLN y diseño experimental

Normalización Unicode, limpieza controlada, tokenización y eliminación de stopwords; título con ponderación leve; bolsa de palabras para LDA, TF–IDF para NMF y embeddings semánticos para BERTopic. **LDA será el baseline**, NMF la alternativa léxica y BERTopic la alternativa contextual. Se compararán bajo el mismo corpus y particiones (70/15/15 por año, train/validation/test), con cinco semillas (13, 21, 42, 87 y 2026). La sensibilidad de hiperparámetros se analizará sólo en validation. El conjunto test se evaluará una sola vez, tras congelar las decisiones.

La evolución se estimará mediante frecuencia relativa anual y `topics_over_time` de BERTopic. Este último calcula representaciones temporales de tópicos globales; no se presentará como un modelo independiente que vuelve a agrupar cada año. La tendencia principal abarcará 2020–2025; 2026 se tratará como año parcial.

## Métricas y evaluación

Coherencia **Cv** y **NPMI**; estabilidad entre semillas con Jaccard de los 15 términos principales y emparejamiento húngaro, penalizando tópicos sin pareja; frecuencia relativa por año; sensibilidad a K y tamaño mínimo de tópico. La comparación global usará Friedman para semillas apareadas; las comparaciones por pares, Wilcoxon con ajuste de Holm. Se revisarán manualmente al menos 30 asignaciones dudosas, con taxonomía de casos y cinco ejemplos comentados. Cv/NPMI no se interpretarán como prueba suficiente de interpretabilidad.

## Tecnologías

Python, pandas, requests, scikit-learn, Gensim, BERTopic, Sentence Transformers, UMAP, HDBSCAN, Jupyter/Google Colab y Git. Versiones fijadas en `requirements.txt`.

## Retos, limitaciones y complejidad

Cobertura desigual entre fuentes y años, resúmenes ausentes o heterogéneos, cambios de vocabulario, duplicados y versiones, sesgo hacia publicaciones en inglés, año 2026 incompleto, outliers y dificultad para alinear tópicos no idénticos. Las conclusiones se limitarán al corpus recuperado. **Complejidad estimada: media (M)**, conforme a la clasificación P13.

## Roles principales propuestos (por confirmar)

- **Luis Alfonso Cruz Flores:** recuperación, depuración y ficha de datos.
- **Ángel Sebastián Sierra Oropeza:** implementación y configuración de modelos.
- **Orlando Lomán Córdova:** evaluación, análisis temporal, análisis de errores e integración de redacción.

Los tres integrantes deberán conocer y poder explicar el flujo completo. Los roles se confirmarán de común acuerdo.

## Fuentes técnicas iniciales

OpenAlex API (`https://docs.openalex.org/`); arXiv API (`https://info.arxiv.org/help/api/`); Grootendorst (2022), BERTopic (`https://arxiv.org/abs/2203.05794`); documentación BERTopic de `topics_over_time` (`https://maartengr.github.io/BERTopic/`).
