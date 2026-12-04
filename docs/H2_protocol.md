# H2 - Protocolo metodológico del proyecto P13

## Instituto Politécnico Nacional - UPIIT
**Programa:** Licenciatura en Ciencia de Datos  
**Asignatura:** Procesamiento de Lenguaje Natural  
**Docente:** Ricardo Ramos Aguilar  
**Equipo:** Luis Alfonso Cruz Flores; Ángel Sebastián Sierra Oropeza; Orlando Lomán Córdova  
**Periodo de análisis:** 2020-01-01 a 2026-11-24  
**Fecha de protocolo:** 3 de diciembre de 2026

## 1. Título

**Evolución temporal y estabilidad de temas en la literatura científica sobre Procesamiento de Lenguaje Natural (2020-2026): comparación de LDA, NMF y BERTopic.**

## 2. Problema, motivación y brecha

La producción científica relacionada con Procesamiento de Lenguaje Natural (PLN) se distribuye entre artículos de revista, publicaciones de congresos y preprints. El aumento y la dispersión de este material dificultan reconocer líneas temáticas, medir cambios en su vocabulario y distinguir una tendencia sostenida de una variación puntual. La lectura individual aporta profundidad, pero no sustituye una revisión sistemática de una colección amplia.

LDA constituye una referencia probabilística para descubrir mezclas de temas en documentos (Blei et al., 2003); los modelos dinámicos extienden ese marco al cambio temporal (Blei y Lafferty, 2006). BERTopic construye representaciones semánticas con embeddings, agrupa documentos y representa clusters mediante c-TF-IDF (Grootendorst, 2022). Trabajos recientes han estudiado embeddings contextualizados para mejorar la coherencia (Bianchi et al., 2021), han advertido que las métricas automáticas de coherencia no siempre coinciden con juicios humanos (Hoyle et al., 2021), y han recomendado combinar índices cuantitativos con validación humana (Meaney et al., 2023). La estabilidad entre inicializaciones es otra propiedad independiente de la coherencia (Marani y Baumer, 2024; Koltcov et al., 2024).

En literatura científica, Guillén-Pacho et al. (2025) comparan DTM, Dynamic Embedded Topic Model y BERTopic sobre CORD-19; Raman et al. (2024) aplican BERTopic al estudio de aplicaciones de IA. Estos trabajos justifican el análisis temporal y el uso de representaciones semánticas, pero sus corpus y objetivos no son idénticos al presente estudio. La brecha operativa que se aborda es construir un corpus recuperable de literatura de PLN para 2020-2026 y comparar, bajo un mismo protocolo, LDA, NMF y BERTopic, midiendo coherencia, variabilidad entre semillas, evolución anual y revisión humana de asignaciones dudosas.

## 3. Pregunta de investigación

¿En qué medida BERTopic, complementado con representaciones temporales por año, identifica temas de investigación en la literatura de PLN con coherencia, estabilidad entre semillas e interpretabilidad comparables o superiores a LDA y NMF, y qué temas muestran un aumento de frecuencia relativa entre 2020 y 2025?

La pregunta se divide en cuatro dimensiones: (a) coherencia temática cuantitativa; (b) estabilidad de los tópicos entre inicializaciones; (c) evolución de la frecuencia relativa y de los términos por año; y (d) interpretabilidad mediante revisión humana. No se presupone que BERTopic supere a los otros métodos.

## 4. Objetivos

### Objetivo general

Identificar y caracterizar la evolución de los temas de investigación en PLN entre el 1 de enero de 2020 y el 24 de noviembre de 2026, mediante la comparación experimental de LDA, NMF y BERTopic, con evaluación de coherencia, estabilidad entre semillas, evolución temporal e interpretabilidad humana.

### Objetivos específicos

1. Recuperar y documentar registros académicos de OpenAlex y arXiv con título y resumen disponibles, aplicar filtros temporales y temáticos y deduplicar por DOI, identificador o título normalizado.
2. Construir un corpus piloto de hasta 100 registros y un corpus principal ampliado, estratificado por año, con ficha de datos, manifiesto de extracción y particiones disjuntas.
3. Implementar LDA como baseline, NMF como alternativa léxica y BERTopic como alternativa contextual, bajo la misma colección y partición.
4. Estimar la coherencia Cv y NPMI, la estabilidad de los términos entre cinco semillas y la sensibilidad ante parámetros principales.
5. Analizar las frecuencias relativas anuales y las representaciones `topics_over_time` de BERTopic, identificando candidatos emergentes con una definición explícita.
6. Revisar manualmente al menos 30 asignaciones dudosas, documentar una taxonomía de errores y evaluar la interpretabilidad de los tópicos.
7. Entregar un pipeline reproducible, resultados regenerables, artículo LNCS, bitácora de IA y evidencia de contribuciones.

## 5. Hipótesis

- **H1 (coherencia):** BERTopic obtendrá una coherencia Cv y/o NPMI mayor que LDA y NMF. Se trata de una hipótesis direccional, no de un resultado supuesto.
- **H2 (estabilidad):** la similitud Jaccard de tópicos emparejados entre semillas de BERTopic será comparable o mayor que la de LDA y NMF.
- **H3 (evolución):** el análisis anual permitirá identificar tópicos con una tendencia ascendente de frecuencia relativa durante 2020-2025 y cambios de vocabulario asociados.
- **H0:** no se observarán diferencias estadísticamente detectables entre los modelos en las métricas de coherencia, bajo el protocolo fijado.

## 6. Datos y ficha de datos

### 6.1 Fuentes

- **OpenAlex Works API:** fuente principal de metadatos bibliográficos. Endpoint `https://api.openalex.org/works`.
- **arXiv API:** fuente complementaria de metadata Atom, consulta principal sobre `cs.CL`. Endpoint `https://export.arxiv.org/api/query`.

### 6.2 Campos y unidad de análisis

Título, resumen, fecha/año, autores, DOI o identificador, fuente/venue, URL, categorías y licencia declarada cuando esté disponible. La unidad de análisis es el trabajo académico deduplicado. Los resúmenes de OpenAlex se reconstruyen ordenando por posición las palabras de `abstract_inverted_index`.

### 6.3 Inclusión, exclusión y deduplicación

Se incluyen trabajos fechados dentro del periodo, con título y resumen de al menos 30 palabras, relacionados con PLN mediante consultas de recuperación y una revisión léxica programada. Se excluyen registros sin resumen o fuera de ventana. La deduplicación utiliza: DOI normalizado; ID arXiv; título normalizado + año. Las versiones con metadatos complementarios se consolidan sin eliminar la procedencia de ambas fuentes.

El corpus principal se filtra a inglés para alinear los recursos léxicos con el embedding `all-MiniLM-L6-v2`; se conserva el corpus de todos los idiomas detectados y se informa la distribución. Esta decisión reduce la cobertura multilingüe y se trata como sesgo, no como neutralidad.

### 6.4 Tamaño y muestreo

Los 100 registros solicitados en H1 constituyen un piloto de disponibilidad, calidad y pertinencia; no representan el universo. Para la comparación principal, el objetivo operativo es hasta 150 documentos por año (máximo teórico 1,050). Si no se alcanza, se reportará el tamaño real por año y fuente, sin imputar ni simular registros. El muestreo anual utiliza semilla fija 2026.

### 6.5 Particularidad de 2026

La ventana termina el 24 de noviembre de 2026. Por tanto, 2026 es parcial. Los conteos absolutos de 2026 se presentan descriptivamente y no se comparan como si fueran el total anual. La pendiente exploratoria de emergencia utiliza los años completos 2020-2025; 2026 se presenta por separado.

## 7. Preparación del texto

1. Unificar Unicode, retirar URLs y espacios anómalos, conservar acrónimos y términos técnicos.
2. Concatenar el título con el resumen, ponderando el título mediante una repetición controlada.
3. Tokenizar con expresión regular y eliminar stopwords generales y una lista pequeña de boilerplate académico.
4. Aplicar el mismo tokenizador controlado a LDA, NMF, BERTopic y al cálculo de coherencia. Los embeddings de BERTopic se calculan sobre el texto normalizado original para conservar el contexto semántico.
5. Usar unigramas en la comparación principal para que los términos puedan evaluarse de forma homogénea con Gensim; conservar tokens y texto originales.
6. Registrar documentos excluidos y la distribución de longitud, año, fuente e idioma.

No se aplicará stemming agresivo ni lematización que pueda borrar diferencias entre nombres de arquitecturas o tareas. BERTopic conserva el texto normalizado para embeddings y utiliza el tokenizador controlado en su vectorizador c-TF-IDF.

## 8. Diseño experimental y modelos

Se hace una partición fija estratificada por año: 70% train, 15% validation y 15% test. Los identificadores se verifican para garantizar que las particiones sean disjuntas. Los modelos se ajustan sobre train; validation se utiliza para sensibilidad y contraste; test se reserva para la evaluación final y se transforma una sola vez después de fijar parámetros.

| Componente | Configuración de referencia | Función |
|---|---|---|
| LDA | K=10; batch; 30 iteraciones; semilla variable | Baseline probabilístico |
| NMF | TF-IDF; K=10; NNDSVDA; 400 iteraciones | Alternativa de factorización |
| BERTopic | `all-MiniLM-L6-v2`; UMAP 15 vecinos, 5 componentes, distancia coseno; HDBSCAN `min_cluster_size=10`, `min_samples=1`; c-TF-IDF | Alternativa contextual |
| BERTopic temporal | `topics_over_time` sobre las asignaciones del modelo global | Describir vocabulario por año |

Las cinco semillas son 13, 21, 42, 87 y 2026. Se reporta cada corrida, media y desviación estándar. La sensibilidad se ejecuta sólo con validation: K=8, 10 y 12 para LDA/NMF; tamaño mínimo de tópico 5, 10 y 15 para BERTopic.

## 9. Métricas y pruebas

### 9.1 Coherencia Cv y NPMI

Se utiliza `gensim.models.CoherenceModel` con `coherence='c_v'` y `coherence='c_npmi'`. Para cada modelo se calcula la media de coherencia sobre sus tópicos con términos presentes en el vocabulario de referencia. Los resultados de validation se reportan por semilla; el conjunto de prueba se usa una sola vez en el cierre. Cv y NPMI miden asociación/coocurrencia léxica y no reemplazan la revisión de significado.

### 9.2 Estabilidad

Cada tópico se representa por sus 15 términos principales. Para cada par de corridas se calcula Jaccard; el algoritmo húngaro maximiza la similitud de emparejamientos uno-a-uno. La estabilidad agregada se calcula como la suma de similitudes emparejadas dividida por el número máximo de tópicos en las dos corridas, penalizando tópicos sin pareja. Se reportan además número de tópicos y tópicos no emparejados.

### 9.3 Estadística

Como cada modelo se ejecuta con las mismas cinco semillas sobre el mismo corpus y particiones, las observaciones están apareadas por semilla. Se utilizará Friedman para la comparación global de tres modelos y Wilcoxon de rangos con signo para los contrastes por pares, con corrección de Holm. Se reportarán estadístico, p sin ajustar y ajustada, número de pares y diferencias descriptivas por semilla. Cinco semillas implican baja potencia; el resultado se interpreta con cautela, junto con la media, desviación estándar y estabilidad.

### 9.4 Evolución y temas emergentes

Para cada modelo, la frecuencia relativa se define como:

\[
 f_{k,y}=\frac{n(\text{documentos asignados al tópico }k\text{ en el año }y)}
 {n(\text{documentos asignados a tópicos en el año }y)}.
\]

Se excluyen outliers (-1) del denominador y se informa por separado su proporción por año. Si un tópico no recibe asignaciones en un año del periodo 2020-2025, su frecuencia se registra como cero y no como dato faltante. Para los años completos 2020-2025, un tópico se marca como **candidato emergente** cuando su pendiente lineal de frecuencia relativa es positiva y su media de 2023-2025 supera su media de 2020-2022. Esta regla es exploratoria y no prueba novedad científica. Se inspeccionan los documentos representativos y los términos por año. La representación temporal se calcula con `topics_over_time`; sus clusters subyacentes son globales.

### 9.5 Interpretabilidad y análisis de errores

Dos integrantes revisan de forma independiente los tópicos principales y completan etiqueta, puntuación de interpretabilidad y comentarios en `topic_interpretability_review.csv`. Se informa acuerdo y discrepancias. Además, se revisan al menos 30 asignaciones dudosas extraídas de test, sin usar etiquetas de test para reajustar el modelo. La taxonomía final debe basarse en la evidencia; categorías iniciales sugeridas: tópico mixto, tópico excesivamente general, tópico demasiado específico, outlier legítimo, falta de contexto, metadato defectuoso y asignación semánticamente incorrecta. Se comentan al menos cinco casos concretos.

## 10. Reproducibilidad

El repositorio contiene configuración YAML, dependencias con versiones, extracción mediante APIs, separación de etapas, semilla fija, registro de fechas y distribuciones, CSV de resultados, figuras generadas desde código y notebook de orquestación. `python run_all.py --stage all` regenera el pipeline desde la extracción. Las ejecuciones y versiones de paquetes deben quedar registradas; la clave de OpenAlex se mantiene fuera del repositorio.

## 11. Riesgos y amenazas a la validez

- **Cobertura:** OpenAlex y arXiv no contienen toda la literatura, y sus criterios de indexación difieren.
- **Idioma:** el análisis principal inglés infrarepresenta publicaciones en español y otros idiomas.
- **Resumen:** ausencia, extensión desigual y calidad heterogénea de resúmenes; el resumen no equivale al artículo completo.
- **Versiones:** arXiv puede indexar preprints y OpenAlex versiones publicadas; la deduplicación no siempre resuelve versiones con títulos o metadatos distintos.
- **Temporalidad:** 2026 es un periodo incompleto y las variaciones de cobertura por año pueden imitar tendencias.
- **Validez de constructo:** Cv/NPMI no miden por sí solas interpretabilidad ni novedad; la frecuencia no equivale a impacto o importancia.
- **Modelos:** los embeddings y UMAP pueden introducir sesgos; HDBSCAN puede marcar documentos como outliers; LDA/NMF fijan K.
- **Estabilidad:** Jaccard de términos no captura todas las similitudes semánticas; el resultado depende del número de palabras principales.
- **Estadística:** cinco semillas ofrecen potencia limitada y las métricas de tópicos no son completamente independientes.

## 12. Reparto de trabajo

- **Luis Alfonso Cruz Flores:** responsable principal de recopilación, ficha de datos, bitácora de consultas y verificación de fuentes.
- **Ángel Sebastián Sierra Oropeza:** responsable principal de implementación de modelos, configuración y ejecución reproducible.
- **Orlando Lomán Córdova:** responsable principal de evaluación, análisis temporal, análisis de errores e integración de redacción.

Roles propuestos de acuerdo con H1; deben confirmarse por los tres integrantes. Cada miembro debe poder explicar el pipeline completo y presentar commits verificables.

## 13. Estado de aprobación

El instructivo de la asignatura indica que no debe iniciarse el desarrollo sin aprobación de H1 y H2. Este documento es una propuesta metodológica preparada para revisión del docente; no acredita por sí mismo que ya exista aprobación. La ejecución final debe ajustarse a las observaciones de Ricardo Ramos Aguilar.

## 14. Referencias clave

Las referencias completas y verificadas se encuentran en `references.bib`. Entre las más relevantes: Blei et al. (2003); Blei y Lafferty (2006); Röder et al. (2015); Bianchi et al. (2021); Hoyle et al. (2021); Grootendorst (2022); Meaney et al. (2023); Marani y Baumer (2024); Koltcov et al. (2024); Guillén-Pacho et al. (2025).
