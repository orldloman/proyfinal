# Guion de exposición — 15 minutos

**Proyecto:** Identificación y evolución de temas emergentes en la literatura científica sobre PLN (2020–2026).  
**Equipo:** Luis Alfonso Cruz Flores, Ángel Sebastián Sierra Oropeza y Orlando Lomán Córdova.

> Este guion está preparado para defender el diseño y los resultados sólo cuando estos se hayan ejecutado. En la versión actual no se incluyen resultados cuantitativos porque no existe todavía una extracción real ejecutada en el entorno de trabajo. No sustituyan ese apartado con cifras estimadas.

## Distribución del tiempo

| Diapositiva | Tiempo | Expositor sugerido |
|---|---:|---|
| 1. Título | 0:30 | Luis |
| 2. Problema | 1:00 | Luis |
| 3. Brecha y trabajos relacionados | 1:15 | Luis |
| 4. Pregunta e hipótesis | 1:00 | Orlando |
| 5. Corpus y fuentes | 1:15 | Luis |
| 6. Pipeline | 1:15 | Luis |
| 7. Modelos comparados | 1:30 | Ángel |
| 8. Coherencia y estabilidad | 1:15 | Orlando |
| 9. Evolución temporal | 1:00 | Orlando |
| 10. Diseño experimental y estadística | 1:15 | Ángel |
| 11. Auditoría y análisis de errores | 1:00 | Orlando |
| 12. Limitaciones y validez | 1:00 | Orlando |
| 13. Resultados y conclusión | 1:00 | Los tres |
| 14. Demostración y cierre | 0:45 | Ángel |
| **Total** | **15:00** | |

## Notas por diapositiva

### 1. Título
Presentar el problema como una investigación aplicada de PLN. El objetivo no es construir una interfaz, sino comparar métodos de modelado de tópicos sobre literatura científica con un procedimiento reproducible.

### 2. Problema
Explicar que la literatura está distribuida entre revistas, congresos y repositorios. La lectura manual es útil, pero no permite comparar con facilidad cambios en vocabulario y frecuencia temática a lo largo de siete años. El análisis se limita a títulos y resúmenes, no al texto completo.

### 3. Brecha y estado del arte
Nombrar el baseline clásico LDA; justificar NMF como otra alternativa léxica; explicar que BERTopic introduce embeddings y clustering. Recordar que las métricas automáticas no garantizan interpretabilidad y que la estabilidad es otra dimensión. Mencionar que existen trabajos temporales sobre otros corpus, pero el corpus de interés aquí es literatura de PLN.

### 4. Pregunta e hipótesis
Leer la pregunta principal. La hipótesis plantea que BERTopic puede obtener mejor coherencia o estabilidad, pero no se asume que vaya a ganar. La conclusión dependerá de métricas, semillas y revisión humana.

### 5. Corpus y fuentes
OpenAlex será la fuente bibliográfica principal y arXiv una fuente complementaria. Ventana exacta: 1 de enero de 2020 a 24 de noviembre de 2026. Los cien registros iniciales son sólo un piloto. Se informará la cobertura real y se tratará 2026 como año parcial.

### 6. Pipeline
Recuperación por consultas y año; reconstrucción de abstracts de OpenAlex; filtrado; deduplicación; detección de idioma; muestra y particiones. Explicar que las particiones se estratifican por año y que se verifica que no compartan identificadores.

### 7. Modelos
LDA usa conteos de palabras y actúa como baseline. NMF usa TF–IDF y representa una alternativa de factorización. BERTopic combina embeddings, UMAP, HDBSCAN y c-TF-IDF. BERTopic no se presenta como un cuarto algoritmo temporal distinto; `topics_over_time` describe cómo cambia la representación léxica de clusters globales por periodo.

### 8. Métricas
Cv y NPMI valoran coherencia de términos a partir de coocurrencia. La estabilidad se calcula entre pares de semillas con Jaccard y emparejamiento húngaro, penalizando tópicos sin pareja. Ninguna de estas métricas sustituye una revisión humana.

### 9. Evolución temporal
La frecuencia relativa por tópico se calcula dentro de cada año. La tendencia de emergencia se estudia en años completos 2020–2025; 2026 se reporta de manera descriptiva porque la ventana termina el 24 de noviembre. Una tendencia ascendente es un candidato, no prueba novedad ni relevancia.

### 10. Diseño y estadística
Cinco semillas: 13, 21, 42, 87 y 2026. Se comparan los mismos modelos bajo la misma partición. Por ser corridas apareadas por semilla, la prueba global es Friedman y las comparaciones por pares Wilcoxon con corrección de Holm. Se aclara que cinco semillas ofrecen potencia estadística limitada.

### 11. Auditoría
Se revisarán al menos treinta asignaciones dudosas: confianza baja, outliers y casos elegidos aleatoriamente. El equipo definirá categorías a partir de los casos observados y comentará cinco ejemplos. No se inventan etiquetas de verdad de terreno.

### 12. Limitaciones
Cobertura no exhaustiva; sesgo hacia inglés; resúmenes variables; cambios de indexación; preprints y versiones; año 2026 incompleto; limitaciones de Cv/NPMI; sensibilidad de UMAP/HDBSCAN; cinco semillas. Las conclusiones sólo se aplican al corpus obtenido.

### 13. Resultados y conclusión
**Antes de la exposición final:** sustituir esta nota por una tabla real que contenga media ± desviación estándar, estabilidad, prueba estadística, resultados test y análisis de sensibilidad. Responder la pregunta sin asumir superioridad de ningún modelo. Mostrar por lo menos un tópico con términos, documentos y cambio anual, y cinco ejemplos de auditoría.

### 14. Demo y cierre
Introducir un título y resumen nuevos, ajenos al corpus, y mostrar la asignación de cada modelo y sus términos principales. Cerrar enfatizando reproducibilidad, límites y trabajo futuro.

## Cinco preguntas técnicas para preparar

1. **¿Por qué comparar NMF además de LDA y BERTopic?** LDA es el baseline probabilístico; NMF aporta un contraste léxico con TF–IDF y factoriza la matriz de documentos sin asumir la misma formulación probabilística. BERTopic permite contrastar con representaciones semánticas contextuales.
2. **¿Por qué no usar sólo Cv para elegir el mejor modelo?** Cv y NPMI no son equivalentes a interpretabilidad; pueden favorecer modelos distintos y deben complementarse con estabilidad y revisión humana.
3. **¿Qué mide realmente `topics_over_time`?** Obtiene representaciones temporales para tópicos globales previamente descubiertos; no vuelve a agrupar documentos en clusters independientes por cada año.
4. **¿Por qué Friedman y Wilcoxon?** Las mismas semillas se usan en todos los modelos, así que las observaciones están apareadas; las pruebas para muestras independientes no reflejan ese diseño.
5. **¿Por qué no comparar 2026 directamente con 2025?** El periodo acaba el 24 de noviembre de 2026; ese año está incompleto y los conteos absolutos no son comparables con años completos.

## Guion breve de demostración (5 minutos)

1. Mostrar el README y la configuración con fecha, fuentes, semillas y parámetros.
2. Abrir el manifiesto del corpus y enseñar la distribución real por año/fuente/idioma, una vez descargado.
3. Abrir una tabla de tópicos y explicar sus palabras principales y su coherencia.
4. Ejecutar `demo_new_document.py` con el texto nuevo acordado para la demostración.
5. Señalar dónde están guardadas las predicciones, resultados, figura temporal y auditoría humana.

No hacer la demostración con los mismos registros del conjunto de prueba ni con una predicción fabricada.
