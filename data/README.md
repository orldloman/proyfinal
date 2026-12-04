# Datos y ficha de datos

## Fuentes

1. **OpenAlex Works API** (`https://api.openalex.org/works`): fuente bibliográfica principal. Se conservan metadatos de identificación y descubrimiento. Los resúmenes se reconstruyen desde `abstract_inverted_index` ordenando cada token por posición.
2. **arXiv API** (`https://export.arxiv.org/api/query`): fuente complementaria, consulta principal sobre la categoría `cs.CL` (Computational Linguistics). Se usa metadata del feed Atom; no se descargan PDFs.

## Ventana y variables

- Periodo de publicación: 2020-01-01 a 2026-11-24.
- Campos: `record_id`, `doi`, `arxiv_id`, `title`, `abstract`, `publication_date`, `year`, `authors`, `source`, `venue`, `url`, `categories`, `work_type`, `license`, `oa_status`, `language`, `title_norm`, `abstract_word_count`, `doc_id` y `split`.
- Unidad de análisis: un trabajo académico identificado por DOI, identificador arXiv o título normalizado-año.

## Filtros

Título y resumen presentes; resumen de al menos 30 palabras; fecha dentro del periodo; coincidencia con vocabulario de PLN/computación lingüística; deduplicación por DOI, ID arXiv y título normalizado-año. La detección de idioma se registra. El corpus principal se restringe al inglés para que los modelos léxicos y el modelo de embeddings seleccionado sean comparables; se conserva el conjunto multilingüe para informar la exclusión.

## Licencias y uso

OpenAlex declara que su metadata se distribuye bajo CC0. arXiv declara que la metadata descriptiva expuesta por sus APIs tiene licencia CC0; los documentos completos pueden tener licencias individuales distintas. El proyecto utiliza títulos/resúmenes para análisis académico y no redistribuye PDFs ni archivos fuente de los trabajos. Siempre se conserva el enlace a la fuente original. La ficha de licencia no debe inferir una licencia de texto completo a partir del mero hecho de que haya un registro en OpenAlex o arXiv.

## Representatividad y limitaciones

La búsqueda depende de las expresiones y categorías consultadas, de la cobertura de cada índice y de la disponibilidad del resumen. OpenAlex puede representar versiones publicadas y arXiv preprints; puede haber diferencias de fecha y versiones. El muestreo por año controla parcialmente la desproporción temporal, pero no elimina sesgos de cobertura. La muestra piloto de 100 es sólo un piloto. 2026 termina el 24 de noviembre y debe tratarse como año parcial.

## Archivos generados

No se distribuyen registros inventados. Tras `python run_all.py --stage fetch`, los CSV y `data_manifest.json` se generan aquí. El manifiesto guarda fecha UTC, consultas, cantidades, distribuciones por idioma/año/fuente y tamaños de partición. Antes de la entrega, exportar también una copia del manifiesto a PDF o anexarlo al artículo.
