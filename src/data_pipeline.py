from __future__ import annotations

import json
import os
import random
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import pandas as pd
import requests
import yaml

BASE_DIR = Path(__file__).resolve().parents[1]
OPENALEX_URL = "https://api.openalex.org/works"
ARXIV_URL = "https://export.arxiv.org/api/query"
USER_AGENT = "P13-PLN-Academic-Research/1.0"

NLP_RE = re.compile(
    r"\b(natural language processing|computational linguistics|\bnlp\b|"
    r"language model|large language model|text classification|text mining|"
    r"information extraction|machine translation|sentiment analysis|"
    r"question answering|named entity recognition|entity linking|"
    r"text summarization|document summarization|dialogue system|dialogue generation|"
    r"text generation|tokenization|language understanding|language generation|"
    r"retrieval[- ]augmented generation|information retrieval|neural machine translation|"
    r"speech recognition|coreference resolution|semantic parsing|word embedding|"
    r"transformer model|textual entailment|relation extraction)\b",
    flags=re.IGNORECASE,
)


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    path = Path(path) if path else BASE_DIR / "configs" / "config.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _request_json(session: requests.Session, url: str, params: dict[str, Any],
                  timeout: int, max_retries: int) -> dict[str, Any]:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = session.get(url, params=params, headers=headers, timeout=timeout)
            if response.status_code in (429, 500, 502, 503, 504):
                wait = int(response.headers.get("Retry-After", min(60, 2 ** attempt)))
                time.sleep(max(1, wait))
                continue
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            last_exc = exc
            if attempt == max_retries - 1:
                break
            time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"No fue posible consultar {url}: {last_exc}") from last_exc


def _request_text(session: requests.Session, url: str, params: dict[str, Any],
                  timeout: int, max_retries: int) -> str:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/atom+xml, application/xml, text/xml"}
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = session.get(url, params=params, headers=headers, timeout=timeout)
            if response.status_code in (429, 500, 502, 503, 504):
                wait = int(response.headers.get("Retry-After", min(60, 2 ** attempt)))
                time.sleep(max(1, wait))
                continue
            response.raise_for_status()
            return response.text
        except requests.RequestException as exc:
            last_exc = exc
            if attempt == max_retries - 1:
                break
            time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"No fue posible consultar {url}: {last_exc}") from last_exc


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_title(title: str) -> str:
    title = unicodedata.normalize("NFKD", clean_text(title)).encode("ascii", "ignore").decode("ascii")
    title = re.sub(r"[^a-zA-Z0-9]+", " ", title.lower())
    return re.sub(r"\s+", " ", title).strip()


def normalize_doi(doi: str | None) -> str:
    if not doi:
        return ""
    doi = str(doi).strip().lower()
    doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi)
    doi = doi.removeprefix("doi:").strip()
    return doi


def reconstruct_openalex_abstract(index: dict[str, list[int]] | None) -> str:
    """Reconstruye el texto a partir de abstract_inverted_index de OpenAlex."""
    if not isinstance(index, dict) or not index:
        return ""
    positions: list[tuple[int, str]] = []
    for token, offsets in index.items():
        if not isinstance(offsets, list):
            continue
        for offset in offsets:
            try:
                positions.append((int(offset), str(token)))
            except (TypeError, ValueError):
                continue
    positions.sort(key=lambda pair: pair[0])
    # Si hubiera colisiones de posición, conserva el primer token estable.
    ordered: list[str] = []
    seen_positions: set[int] = set()
    for pos, token in positions:
        if pos not in seen_positions:
            ordered.append(token)
            seen_positions.add(pos)
    return clean_text(" ".join(ordered))


def _source_title(item: dict[str, Any]) -> str:
    location = item.get("primary_location") or {}
    source = location.get("source") or {}
    return clean_text(source.get("display_name", ""))


def openalex_record(item: dict[str, Any]) -> dict[str, Any] | None:
    title = clean_text(item.get("display_name"))
    abstract = reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
    date = clean_text(item.get("publication_date"))
    if not title or not abstract or not date:
        return None
    authorships = item.get("authorships") or []
    authors = [clean_text((a.get("author") or {}).get("display_name")) for a in authorships]
    authors = [a for a in authors if a]
    ids = item.get("ids") or {}
    raw_arxiv = clean_text(ids.get("arxiv", ""))
    arxiv_id = re.sub(r"^https?://arxiv\.org/(abs|pdf)/", "", raw_arxiv).replace(".pdf", "")
    arxiv_id = arxiv_id.split("v")[0]
    primary_location = item.get("primary_location") or {}
    license_obj = primary_location.get("license")
    if isinstance(license_obj, dict):
        license_value = license_obj.get("id", "")
    else:
        license_value = license_obj or ""
    oa = item.get("open_access") or {}
    return {
        "record_id": clean_text(item.get("id")),
        "doi": normalize_doi(item.get("doi")),
        "arxiv_id": arxiv_id,
        "title": title,
        "abstract": abstract,
        "publication_date": date,
        "year": int(item.get("publication_year") or date[:4]),
        "authors": "; ".join(authors),
        "source": "OpenAlex",
        "venue": _source_title(item),
        "url": clean_text(primary_location.get("landing_page_url") or item.get("doi") or item.get("id")),
        "categories": "",
        "work_type": clean_text(item.get("type", "")),
        "license": clean_text(license_value),
        "oa_status": clean_text(oa.get("oa_status", "")),
        "language": "",
    }


def fetch_openalex(config: dict[str, Any], out_path: Path) -> pd.DataFrame:
    c = config["collection"]
    p = config["project"]
    timeout = int(c["request_timeout_seconds"])
    retries = int(c["max_retries"])
    per_page = min(100, int(c["per_page"]))
    pages = int(c["openalex_pages_per_query_year"])
    api_key = os.getenv("OPENALEX_API_KEY", "").strip()
    session = requests.Session()
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for year in p["years"]:
        end_date = p["end_date"] if int(year) == 2026 else f"{year}-12-31"
        for query in c["openalex_queries"]:
            for page in range(1, pages + 1):
                params: dict[str, Any] = {
                    "search": query,
                    "filter": f"from_publication_date:{year}-01-01,to_publication_date:{end_date},has_abstract:true",
                    "sort": "publication_date:desc",
                    "per_page": per_page,
                    "page": page,
                    "select": "id,doi,display_name,publication_date,publication_year,type,authorships,abstract_inverted_index,primary_location,open_access,ids",
                }
                if api_key:
                    params["api_key"] = api_key
                payload = _request_json(session, OPENALEX_URL, params, timeout, retries)
                for item in payload.get("results", []):
                    record = openalex_record(item)
                    if record is None:
                        continue
                    rid = record["record_id"]
                    if rid and rid not in seen_ids:
                        records.append(record)
                        seen_ids.add(rid)
                time.sleep(0.15)

    df = pd.DataFrame(records)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")
    return df


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def fetch_arxiv(config: dict[str, Any], out_path: Path) -> pd.DataFrame:
    c = config["collection"]
    p = config["project"]
    timeout = int(c["request_timeout_seconds"])
    retries = int(c["max_retries"])
    delay = float(c["arxiv_delay_seconds"])
    maximum = int(c["arxiv_max_results_per_year"])
    categories = c["arxiv_categories"]
    session = requests.Session()
    records: list[dict[str, Any]] = []

    for index, year in enumerate(p["years"]):
        end_date = p["end_date"] if int(year) == 2026 else f"{year}-12-31"
        end_compact = end_date.replace("-", "") + "2359"
        start_compact = f"{year}01010000"
        category_query = " OR ".join(f"cat:{cat}" for cat in categories)
        query = f"({category_query}) AND submittedDate:[{start_compact} TO {end_compact}]"
        xml_text = _request_text(session, ARXIV_URL, {
            "search_query": query,
            "start": 0,
            "max_results": maximum,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }, timeout, retries)
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as exc:
            raise RuntimeError(f"Respuesta XML inválida de arXiv para {year}: {exc}") from exc

        for entry in root.iter():
            if _local_name(entry.tag) != "entry":
                continue
            children = {_local_name(child.tag): child for child in list(entry)}
            title = clean_text(children.get("title").text if children.get("title") is not None else "")
            abstract = clean_text(children.get("summary").text if children.get("summary") is not None else "")
            published = clean_text(children.get("published").text if children.get("published") is not None else "")
            identifier = clean_text(children.get("id").text if children.get("id") is not None else "")
            if not title or not abstract or not published:
                continue
            authors = []
            cats = []
            doi = ""
            for child in list(entry):
                name = _local_name(child.tag)
                if name == "author":
                    for sub in list(child):
                        if _local_name(sub.tag) == "name" and sub.text:
                            authors.append(clean_text(sub.text))
                elif name == "category":
                    term = child.attrib.get("term", "")
                    if term:
                        cats.append(term)
                elif name == "doi" and child.text:
                    doi = normalize_doi(child.text)
            arxiv_id = re.sub(r"^https?://arxiv\.org/(abs|pdf)/", "", identifier).replace(".pdf", "")
            arxiv_id = arxiv_id.split("v")[0]
            year_value = int(published[:4])
            records.append({
                "record_id": identifier,
                "doi": doi,
                "arxiv_id": arxiv_id,
                "title": title,
                "abstract": abstract,
                "publication_date": published[:10],
                "year": year_value,
                "authors": "; ".join(authors),
                "source": "arXiv",
                "venue": "arXiv",
                "url": identifier,
                "categories": "; ".join(sorted(set(cats))),
                "work_type": "preprint",
                "license": "CC0 metadata; paper rights depend on record license",
                "oa_status": "",
                "language": "",
            })
        if index < len(p["years"]) - 1:
            time.sleep(delay)

    df = pd.DataFrame(records)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")
    return df


def _merge_records(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    out = dict(a)
    # Conserva el abstracto más largo, pero prefiere metadatos OpenAlex cuando la longitud es similar.
    if len(str(b.get("abstract", ""))) > len(str(out.get("abstract", ""))):
        out["abstract"] = b.get("abstract", "")
    for field in ["doi", "arxiv_id", "authors", "venue", "url", "categories", "work_type", "license", "oa_status"]:
        if not out.get(field) and b.get(field):
            out[field] = b[field]
    sources = set(str(out.get("source", "")).split("|")) | set(str(b.get("source", "")).split("|"))
    out["source"] = "|".join(sorted(s for s in sources if s))
    ids = set(str(out.get("record_id", "")).split("|")) | set(str(b.get("record_id", "")).split("|"))
    out["record_id"] = "|".join(sorted(s for s in ids if s))
    return out


def deduplicate_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplica por DOI, ID arXiv y título-año, resolviendo también colisiones transitivas."""
    merged: list[dict[str, Any] | None] = []
    key_to_index: dict[str, int] = {}

    for row in records:
        title_key = normalize_title(row.get("title", ""))
        keys: list[str] = []
        doi = normalize_doi(row.get("doi", ""))
        arxiv_id = clean_text(row.get("arxiv_id", "")).lower()
        if doi:
            keys.append(f"doi:{doi}")
        if arxiv_id:
            keys.append(f"arxiv:{arxiv_id}")
        if title_key:
            keys.append(f"title:{int(row.get('year', 0))}:{title_key}")

        matches = sorted({key_to_index[key] for key in keys if key in key_to_index})
        if not matches:
            index = len(merged)
            merged.append(dict(row))
        else:
            index = matches[0]
            current = merged[index]
            assert current is not None
            # Une todos los registros ya conectados por alguna clave, no sólo el primero.
            for other_index in matches[1:]:
                other = merged[other_index]
                if other is None:
                    continue
                current = _merge_records(current, other)
                merged[other_index] = None
                for known_key, known_index in list(key_to_index.items()):
                    if known_index == other_index:
                        key_to_index[known_key] = index
            current = _merge_records(current, row)
            merged[index] = current

        for key in keys:
            key_to_index[key] = index

    return [record for record in merged if record is not None]


def detect_language(text: str) -> str:
    try:
        from langdetect import DetectorFactory, detect
        DetectorFactory.seed = 0
        if len(text.split()) < 30:
            return "unknown"
        return detect(text)
    except Exception:
        return "unknown"


def create_corpus(config: dict[str, Any], raw_openalex: Path, raw_arxiv: Path,
                  output_dir: Path) -> dict[str, Any]:
    openalex_rows: list[dict[str, Any]] = []
    arxiv_rows: list[dict[str, Any]] = []
    if raw_openalex.exists():
        openalex_rows = pd.read_csv(raw_openalex).fillna("").to_dict("records")
    if raw_arxiv.exists():
        arxiv_rows = pd.read_csv(raw_arxiv).fillna("").to_dict("records")
    combined = deduplicate_records(openalex_rows + arxiv_rows)
    frame = pd.DataFrame(combined)
    if frame.empty:
        raise RuntimeError("No se obtuvieron registros. Revisa la conexión y las consultas de las API.")

    start = config["project"]["start_date"]
    end = config["project"]["end_date"]
    frame["publication_date"] = pd.to_datetime(frame["publication_date"], errors="coerce")
    frame["year"] = pd.to_numeric(frame["year"], errors="coerce")
    frame = frame.dropna(subset=["publication_date", "year", "title", "abstract"]).copy()
    frame = frame[(frame["publication_date"] >= pd.Timestamp(start)) & (frame["publication_date"] <= pd.Timestamp(end))]
    frame["year"] = frame["year"].astype(int)
    frame["title_norm"] = frame["title"].map(normalize_title)
    frame["language"] = [detect_language(f"{t}. {a}") for t, a in zip(frame["title"], frame["abstract"])]
    frame = frame.drop_duplicates(subset=["year", "title_norm"], keep="first")
    frame = frame[frame["title_norm"].str.len() > 8].copy()
    frame["_search_text"] = frame["title"].astype(str) + ". " + frame["abstract"].astype(str)
    frame = frame[frame["_search_text"].map(lambda value: bool(NLP_RE.search(value)))].copy()
    frame = frame.drop(columns=["_search_text"])
    frame["abstract_word_count"] = frame["abstract"].astype(str).str.split().str.len()
    frame = frame[frame["abstract_word_count"] >= 30].copy()

    # El corpus completo permanece guardado; la comparación principal se realiza sobre el idioma configurado.
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "corpus_all_languages.csv", index=False, encoding="utf-8")
    main = frame[frame["language"] == config["project"]["language_main"]].copy()
    if main.empty:
        raise RuntimeError("No quedaron documentos en el idioma principal. Revisa la detección de idioma o cambia language_main.")

    seed = int(config["project"]["seed"])
    target = int(config["project"]["target_per_year"])
    balanced_parts = []
    for year in config["project"]["years"]:
        group = main[main["year"] == int(year)].sort_values("title_norm").copy()
        if len(group) > target:
            rng = random.Random(seed + int(year))
            chosen = sorted(rng.sample(list(group.index), target))
            group = group.loc[chosen]
        balanced_parts.append(group)
    corpus = pd.concat(balanced_parts, ignore_index=True)
    corpus["doc_id"] = [f"P13-{i:05d}" for i in range(1, len(corpus) + 1)]
    corpus.to_csv(output_dir / "corpus_main.csv", index=False, encoding="utf-8")

    # Piloto de 100: estratificación proporcional por año, sin asumir que es el universo.
    desired = int(config["project"]["pilot_size"])
    year_groups = {int(y): corpus[corpus["year"] == int(y)] for y in config["project"]["years"]}
    pilot_n = min(desired, len(corpus))
    quotas = {year: 0 for year in year_groups}
    if pilot_n:
        exact = {year: pilot_n * len(group) / len(corpus) for year, group in year_groups.items()}
        quotas = {year: int(value) for year, value in exact.items()}
        remaining = pilot_n - sum(quotas.values())
        order = sorted(
            year_groups,
            key=lambda year: (exact[year] - quotas[year], len(year_groups[year])),
            reverse=True,
        )
        for year in order[:remaining]:
            quotas[year] += 1
    pilot_parts = []
    for year, group in year_groups.items():
        quota = min(quotas[year], len(group))
        if quota <= 0:
            continue
        rng = random.Random(seed + 1000 + year)
        picks = rng.sample(list(group.index), quota)
        pilot_parts.append(group.loc[picks])
    pilot = pd.concat(pilot_parts, ignore_index=True) if pilot_parts else corpus.head(0)
    if len(pilot) != pilot_n:
        raise RuntimeError(f"El muestreo piloto produjo {len(pilot)} filas; se esperaban {pilot_n}.")
    pilot.to_csv(output_dir / "pilot_100.csv", index=False, encoding="utf-8")

    # Particiones fijas, estratificadas por año y reproducibles.
    train_rows, val_rows, test_rows = [], [], []
    for year in config["project"]["years"]:
        group = corpus[corpus["year"] == int(year)].sample(frac=1, random_state=seed + int(year))
        n = len(group)
        if n < int(config["project"]["min_documents_per_year"]):
            raise RuntimeError(f"Año {year}: sólo {n} documentos. Se requieren al menos {config['project']['min_documents_per_year']} para particionar.")
        n_val = max(1, round(n * float(config["experiment"]["validation_fraction"])))
        n_test = max(1, round(n * float(config["experiment"]["test_fraction"])))
        n_train = n - n_val - n_test
        if n_train < 2:
            raise RuntimeError(f"Año {year}: no hay suficientes registros para train/validation/test.")
        train_rows.append(group.iloc[:n_train])
        val_rows.append(group.iloc[n_train:n_train + n_val])
        test_rows.append(group.iloc[n_train + n_val:])
    train = pd.concat(train_rows, ignore_index=True).assign(split="train")
    val = pd.concat(val_rows, ignore_index=True).assign(split="validation")
    test = pd.concat(test_rows, ignore_index=True).assign(split="test")
    for name, part in [("train", train), ("validation", val), ("test", test)]:
        part.to_csv(output_dir / f"{name}.csv", index=False, encoding="utf-8")

    # Comprobaciones de integridad y manifiesto de extracción.
    ids = [set(part["doc_id"]) for part in [train, val, test]]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "Hay fuga entre particiones."
    meta = {
        "extraction_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "period": {"start": start, "end": end},
        "sources": ["OpenAlex API", "arXiv API"],
        "raw_openalex_records": len(openalex_rows),
        "raw_arxiv_records": len(arxiv_rows),
        "deduplicated_records_before_filters": len(combined),
        "all_languages_after_filters": len(frame),
        "main_language": config["project"]["language_main"],
        "main_corpus_size": len(corpus),
        "pilot_size_actual": len(pilot),
        "pilot_year_distribution": pilot.groupby("year").size().astype(int).to_dict(),
        "metadata_missingness_after_required_filters": {
            field: int((frame[field].isna() | frame[field].astype(str).str.strip().eq("")).sum())
            for field in ["doi", "arxiv_id", "authors", "venue", "url", "categories", "license", "oa_status"]
            if field in frame.columns
        },
        "retrieval_queries": config["collection"]["openalex_queries"],
        "arxiv_categories": config["collection"]["arxiv_categories"],
        "year_distribution_all_languages": frame.groupby("year").size().astype(int).to_dict(),
        "year_distribution_main": corpus.groupby("year").size().astype(int).to_dict(),
        "language_distribution": frame.groupby("language").size().astype(int).to_dict(),
        "source_distribution": corpus.groupby("source").size().astype(int).to_dict(),
        "split_sizes": {"train": len(train), "validation": len(val), "test": len(test)},
        "seed": seed,
        "deduplication": ["DOI normalizado", "ID arXiv", "título normalizado + año"],
        "notes": [
            "La extracción debe repetirse y la fecha UTC debe conservarse en la entrega.",
            "La muestra piloto de 100 registros no representa por sí sola el universo.",
            "2026 termina el 24 de noviembre; se trata como año parcial en las tendencias.",
            "La muestra principal está limitada al idioma configurado para facilitar comparabilidad léxica.",
        ],
    }
    with (output_dir / "data_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def fetch_all(config: dict[str, Any], root: Path = BASE_DIR) -> dict[str, Any]:
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    print("[1/2] Consultando OpenAlex...")
    oa = fetch_openalex(config, raw_dir / "openalex_raw.csv")
    print(f"OpenAlex: {len(oa)} registros descargados.")
    print("[2/2] Consultando arXiv...")
    ax = fetch_arxiv(config, raw_dir / "arxiv_raw.csv")
    print(f"arXiv: {len(ax)} registros descargados.")
    return create_corpus(config, raw_dir / "openalex_raw.csv", raw_dir / "arxiv_raw.csv", root / "data" / "processed")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Extracción y curación de datos OpenAlex + arXiv para P13.")
    parser.add_argument("--config", type=Path, default=BASE_DIR / "configs" / "config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    manifest = fetch_all(config)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
