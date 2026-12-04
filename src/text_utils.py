from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Iterable

import pandas as pd
import yaml
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

BASE_DIR = Path(__file__).resolve().parents[1]


def load_config(path: Path | str | None = None) -> dict:
    path = Path(path) if path else BASE_DIR / "configs" / "config.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_document(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text or ""))
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\bdoi\s*:\s*\S+", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text: str, config: dict) -> list[str]:
    p = config["preprocessing"]
    min_len = int(p["min_token_length"])
    stopwords = set(ENGLISH_STOP_WORDS) | set(p.get("extra_stopwords", []))
    # Se conservan siglas y vocabulario técnico; se excluyen signos aislados y palabras funcionales.
    tokens = re.findall(r"(?u)\b[a-zA-Z][a-zA-Z0-9_+.-]*\b", normalize_document(text).lower())
    result = []
    for token in tokens:
        token = token.strip(".+-")
        if len(token) >= min_len and token not in stopwords and not token.isdigit():
            result.append(token)
    return result


def document_text(title: str, abstract: str) -> str:
    # El título se repite una vez para darle peso leve frente al resumen, sin duplicar el documento.
    return normalize_document(f"{title}. {title}. {abstract}")


def read_split(path: Path, config: dict) -> tuple[pd.DataFrame, list[str], list[list[str]]]:
    frame = pd.read_csv(path).fillna("")
    docs = [document_text(t, a) for t, a in zip(frame["title"], frame["abstract"])]
    tokens = [tokenize(doc, config) for doc in docs]
    return frame, docs, tokens


def ensure_token_count(tokens: Iterable[list[str]], minimum: int = 3) -> None:
    bad = [i for i, row in enumerate(tokens) if len(row) < minimum]
    if bad:
        raise ValueError(f"{len(bad)} documentos quedaron con menos de {minimum} tokens; ejemplos de índices: {bad[:10]}")
