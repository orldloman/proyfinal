from __future__ import annotations

import itertools
import json
import random
import warnings
from functools import partial
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import linear_sum_assignment
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .text_utils import document_text, tokenize

BASE_DIR = Path(__file__).resolve().parents[1]


def load_config(path: Path | str | None = None) -> dict:
    path = Path(path) if path else BASE_DIR / "configs" / "config.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_gensim_coherence(topic_words: list[list[str]], reference_tokens: list[list[str]]) -> dict[str, float]:
    from gensim.corpora import Dictionary
    from gensim.models import CoherenceModel

    usable = [list(dict.fromkeys([w for w in topic if w])) for topic in topic_words if topic]
    texts = [t for t in reference_tokens if len(t) >= 3]
    if not usable or len(texts) < 5:
        return {"cv": float("nan"), "npmi": float("nan")}
    dictionary = Dictionary(texts)
    filtered = [[w for w in topic if w in dictionary.token2id] for topic in usable]
    filtered = [topic for topic in filtered if len(topic) >= 3]
    if not filtered:
        return {"cv": float("nan"), "npmi": float("nan")}
    scores: dict[str, float] = {}
    for metric, key in [("c_v", "cv"), ("c_npmi", "npmi")]:
        try:
            cm = CoherenceModel(topics=filtered, texts=texts, dictionary=dictionary,
                                coherence=metric, processes=1, topn=15)
            scores[key] = float(cm.get_coherence())
        except Exception as exc:
            warnings.warn(f"No se pudo calcular {metric}: {exc}")
            scores[key] = float("nan")
    return scores


def _make_vectorizer(kind: str, config: dict):
    pp = config["preprocessing"]
    common = {
        "ngram_range": (int(pp["ngram_min"]), int(pp["ngram_max"])),
        "min_df": int(pp["min_df"]),
        "max_df": float(pp["max_df"]),
        "max_features": int(pp["max_features"]),
        # Usa exactamente la misma tokenización y stopwords que la coherencia Gensim.
        "tokenizer": partial(tokenize, config=config),
        "token_pattern": None,
        "lowercase": False,
    }
    if kind == "lda":
        return CountVectorizer(**common)
    return TfidfVectorizer(sublinear_tf=True, norm="l2", **common)


def fit_lda(train_docs: list[str], seed: int, config: dict, n_topics: int | None = None):
    n_topics = int(n_topics or config["experiment"]["n_topics"])
    vectorizer = _make_vectorizer("lda", config)
    X = vectorizer.fit_transform(train_docs)
    model = LatentDirichletAllocation(
        n_components=n_topics,
        max_iter=int(config["experiment"]["max_iter_lda"]),
        learning_method="batch",
        random_state=int(seed),
        n_jobs=-1,
        evaluate_every=-1,
    )
    model.fit(X)
    return model, vectorizer


def fit_nmf(train_docs: list[str], seed: int, config: dict, n_topics: int | None = None):
    n_topics = int(n_topics or config["experiment"]["n_topics"])
    vectorizer = _make_vectorizer("nmf", config)
    X = vectorizer.fit_transform(train_docs)
    model = NMF(
        n_components=n_topics,
        init="nndsvda",
        solver="cd",
        beta_loss="frobenius",
        max_iter=int(config["experiment"]["max_iter_nmf"]),
        random_state=int(seed),
    )
    model.fit(X)
    return model, vectorizer


def fit_bertopic(train_docs: list[str], seed: int, config: dict,
                 train_embeddings: np.ndarray | None = None,
                 min_topic_size: int | None = None,
                 embedding_model: Any | None = None):
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from umap import UMAP

    exp = config["experiment"]
    u = exp["umap"]
    h = exp["hdbscan"]
    min_topic_size = int(min_topic_size or exp["bertopic_min_topic_size"])
    umap_model = UMAP(
        n_neighbors=int(u["n_neighbors"]),
        n_components=int(u["n_components"]),
        min_dist=float(u["min_dist"]),
        metric=str(u["metric"]),
        random_state=int(seed),
        transform_seed=int(seed),
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_topic_size,
        min_samples=int(h["min_samples"]),
        metric=str(h["metric"]),
        prediction_data=True,
    )
    vectorizer_model = CountVectorizer(
        ngram_range=(1, 1),
        min_df=max(2, int(config["preprocessing"]["min_df"])),
        max_df=float(config["preprocessing"]["max_df"]),
        max_features=int(config["preprocessing"]["max_features"]),
        tokenizer=partial(tokenize, config=config),
        token_pattern=None,
        lowercase=False,
    )
    model = BERTopic(
        embedding_model=embedding_model or exp["embedding_model"],
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        min_topic_size=min_topic_size,
        calculate_probabilities=True,
        verbose=False,
    )
    topics, probabilities = model.fit_transform(train_docs, embeddings=train_embeddings)
    return model, np.asarray(topics), probabilities


def _probability_max(probabilities: Any, length: int) -> np.ndarray:
    if probabilities is None:
        return np.full(length, np.nan)
    arr = np.asarray(probabilities)
    if arr.ndim == 2 and arr.shape[0] == length:
        return np.max(arr, axis=1)
    if arr.ndim == 1 and len(arr) == length:
        return arr.astype(float)
    return np.full(length, np.nan)


def _top_words_from_components(model: Any, vectorizer: Any, top_n: int) -> dict[int, list[str]]:
    vocab = np.asarray(vectorizer.get_feature_names_out())
    words: dict[int, list[str]] = {}
    for topic_id, weights in enumerate(model.components_):
        idx = np.argsort(weights)[::-1][:top_n]
        words[int(topic_id)] = vocab[idx].tolist()
    return words


def _bertopic_words(model: Any, top_n: int) -> dict[int, list[str]]:
    words: dict[int, list[str]] = {}
    info = model.get_topic_info()
    for topic_id in info["Topic"].tolist():
        if int(topic_id) == -1:
            continue
        topic = model.get_topic(int(topic_id)) or []
        words[int(topic_id)] = [str(term) for term, _ in topic[:top_n]]
    return words


def _assignments_from_matrix(matrix: Any) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(matrix)
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ValueError("La matriz de distribuciones documento-tópico está vacía o tiene forma incorrecta.")
    assignments = np.argmax(arr, axis=1).astype(int)
    row_sums = np.sum(arr, axis=1, keepdims=True)
    norm = np.divide(arr, row_sums, out=np.zeros_like(arr, dtype=float), where=row_sums != 0)
    confidence = np.max(norm, axis=1)
    return assignments, confidence


def jaccard_terms(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def align_topics_and_score(topics_a: dict[int, list[str]], topics_b: dict[int, list[str]]) -> dict[str, Any]:
    ids_a, ids_b = list(topics_a), list(topics_b)
    if not ids_a or not ids_b:
        return {"stability": float("nan"), "matched": 0, "unmatched_a": len(ids_a), "unmatched_b": len(ids_b)}
    similarity = np.zeros((len(ids_a), len(ids_b)), dtype=float)
    for i, aid in enumerate(ids_a):
        for j, bid in enumerate(ids_b):
            similarity[i, j] = jaccard_terms(topics_a[aid], topics_b[bid])
    rows, cols = linear_sum_assignment(1.0 - similarity)
    matched_scores = similarity[rows, cols]
    matched = len(matched_scores)
    # Los tópicos sin pareja reciben cero; así no se oculta la fragmentación o fusión entre corridas.
    denominator = max(len(ids_a), len(ids_b))
    score = float(np.sum(matched_scores) / denominator) if denominator else float("nan")
    return {
        "stability": score,
        "matched": matched,
        "unmatched_a": len(ids_a) - matched,
        "unmatched_b": len(ids_b) - matched,
        "mean_matched_jaccard": float(np.mean(matched_scores)) if matched else float("nan"),
    }


def stability_by_model(topic_runs: dict[str, list[dict[int, list[str]]]]) -> pd.DataFrame:
    rows = []
    for model_name, runs in topic_runs.items():
        pairs = []
        for i, j in itertools.combinations(range(len(runs)), 2):
            value = align_topics_and_score(runs[i], runs[j])
            pairs.append(value)
            rows.append({"model": model_name, "run_a": i + 1, "run_b": j + 1, **value})
        if pairs:
            rows.append({
                "model": model_name,
                "run_a": "MEAN",
                "run_b": "MEAN",
                "stability": float(np.nanmean([x["stability"] for x in pairs])),
                "matched": int(round(np.mean([x["matched"] for x in pairs]))),
                "unmatched_a": float(np.mean([x["unmatched_a"] for x in pairs])),
                "unmatched_b": float(np.mean([x["unmatched_b"] for x in pairs])),
                "mean_matched_jaccard": float(np.nanmean([x["mean_matched_jaccard"] for x in pairs])),
            })
    return pd.DataFrame(rows)


def _holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.ones(m, dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (m - rank) * float(p_values[index]))
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()


def statistical_comparison(run_results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compara modelos como medidas apareadas por semilla.

    Cada semilla se ejecuta sobre el mismo corpus y particiones; Friedman y
    Wilcoxon pareado son más coherentes que pruebas para grupos independientes.
    """
    global_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    for metric in ["cv", "npmi"]:
        wide = run_results.pivot_table(index="seed", columns="model", values=metric, aggfunc="mean")
        wide = wide.dropna(axis=0, how="any")
        models = list(wide.columns)
        if len(models) >= 3 and len(wide) >= 3:
            try:
                stat, p = friedmanchisquare(*(wide[m].to_numpy(dtype=float) for m in models))
                global_rows.append({"metric": metric, "test": "Friedman", "statistic": float(stat),
                                    "p_value": float(p), "n_models": len(models), "n_paired_seeds": len(wide)})
            except ValueError as exc:
                global_rows.append({"metric": metric, "test": "Friedman", "statistic": np.nan,
                                    "p_value": np.nan, "n_models": len(models), "n_paired_seeds": len(wide),
                                    "note": str(exc)})
        elif len(models) == 2 and len(wide) >= 3:
            a, b = models
            try:
                stat, p = wilcoxon(wide[a], wide[b], alternative="two-sided", method="auto")
            except (ValueError, TypeError):
                stat, p = np.nan, np.nan
            global_rows.append({"metric": metric, "test": "Wilcoxon signed-rank (2 modelos)",
                                "statistic": float(stat), "p_value": float(p), "n_models": len(models),
                                "n_paired_seeds": len(wide)})
        raw = []
        for a, b in itertools.combinations(models, 2):
            xa, xb = wide[a].to_numpy(dtype=float), wide[b].to_numpy(dtype=float)
            if len(xa) < 3:
                continue
            try:
                stat, p = wilcoxon(xa, xb, alternative="two-sided", method="auto")
                note = ""
            except ValueError as exc:
                stat, p, note = np.nan, 1.0, str(exc)
            raw.append({"metric": metric, "model_a": a, "model_b": b,
                        "test": "Wilcoxon signed-rank", "statistic": float(stat),
                        "p_raw": float(p), "n_paired_seeds": len(xa), "note": note})
        adjusted = _holm_adjust([row["p_raw"] for row in raw]) if raw else []
        for row, p_adj in zip(raw, adjusted):
            row["p_holm"] = p_adj
            pair_rows.append(row)
    return pd.DataFrame(global_rows), pd.DataFrame(pair_rows)


def _encode_documents(embedding_model: Any, docs: list[str]) -> np.ndarray:
    return np.asarray(embedding_model.encode(
        docs, batch_size=32, show_progress_bar=True,
        convert_to_numpy=True, normalize_embeddings=False,
    ))


def _run_model(model_name: str, train_docs: list[str], eval_docs: list[str], seed: int,
               config: dict, top_n: int, train_embeddings: np.ndarray | None = None,
               eval_embeddings: np.ndarray | None = None,
               sentence_model: Any | None = None,
               n_topics: int | None = None,
               min_topic_size: int | None = None):
    if model_name == "LDA":
        model, vectorizer = fit_lda(train_docs, seed, config, n_topics)
        eval_matrix = model.transform(vectorizer.transform(eval_docs))
        assignments, confidence = _assignments_from_matrix(eval_matrix)
        words = _top_words_from_components(model, vectorizer, top_n)
        return model, vectorizer, words, assignments, confidence
    if model_name == "NMF":
        model, vectorizer = fit_nmf(train_docs, seed, config, n_topics)
        eval_matrix = model.transform(vectorizer.transform(eval_docs))
        assignments, confidence = _assignments_from_matrix(eval_matrix)
        words = _top_words_from_components(model, vectorizer, top_n)
        return model, vectorizer, words, assignments, confidence
    if model_name == "BERTopic":
        model, _, _ = fit_bertopic(
            train_docs, seed, config, train_embeddings=train_embeddings,
            min_topic_size=min_topic_size, embedding_model=sentence_model,
        )
        topics, probs = model.transform(eval_docs, embeddings=eval_embeddings)
        confidence = _probability_max(probs, len(eval_docs))
        words = _bertopic_words(model, top_n)
        return model, None, words, np.asarray(topics, dtype=int), confidence
    raise ValueError(f"Modelo desconocido: {model_name}")


def _save_topics(path: Path, model_name: str, seed: int, topics: dict[int, list[str]]) -> None:
    rows = [{"model": model_name, "seed": seed, "topic": tid, "top_terms": " | ".join(words)}
            for tid, words in topics.items()]
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")


def run_validation(config: dict, root: Path = BASE_DIR) -> dict[str, Any]:
    from .text_utils import read_split
    out_dir = root / "results"
    model_dir = root / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    train_frame, train_docs, _ = read_split(root / "data" / "processed" / "train.csv", config)
    val_frame, val_docs, val_tokens = read_split(root / "data" / "processed" / "validation.csv", config)
    if min(len(train_docs), len(val_docs)) < 10:
        raise RuntimeError("Corpus insuficiente para entrenar y validar los modelos.")

    seeds = [int(s) for s in config["experiment"]["seeds"]]
    top_n = int(config["experiment"]["top_n_words"])
    model_names = ["LDA", "NMF", "BERTopic"]
    sentence_model = None
    train_embeddings = val_embeddings = None
    try:
        from sentence_transformers import SentenceTransformer
        sentence_model = SentenceTransformer(config["experiment"]["embedding_model"])
        train_embeddings = _encode_documents(sentence_model, train_docs)
        val_embeddings = _encode_documents(sentence_model, val_docs)
    except Exception as exc:
        raise RuntimeError(
            "No se pudo cargar el modelo de embeddings de Sentence Transformers. "
            "Verifica internet, PyTorch y el nombre de embedding_model."
        ) from exc

    result_rows: list[dict[str, Any]] = []
    topic_runs: dict[str, list[dict[int, list[str]]]] = {name: [] for name in model_names}
    run_assignment_rows: list[pd.DataFrame] = []

    for model_name in model_names:
        for seed in seeds:
            print(f"Validación: {model_name}, semilla {seed}")
            model, vectorizer, words, assignments, confidence = _run_model(
                model_name, train_docs, val_docs, seed, config, top_n,
                train_embeddings=train_embeddings, eval_embeddings=val_embeddings,
                sentence_model=sentence_model,
            )
            score = get_gensim_coherence(list(words.values()), val_tokens)
            result_rows.append({"model": model_name, "seed": seed, **score,
                                "n_topics": len(words),
                                "outlier_share": float(np.mean(assignments == -1)) if model_name == "BERTopic" else 0.0})
            topic_runs[model_name].append(words)
            _save_topics(out_dir / f"topics_{model_name.lower()}_seed_{seed}.csv", model_name, seed, words)
            run_assignment_rows.append(pd.DataFrame({
                "doc_id": val_frame["doc_id"], "year": val_frame["year"],
                "model": model_name, "seed": seed, "topic": assignments,
                "max_probability": confidence,
            }))
            del model, vectorizer

    results = pd.DataFrame(result_rows)
    results.to_csv(out_dir / "validation_metrics_by_seed.csv", index=False, encoding="utf-8")
    pd.concat(run_assignment_rows, ignore_index=True).to_csv(out_dir / "validation_assignments.csv", index=False, encoding="utf-8")
    stability = stability_by_model(topic_runs)
    stability.to_csv(out_dir / "stability_by_seed.csv", index=False, encoding="utf-8")
    global_tests, pair_tests = statistical_comparison(results)
    global_tests.to_csv(out_dir / "statistical_tests_global.csv", index=False, encoding="utf-8")
    pair_tests.to_csv(out_dir / "statistical_tests_pairwise.csv", index=False, encoding="utf-8")

    sensitivity = pd.DataFrame()
    if bool(config["experiment"].get("run_sensitivity", True)):
        sensitivity_rows = []
        seed = seeds[0]
        for k in config["experiment"]["sensitivity_n_topics"]:
            for model_name in ["LDA", "NMF"]:
                print(f"Sensibilidad: {model_name}, K={k}")
                model, _, words, _, _ = _run_model(
                    model_name, train_docs, val_docs, seed, config, top_n,
                    n_topics=int(k),
                )
                score = get_gensim_coherence(list(words.values()), val_tokens)
                sensitivity_rows.append({"model": model_name, "parameter": "n_topics", "value": int(k), **score, "n_topics_found": len(words)})
                del model
        for size in config["experiment"]["sensitivity_min_topic_size"]:
            print(f"Sensibilidad: BERTopic, min_topic_size={size}")
            model, _, words, _, _ = _run_model(
                "BERTopic", train_docs, val_docs, seed, config, top_n,
                train_embeddings=train_embeddings, eval_embeddings=val_embeddings,
                sentence_model=sentence_model, min_topic_size=int(size),
            )
            score = get_gensim_coherence(list(words.values()), val_tokens)
            sensitivity_rows.append({"model": "BERTopic", "parameter": "min_topic_size", "value": int(size), **score, "n_topics_found": len(words)})
            del model
        sensitivity = pd.DataFrame(sensitivity_rows)
        sensitivity.to_csv(out_dir / "sensitivity_validation.csv", index=False, encoding="utf-8")

    manifest = {
        "status": "validation_complete",
        "train_size": len(train_frame),
        "validation_size": len(val_frame),
        "seeds": seeds,
        "models": model_names,
        "embedding_model": config["experiment"]["embedding_model"],
        "results": "results/validation_metrics_by_seed.csv",
        "stability": "results/stability_by_seed.csv",
        "statistics": ["results/statistical_tests_global.csv", "results/statistical_tests_pairwise.csv"],
        "statistical_design": "Friedman por semillas apareadas; Wilcoxon signed-rank post hoc con corrección de Holm.",
        "sensitivity": "results/sensitivity_validation.csv" if not sensitivity.empty else None,
        "note": "Métricas de validación; no son resultados del conjunto de prueba.",
    }
    with (out_dir / "validation_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def _topic_frequency(assignments: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Frecuencia anual completa; los tópicos ausentes en un año reciben frecuencia cero."""
    if assignments.empty:
        return pd.DataFrame(columns=[
            "topic", "year", "topic_docs", "assigned_docs", "year_documents",
            "outlier_documents", "outlier_share", "relative_frequency", "model",
        ])

    local = assignments.copy()
    local["year"] = pd.to_numeric(local["year"], errors="raise").astype(int)
    years = sorted(local["year"].unique().tolist())
    topics = sorted(int(topic) for topic in local["topic"].unique() if int(topic) != -1)
    if not topics:
        return pd.DataFrame(columns=[
            "topic", "year", "topic_docs", "assigned_docs", "year_documents",
            "outlier_documents", "outlier_share", "relative_frequency", "model",
        ])

    assigned = local[local["topic"] != -1]
    counts = assigned.groupby(["topic", "year"]).size().rename("topic_docs")
    assigned_totals = assigned.groupby("year").size().rename("assigned_docs")
    all_totals = local.groupby("year").size().rename("year_documents")
    outliers = local[local["topic"] == -1].groupby("year").size().rename("outlier_documents")

    full_index = pd.MultiIndex.from_product([topics, years], names=["topic", "year"])
    result = counts.reindex(full_index, fill_value=0).reset_index()
    result = result.merge(assigned_totals, on="year", how="left")
    result = result.merge(all_totals, on="year", how="left")
    result = result.merge(outliers, on="year", how="left")
    for column in ["assigned_docs", "year_documents", "outlier_documents"]:
        result[column] = result[column].fillna(0).astype(int)
    result["relative_frequency"] = np.divide(
        result["topic_docs"].to_numpy(dtype=float),
        result["assigned_docs"].to_numpy(dtype=float),
        out=np.zeros(len(result), dtype=float),
        where=result["assigned_docs"].to_numpy(dtype=float) > 0,
    )
    result["outlier_share"] = np.divide(
        result["outlier_documents"].to_numpy(dtype=float),
        result["year_documents"].to_numpy(dtype=float),
        out=np.zeros(len(result), dtype=float),
        where=result["year_documents"].to_numpy(dtype=float) > 0,
    )
    result["model"] = model_name
    return result


def _create_audit_candidates(predictions: pd.DataFrame, docs_frame: pd.DataFrame,
                             size: int, config: dict, out_path: Path) -> pd.DataFrame:
    merged = docs_frame[["doc_id", "year", "title", "abstract", "url"]].merge(predictions, on=["doc_id", "year"], how="inner")
    if merged.empty:
        return pd.DataFrame()
    merged["max_probability"] = pd.to_numeric(merged["max_probability"], errors="coerce")
    low_n = int(config["analysis"]["audit_groups"]["low_confidence"])
    weak_n = int(config["analysis"]["audit_groups"]["outlier_or_weak"])
    random_n = int(config["analysis"]["audit_groups"]["random_review"])
    parts = []
    used: set[str] = set()
    low = merged[merged["topic"] != -1].sort_values("max_probability", na_position="first").head(low_n).copy()
    low["audit_selection"] = "low_confidence"
    parts.append(low)
    used.update(low["doc_id"].astype(str))
    weak = merged[(merged["topic"] == -1) & (~merged["doc_id"].astype(str).isin(used))].head(weak_n).copy()
    if len(weak) < weak_n:
        remainder = merged[~merged["doc_id"].astype(str).isin(used | set(weak["doc_id"].astype(str)))].sort_values("max_probability", na_position="first").head(weak_n - len(weak))
        weak = pd.concat([weak, remainder])
    weak["audit_selection"] = "outlier_or_weak"
    parts.append(weak)
    used.update(weak["doc_id"].astype(str))
    remaining = merged[~merged["doc_id"].astype(str).isin(used)]
    if len(remaining) > 0:
        sample_n = min(random_n, len(remaining))
        random_part = remaining.sample(n=sample_n, random_state=int(config["project"]["seed"])).copy()
        random_part["audit_selection"] = "random_review"
        parts.append(random_part)
    audit = pd.concat(parts, ignore_index=True).drop_duplicates("doc_id").head(size)
    for col in ["reviewer", "error_category", "severity_1_3", "manual_topic", "review_notes"]:
        audit[col] = ""
    audit.to_csv(out_path, index=False, encoding="utf-8")
    return audit


def run_final_test(config: dict, root: Path = BASE_DIR) -> dict[str, Any]:
    from .text_utils import read_split
    out_dir = root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / "test_manifest.json"
    if lock_path.exists():
        raise RuntimeError(
            "El conjunto test ya tiene un manifiesto de evaluación. Para respetar E4, "
            "no se volverá a ejecutar ni se sobrescribirán sus resultados. Conserva esa corrida."
        )
    train_frame, train_docs, _ = read_split(root / "data" / "processed" / "train.csv", config)
    val_frame, val_docs, _ = read_split(root / "data" / "processed" / "validation.csv", config)
    test_frame, test_docs, test_tokens = read_split(root / "data" / "processed" / "test.csv", config)
    combined_frame = pd.concat([train_frame, val_frame], ignore_index=True)
    combined_docs = train_docs + val_docs
    seed = int(config["project"]["seed"])
    top_n = int(config["experiment"]["top_n_words"])

    from sentence_transformers import SentenceTransformer
    sentence_model = SentenceTransformer(config["experiment"]["embedding_model"])
    combined_embeddings = _encode_documents(sentence_model, combined_docs)
    test_embeddings = _encode_documents(sentence_model, test_docs)

    # Bloquea la evaluación antes de ejecutar transformaciones sobre test: un fallo no debe
    # provocar que la misma partición se consulte inadvertidamente varias veces.
    lock_path.write_text(json.dumps({
        "status": "test_locked_in_progress",
        "started_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "seed": seed,
        "test_size": len(test_frame),
        "note": "La evaluación final comenzó. Revisar el estado antes de cualquier recuperación manual.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    test_metrics = []
    all_predictions = []
    final_topics: dict[str, dict[int, list[str]]] = {}
    bertopic_model = None
    for model_name in ["LDA", "NMF", "BERTopic"]:
        print(f"Evaluación final (test, una sola ejecución): {model_name}")
        if model_name == "BERTopic":
            model, _, _ = fit_bertopic(
                combined_docs, seed, config, train_embeddings=combined_embeddings,
                embedding_model=sentence_model,
            )
            test_topics, probs = model.transform(test_docs, embeddings=test_embeddings)
            assignments = np.asarray(test_topics, dtype=int)
            confidence = _probability_max(probs, len(test_docs))
            words = _bertopic_words(model, top_n)
            bertopic_model = model
        else:
            if model_name == "LDA":
                model, vectorizer = fit_lda(combined_docs, seed, config)
            else:
                model, vectorizer = fit_nmf(combined_docs, seed, config)
            test_matrix = model.transform(vectorizer.transform(test_docs))
            assignments, confidence = _assignments_from_matrix(test_matrix)
            words = _top_words_from_components(model, vectorizer, top_n)
        # Guarda el modelo final para poder demostrar una predicción con un documento nuevo.
        model_dir = root / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        if model_name in ("LDA", "NMF"):
            joblib.dump({"model": model, "vectorizer": vectorizer}, model_dir / f"{model_name.lower()}_final.joblib")
        else:
            try:
                model.save(
                    str(model_dir / "bertopic_final"),
                    serialization="safetensors",
                    save_ctfidf=True,
                    save_embedding_model=config["experiment"]["embedding_model"],
                )
            except Exception as save_exc:
                warnings.warn(f"No se pudo guardar BERTopic con safetensors; se intenta joblib: {save_exc}")
                joblib.dump(model, model_dir / "bertopic_final.joblib")
        score = get_gensim_coherence(list(words.values()), test_tokens)
        test_metrics.append({"model": model_name, "seed": seed, "cv": score["cv"], "npmi": score["npmi"],
                             "n_topics": len(words), "n_test_documents": len(test_docs),
                             "outlier_share": float(np.mean(assignments == -1)) if model_name == "BERTopic" else 0.0})
        final_topics[model_name] = words
        _save_topics(out_dir / f"final_topics_{model_name.lower()}.csv", model_name, seed, words)
        prediction = pd.DataFrame({
            "doc_id": test_frame["doc_id"], "year": test_frame["year"],
            "title": test_frame["title"], "abstract": test_frame["abstract"],
            "model": model_name, "topic": assignments, "max_probability": confidence,
        })
        prediction.to_csv(out_dir / f"test_predictions_{model_name.lower()}.csv", index=False, encoding="utf-8")
        all_predictions.append(prediction)
        freq = _topic_frequency(prediction[["doc_id", "year", "topic"]], model_name)
        freq.to_csv(out_dir / f"temporal_frequency_{model_name.lower()}.csv", index=False, encoding="utf-8")
        del model

    metrics_frame = pd.DataFrame(test_metrics)
    metrics_frame.to_csv(out_dir / "test_metrics_once.csv", index=False, encoding="utf-8")
    predictions_all = pd.concat(all_predictions, ignore_index=True)
    predictions_all.to_csv(out_dir / "test_predictions_all_models.csv", index=False, encoding="utf-8")

    # Estimación exploratoria de tendencias: sólo años completos 2020–2025.
    trend_rows = []
    for model_name in ["LDA", "NMF", "BERTopic"]:
        freq = pd.read_csv(out_dir / f"temporal_frequency_{model_name.lower()}.csv")
        expected_years = [int(y) for y in config["analysis"]["trend_complete_years"]]
        for topic_id, group in freq.groupby("topic"):
            complete = (group[group["year"].isin(expected_years)]
                        .set_index("year").reindex(expected_years))
            # Ausencia de asignaciones en un año significa frecuencia 0, no dato perdido.
            complete["relative_frequency"] = complete["relative_frequency"].fillna(0.0)
            complete["topic_docs"] = complete["topic_docs"].fillna(0).astype(int)
            if len(complete) == len(expected_years):
                x = np.asarray(expected_years, dtype=float)
                frequency_values = complete["relative_frequency"].to_numpy(dtype=float)
                slope = float(np.polyfit(x, frequency_values, 1)[0])
                early_years = [year for year in expected_years if year <= 2022]
                late_years = [year for year in expected_years if year >= 2023]
                early = float(complete.loc[early_years, "relative_frequency"].mean())
                late = float(complete.loc[late_years, "relative_frequency"].mean())
                trend_rows.append({"model": model_name, "topic": int(topic_id), "slope_2020_2025": slope,
                                   "early_mean_2020_2022": early, "late_mean_2023_2025": late,
                                   "late_minus_early": late - early,
                                   "candidate_emerging": bool(slope > 0 and late > early),
                                   "yearly_frequencies": ";".join(f"{int(y)}:{float(v):.6f}" for y, v in zip(expected_years, frequency_values))})
    trends = pd.DataFrame(trend_rows)
    trends.to_csv(out_dir / "emerging_topic_candidates.csv", index=False, encoding="utf-8")

    # BERTopic topics_over_time es una representación temporal de clusters preexistentes,
    # no un algoritmo independiente que vuelva a descubrir clusters por cada año.
    if bertopic_model is not None:
        bert_pred = pd.read_csv(out_dir / "test_predictions_bertopic.csv")
        try:
            tot = bertopic_model.topics_over_time(
                test_docs,
                timestamps=test_frame["year"].astype(str).tolist(),
                topics=bert_pred["topic"].astype(int).tolist(),
                global_tuning=True,
                evolution_tuning=True,
            )
            tot.to_csv(out_dir / "bertopic_topics_over_time.csv", index=False, encoding="utf-8")
        except Exception as exc:
            (out_dir / "bertopic_topics_over_time_ERROR.txt").write_text(str(exc), encoding="utf-8")
            print(f"Aviso: no se pudo generar topics_over_time: {exc}")

        # Exporta candidatos de revisión humana a partir de las asignaciones BERTopic en test.
        audit = _create_audit_candidates(
            bert_pred, test_frame, int(config["analysis"]["audit_size"]), config,
            out_dir / "error_audit_30_to_review.csv",
        )
        info = bertopic_model.get_topic_info()
        topic_rows = []
        for _, row in info.iterrows():
            topic_id = int(row["Topic"])
            if topic_id == -1:
                continue
            terms = final_topics["BERTopic"].get(topic_id, [])
            representative = row.get("Representation", [])
            topic_rows.append({
                "topic": topic_id,
                "top_terms": " | ".join(terms),
                "train_topic_size": int(row.get("Count", 0)),
                "representative_terms": " | ".join(map(str, representative)) if isinstance(representative, (list, tuple)) else str(representative),
                "human_label": "",
                "interpretability_score_reviewer_1": "",
                "interpretability_score_reviewer_2": "",
                "review_notes": "",
            })
        pd.DataFrame(topic_rows).to_csv(out_dir / "topic_interpretability_review.csv", index=False, encoding="utf-8")

    manifest = {
        "status": "test_evaluated_once",
        "test_size": len(test_frame),
        "seed": seed,
        "test_metrics_file": "results/test_metrics_once.csv",
        "temporal_analysis_files": ["results/temporal_frequency_*.csv", "results/bertopic_topics_over_time.csv"],
        "temporal_frequency_note": "Frecuencias calculadas sobre test; los años sin asignaciones para un tópico se completan con cero; outliers y su proporción se conservan por año.",
        "error_review_candidates": "results/error_audit_30_to_review.csv",
        "manual_interpretability_review": "results/topic_interpretability_review.csv",
        "warning": "El conjunto test se ejecutó una sola vez; no usarlo para ajustar hiperparámetros.",
        "human_review_status": "pendiente de revisión y anotación por el equipo",
    }
    with (out_dir / "test_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return manifest


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Experimentación comparativa P13.")
    parser.add_argument("--config", type=Path, default=BASE_DIR / "configs" / "config.yaml")
    parser.add_argument("--stage", choices=["validation", "test"], required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    result = run_validation(config) if args.stage == "validation" else run_final_test(config)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
