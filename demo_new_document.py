from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np

from src.data_pipeline import load_config
from src.text_utils import document_text

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Clasifica un documento nuevo con los modelos P13 guardados.")
    parser.add_argument("--title", required=True, help="Título del documento de demostración")
    parser.add_argument("--abstract", required=True, help="Resumen del documento de demostración")
    args = parser.parse_args()
    if not args.title.strip() or not args.abstract.strip():
        parser.error("El título y el resumen no pueden estar vacíos.")

    config = load_config()
    doc = document_text(args.title, args.abstract)
    model_dir = ROOT / "models"
    found = False

    for name in ("lda", "nmf"):
        path = model_dir / f"{name}_final.joblib"
        if not path.exists():
            continue
        bundle = joblib.load(path)
        model, vectorizer = bundle["model"], bundle["vectorizer"]
        vector = model.transform(vectorizer.transform([doc]))[0]
        topic = int(np.argmax(vector))
        terms = vectorizer.get_feature_names_out()
        topic_terms = model.components_[topic]
        top = terms[np.argsort(topic_terms)[::-1][:10]].tolist()
        confidence = float(vector[topic] / max(float(vector.sum()), 1e-12))
        print(f"{name.upper()}: tópico {topic}; peso normalizado={confidence:.3f}")
        print("Términos principales:", ", ".join(top))
        found = True

    bertopic_dir = model_dir / "bertopic_final"
    bertopic_joblib = model_dir / "bertopic_final.joblib"
    if bertopic_dir.exists() or bertopic_joblib.exists():
        from bertopic import BERTopic
        from sentence_transformers import SentenceTransformer

        if bertopic_dir.exists():
            model = BERTopic.load(str(bertopic_dir), embedding_model=config["experiment"]["embedding_model"])
        else:
            model = joblib.load(bertopic_joblib)
        embedder = SentenceTransformer(config["experiment"]["embedding_model"])
        embedding = embedder.encode([doc], convert_to_numpy=True, normalize_embeddings=False)
        topics, probabilities = model.transform([doc], embeddings=embedding)
        topic = int(topics[0])
        terms = model.get_topic(topic) or [] if topic != -1 else []
        prob = np.asarray(probabilities) if probabilities is not None else np.array([])
        confidence = float(np.max(prob[0])) if prob.ndim == 2 and prob.shape[0] else float("nan")
        print(f"BERTOPIC: tópico {topic}; confianza reportada={confidence:.3f}")
        print("Términos principales:", ", ".join(term for term, _ in terms[:10]) or "outlier/no asignado")
        found = True

    if not found:
        raise SystemExit(
            "No hay modelos finales guardados. Ejecuta primero validation y la evaluación final "
            "una sola vez con el corpus real; no se cargan modelos ficticios."
        )


if __name__ == "__main__":
    main()
