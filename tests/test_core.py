import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_pipeline import deduplicate_records, normalize_doi, normalize_title, reconstruct_openalex_abstract
from src.experiment import align_topics_and_score, jaccard_terms
from src.text_utils import tokenize


def test_openalex_abstract_reconstruction():
    index = {"deep": [0], "learning": [1], "models": [3], "for": [2]}
    assert reconstruct_openalex_abstract(index) == "deep learning for models"


def test_normalizers():
    assert normalize_doi("https://doi.org/10.1234/ABC") == "10.1234/abc"
    assert normalize_title("A Study: NLP Models!") == "a study nlp models"


def test_deduplicate_by_doi_and_title():
    rows = [
        {"record_id": "oa1", "doi": "10.1/x", "arxiv_id": "", "title": "A NLP paper", "year": 2024, "abstract": "one", "source": "OpenAlex"},
        {"record_id": "ax1", "doi": "https://doi.org/10.1/X", "arxiv_id": "2401.11111", "title": "A NLP paper", "year": 2024, "abstract": "longer abstract", "source": "arXiv"},
    ]
    result = deduplicate_records(rows)
    assert len(result) == 1
    assert result[0]["source"] == "OpenAlex|arXiv"
    assert result[0]["abstract"] == "longer abstract"


def test_topic_matching_jaccard():
    assert jaccard_terms(["a", "b"], ["b", "c"]) == 1 / 3
    result = align_topics_and_score({0: ["a", "b"], 1: ["c", "d"]}, {5: ["a", "b"], 7: ["c", "x"]})
    assert result["matched"] == 2
    assert 0 <= result["stability"] <= 1


def test_tokenizer_keeps_technical_terms():
    config = {"preprocessing": {"min_token_length": 2, "extra_stopwords": ["paper"]}}
    tokens = tokenize("This paper studies LLMs, BERT and NLP models.", config)
    assert "llms" in tokens and "bert" in tokens and "nlp" in tokens
    assert "paper" not in tokens


def test_paired_statistics_uses_friedman_and_wilcoxon():
    import pandas as pd
    from src.experiment import statistical_comparison
    rows = []
    for seed, offset in [(13, 0.01), (21, 0.02), (42, 0.015), (87, 0.005), (2026, 0.03)]:
        rows.extend([
            {"model": "LDA", "seed": seed, "cv": 0.30 + offset, "npmi": 0.10 + offset},
            {"model": "NMF", "seed": seed, "cv": 0.35 + offset, "npmi": 0.15 + offset},
            {"model": "BERTopic", "seed": seed, "cv": 0.40 + offset, "npmi": 0.20 + offset},
        ])
    global_tests, pair_tests = statistical_comparison(pd.DataFrame(rows))
    assert set(global_tests["test"]) == {"Friedman"}
    assert len(pair_tests) == 6
    assert set(pair_tests["test"]) == {"Wilcoxon signed-rank"}
    assert pair_tests["p_holm"].between(0, 1).all()


def test_transitive_deduplication_merges_all_linked_records():
    rows = [
        {"record_id": "oa-1", "doi": "10.1000/a", "arxiv_id": "", "title": "Paper A", "year": 2024,
         "abstract": "short", "source": "OpenAlex"},
        {"record_id": "oa-2", "doi": "10.1000/b", "arxiv_id": "", "title": "Paper B", "year": 2024,
         "abstract": "abstract B", "source": "OpenAlex"},
        # Este registro enlaza con el primero por DOI y con el segundo por título-año.
        {"record_id": "ax-1", "doi": "10.1000/a", "arxiv_id": "2401.12345", "title": "Paper B", "year": 2024,
         "abstract": "the longest abstract", "source": "arXiv"},
    ]
    result = deduplicate_records(rows)
    assert len(result) == 1
    assert "oa-1" in result[0]["record_id"]
    assert "oa-2" in result[0]["record_id"]
    assert "ax-1" in result[0]["record_id"]
    assert "arXiv" in result[0]["source"]


def test_topic_frequency_fills_zero_years_and_reports_outliers():
    import pandas as pd
    from src.experiment import _topic_frequency
    assignments = pd.DataFrame({
        "doc_id": ["a", "b", "c", "d"],
        "year": [2020, 2020, 2021, 2021],
        "topic": [0, -1, 0, 1],
    })
    freq = _topic_frequency(assignments, "BERTopic")
    topic_1_2020 = freq[(freq["topic"] == 1) & (freq["year"] == 2020)].iloc[0]
    assert topic_1_2020["topic_docs"] == 0
    assert topic_1_2020["relative_frequency"] == 0.0
    topic_0_2020 = freq[(freq["topic"] == 0) & (freq["year"] == 2020)].iloc[0]
    assert topic_0_2020["assigned_docs"] == 1
    assert topic_0_2020["outlier_documents"] == 1
    assert topic_0_2020["outlier_share"] == 0.5



def test_lexical_vectorizer_uses_configured_stopwords():
    from src.experiment import _make_vectorizer
    config = {
        "preprocessing": {
            "ngram_min": 1, "ngram_max": 1, "min_df": 1, "max_df": 1.0,
            "max_features": 100, "min_token_length": 2, "extra_stopwords": ["paper"],
        }
    }
    analyzer = _make_vectorizer("lda", config).build_analyzer()
    tokens = analyzer("This paper studies LLMs, BERT and NLP models")
    assert "paper" not in tokens
    assert {"llms", "bert", "nlp"}.issubset(set(tokens))
