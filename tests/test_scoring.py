"""Run with:  pip install pytest  &&  pytest -q
Uses a tiny fake embedding model, so no download or API key is needed."""
import numpy as np

from src.scoring import keyword_coverage, overall_score, scale_similarity, semantic_score


class FakeEmbeddings:
    """Maps a few known words to fixed directions so similarity is predictable."""

    VOCAB = ["python", "docker", "sql", "react"]

    def embed_documents(self, texts):
        return [
            [float(word in text.lower()) for word in self.VOCAB] or [0.0] for text in texts
        ]


def test_scale_similarity_bounds():
    assert scale_similarity(0.0) == 0.0
    assert scale_similarity(1.0) == 100.0
    assert 0 < scale_similarity(0.4) < 100


def test_identical_text_scores_high():
    result = semantic_score(FakeEmbeddings(), ["I know python and sql"], ["python and sql"])
    assert result.raw_similarity > 0.99


def test_missing_skill_scores_lower():
    resume = ["I know python"]
    good = semantic_score(FakeEmbeddings(), resume, ["python"])
    bad = semantic_score(FakeEmbeddings(), resume, ["docker"])
    assert good.score > bad.score
    assert bad.weakest[0]["jd_text"] == "docker"


def test_keyword_coverage_and_overall():
    assert keyword_coverage(["a", "b"], ["c", "d"]) == 50.0
    assert keyword_coverage([], []) == 0.0
    assert np.isclose(overall_score(100, 0, w_semantic=0.6), 60.0)
