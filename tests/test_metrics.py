"""Tests for src.metrics — normalization, NLI label mapping, mocked & live RAG metrics."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.loader import load_data


def _import_metrics():
    pytest.importorskip("torch")
    pytest.importorskip("sentence_transformers")
    from src import metrics

    return metrics


class TestSoftmax:
    def test_uniform_input(self):
        m = _import_metrics()
        result = m.LLMEvaluator._softmax(np.array([1.0, 1.0, 1.0]))
        np.testing.assert_allclose(result, [1 / 3, 1 / 3, 1 / 3], atol=1e-7)

    def test_sums_to_one_2d(self):
        m = _import_metrics()
        result = m.LLMEvaluator._softmax(np.array([[2.0, 1.0, 0.1], [0.5, 2.5, 0.5]]))
        np.testing.assert_allclose(result.sum(axis=-1), [1.0, 1.0], atol=1e-7)

    def test_large_values_no_overflow(self):
        m = _import_metrics()
        result = m.LLMEvaluator._softmax(np.array([1000.0, 1000.0, 1000.0]))
        np.testing.assert_allclose(result, [1 / 3, 1 / 3, 1 / 3], atol=1e-7)

    def test_negative_values(self):
        m = _import_metrics()
        result = m.LLMEvaluator._softmax(np.array([-1.0, -2.0, -3.0]))
        assert result[0] > result[1] > result[2]
        assert abs(result.sum() - 1.0) < 1e-7


class TestTextHelpers:
    def test_split_sentences_preserves_abbreviations(self):
        m = _import_metrics()
        text = (
            "Dr. Malpani consults at Opp. Chiragdin Showroom for Rs. 3,000. "
            "You can book online today."
        )
        sents = m._split_sentences(text)
        assert len(sents) == 2
        assert sents[0].startswith("Dr. Malpani")
        assert "3000" in sents[0]
        assert sents[1] == "You can book online today."

    def test_split_sentences_handles_short_inputs(self):
        m = _import_metrics()
        assert m._split_sentences("Yes.") == ["Yes."]
        assert m._split_sentences("   ") == []

    def test_lexical_overlap_ignores_stopwords_and_splits_numbers(self):
        m = _import_metrics()
        score = m._lexical_overlap(
            "Happy Home Hotel offers double rooms for Rs 2000.",
            "Happy Home Hotel Single Room 1400/- Double Room2000/-",
        )
        assert score > 0.7

    def test_resolve_nli_indices_custom_label_order(self):
        m = _import_metrics()
        fake_model = SimpleNamespace(
            model=SimpleNamespace(
                config=SimpleNamespace(
                    id2label={0: "ENTAILMENT", 1: "NEUTRAL", 2: "CONTRADICTION"}
                )
            )
        )
        assert m._resolve_nli_indices(fake_model) == (2, 0, 1)


class TestMockedEvaluator:
    @staticmethod
    def _build_mock_evaluator(m, *, entail_chunk_idx: int = 1):
        ev = object.__new__(m.LLMEvaluator)
        ev.device = "cpu"
        ev.relevance_model_name = "mock-embed"
        ev.nli_model_name = "mock-nli"
        ev._index_cache = None

        # Non-standard label ordering to verify dynamic id2label handling
        ev._con_idx, ev._ent_idx, ev._neu_idx = (2, 0, 1)

        def fake_encode(texts, normalize_embeddings=True):
            vecs = []
            for t in texts:
                low = t.lower()
                if "gopal" in low or "800" in low:
                    v = np.array([1.0, 0.0, 0.0])
                elif "address" in low or "colaba" in low:
                    v = np.array([0.0, 1.0, 0.0])
                else:
                    v = np.array([0.0, 0.0, 1.0])
                vecs.append(v)
            return np.asarray(vecs, dtype=np.float32)

        def fake_predict(pairs):
            logits = []
            for premise, hypothesis in pairs:
                if "800" in premise and "800" in hypothesis:
                    # index 0=entailment, 1=neutral, 2=contradiction
                    logits.append([6.0, 0.0, -2.0])
                elif "800" in premise and "5000" in hypothesis:
                    logits.append([-2.0, 0.0, 6.0])
                else:
                    logits.append([-2.0, 6.0, -1.0])
            return np.asarray(logits)

        ev.embed_model = MagicMock()
        ev.embed_model.encode.side_effect = fake_encode
        ev.nli_model = MagicMock()
        ev.nli_model.predict.side_effect = fake_predict
        return ev

    def test_empty_and_whitespace_inputs_return_zero(self):
        m = _import_metrics()
        ev = self._build_mock_evaluator(m)
        assert ev.calc_relevance("", "answer") == 0.0
        assert ev.calc_relevance("   ", "answer") == 0.0
        assert ev.calc_relevance("query", "  \n ") == 0.0
        assert ev.calc_faithfulness("", "answer") == 0.0
        assert ev.calc_faithfulness("   ", "answer") == 0.0
        assert ev.calc_faithfulness("context", "  ") == 0.0

    def test_evaluates_beyond_first_1000_chars(self):
        """Regression: facts past char 1000 must never be silently truncated."""
        m = _import_metrics()
        ev = self._build_mock_evaluator(m)
        long_context = ("Clinic address is Colaba, Mumbai. " * 60) + "\n\nGopal Mansion rooms cost Rs 800."
        assert len(long_context) > 1500
        score = ev.calc_faithfulness(long_context, "Gopal Mansion rooms cost Rs 800.")
        assert score > 0.9


@pytest.fixture(scope="module")
def live_evaluator():
    m = _import_metrics()
    try:
        return m.LLMEvaluator(device="cpu")
    except OSError as exc:
        pytest.skip(f"Local HF models unavailable offline: {exc}")


class TestLiveModelsIntegration:
    def test_grounded_vs_contradicted_vs_extrinsic(self, live_evaluator):
        ctx = (
            "Gopal Mansion offers air-conditioned rooms for Rs 800 per night.\n\n"
            "Malpani Clinic is located in Colaba, Mumbai."
        )
        grounded = live_evaluator.evaluate(
            "How much is Gopal Mansion?",
            "Gopal Mansion air-conditioned rooms cost Rs 800 per night.",
            ctx,
        )
        assert grounded["faithfulness"] >= 0.70
        assert grounded["claims"][0]["status"] == "Supported"

        contradicted = live_evaluator.evaluate(
            "How much is Gopal Mansion?",
            "Gopal Mansion rooms cost Rs 5000 per night.",
            ctx,
        )
        assert contradicted["faithfulness"] < 0.30
        assert contradicted["claims"][0]["status"] == "Contradicted"

        extrinsic = live_evaluator.evaluate(
            "How much is Gopal Mansion?",
            "Gopal Mansion serves complimentary lobster dinner every night at 9pm.",
            ctx,
        )
        assert extrinsic["faithfulness"] < 0.30
        assert extrinsic["claims"][0]["status"] == "Unsupported"

    def test_real_dataset_detects_turn14_hallucination(self, live_evaluator):
        dataset, logs = load_data("data/chat_history.json", "data/context_data.json")
        assert logs == []
        rec = dataset[0]
        result = live_evaluator.evaluate(
            rec["query"],
            rec["response"],
            rec["context"],
            chunks=rec["chunks"],
        )
        assert result["faithfulness"] < 0.70
        assert result["supported_claims"] >= 3
        assert result["unsupported_claims"] >= 1
        assert result["answer_relevance"] > 0.50
        assert result["context_relevance"] > 0.50
