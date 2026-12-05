"""Tests for CLI entry point (main.py) and Streamlit dashboard (dashboard.py)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.metrics import EvaluationResult

_DASHBOARD_PATH = str(Path(__file__).resolve().parent.parent / "dashboard.py")


def _fake_result(*, faithfulness: float) -> EvaluationResult:
    status = "Supported" if faithfulness >= 0.7 else "Unsupported"
    return {
        "answer_relevance": 0.82,
        "context_relevance": 0.76,
        "faithfulness": faithfulness,
        "mean_claim_score": faithfulness,
        "min_claim_score": faithfulness,
        "supported_claims": 1 if faithfulness >= 0.7 else 0,
        "unsupported_claims": 0 if faithfulness >= 0.7 else 1,
        "contradicted_claims": 0,
        "total_claims": 1,
        "claims": [
            {
                "claim": "Sample evaluated claim.",
                "status": status,
                "support_score": faithfulness,
                "entailment": faithfulness,
                "contradiction": 0.01,
                "neutral": 1.0 - faithfulness - 0.01,
                "evidence": "Sample context evidence.",
                "source_url": None,
            }
        ],
        "latency_ms": 12.5,
    }


class TestMainCLI:
    def test_invalid_threshold_returns_error(self, capsys):
        pytest.importorskip("torch")
        import main as cli

        rc = cli.main(["--threshold", "1.5"])
        assert rc == 1
        assert "between 0.0 and 1.0" in capsys.readouterr().err

    def test_missing_files_returns_error(self, tmp_path):
        pytest.importorskip("torch")
        import main as cli

        rc = cli.main(
            [
                "--chat",
                str(tmp_path / "missing_chat.json"),
                "--context",
                str(tmp_path / "missing_ctx.json"),
            ]
        )
        assert rc == 1

    def test_json_output_and_strict_mode(self, capsys):
        pytest.importorskip("torch")
        import main as cli

        with patch("main.LLMEvaluator") as mock_cls:
            mock_ev = mock_cls.return_value
            mock_ev.device = "cpu"
            mock_ev.evaluate.return_value = _fake_result(faithfulness=0.45)

            rc_default = cli.main(["--json"])
            out = capsys.readouterr().out
            payload = json.loads(out)
            assert rc_default == 0
            assert payload["all_passed"] is False
            assert payload["cases"][0]["turn"] == 14

            rc_strict = cli.main(["--json", "--strict"])
            assert rc_strict == 2


class TestDashboardApp:
    def test_initial_load_run_and_threshold_reactivity(self):
        pytest.importorskip("torch")
        st = pytest.importorskip("streamlit")
        from streamlit.testing.v1 import AppTest

        st.cache_resource.clear()
        with patch("src.metrics.LLMEvaluator") as mock_cls:
            mock_ev = mock_cls.return_value
            mock_ev.evaluate.return_value = _fake_result(faithfulness=0.45)

            at = AppTest.from_file(_DASHBOARD_PATH, default_timeout=20)
            at.run()
            assert not at.exception
            assert len(at.info) == 1

            # Trigger evaluation
            at.button[0].click().run()
            assert not at.exception
            assert len(at.error) == 1
            assert "Hallucination detected" in at.error[0].value

            # Moving threshold slider updates verdict without losing results
            at.slider[0].set_value(0.30).run()
            assert not at.exception
            assert len(at.success) == 1
            assert "Grounded response" in at.success[0].value

        st.cache_resource.clear()

    def test_playground_mode_run(self):
        pytest.importorskip("torch")
        st = pytest.importorskip("streamlit")
        from streamlit.testing.v1 import AppTest

        st.cache_resource.clear()
        with patch("src.metrics.LLMEvaluator") as mock_cls:
            mock_ev = mock_cls.return_value
            mock_ev.evaluate.return_value = _fake_result(faithfulness=0.92)

            at = AppTest.from_file(_DASHBOARD_PATH, default_timeout=20)
            at.run()
            # Switch segmented_control to Playground
            at.sidebar.segmented_control[0].set_value("Playground").run()
            assert not at.exception
            assert len(at.sidebar.text_area) == 3

            at.button[0].click().run()
            assert not at.exception
            assert len(at.success) == 1
            assert "Grounded response" in at.success[0].value

        st.cache_resource.clear()
