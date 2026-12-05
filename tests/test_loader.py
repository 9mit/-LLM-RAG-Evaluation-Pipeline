"""Tests for src.loader — JSON parsing, repair, mojibake cleanup, and matching."""

from __future__ import annotations

import json
import textwrap

import pytest

from src.loader import clean_and_parse_json, load_data, repair_mojibake

# ── Fixtures ─────────────────────────────────────────────────────────


@pytest.fixture()
def tmp_json(tmp_path):
    """Helper: write text to a temp file and return the path."""

    def _write(filename: str, content: str, encoding: str = "utf-8") -> str:
        p = tmp_path / filename
        p.write_text(content, encoding=encoding)
        return str(p)

    return _write


# ── clean_and_parse_json ─────────────────────────────────────────────


class TestCleanAndParseJson:
    def test_valid_json(self, tmp_json):
        path = tmp_json("ok.json", '{"a": 1}')
        data, msg, repaired = clean_and_parse_json(path)
        assert data == {"a": 1}
        assert msg is None
        assert repaired is False

    def test_strips_line_and_block_comments(self, tmp_json):
        content = textwrap.dedent("""\
            {
                // this is a line comment
                /* this is a
                   multi-line block comment */
                "key": "value", // trailing comment
            }
        """)
        path = tmp_json("commented.json", content)
        data, msg, repaired = clean_and_parse_json(path)
        assert data == {"key": "value"}
        assert repaired is True
        assert msg is not None and "Auto-repaired" in msg

    def test_preserves_urls_comments_and_commas_in_strings(self, tmp_json):
        """Regression: regex repair must never mutate text inside JSON string literals."""
        content = textwrap.dedent("""\
            {
                // A comment outside strings
                "url": "https://example.com/path",
                "snippet": "arr: [1, 2, ], obj: {a: 1, } /* keep */ // keep",
            }
        """)
        path = tmp_json("strings.json", content)
        data, _msg, repaired = clean_and_parse_json(path)
        assert repaired is True
        assert data["url"] == "https://example.com/path"
        assert data["snippet"] == "arr: [1, 2, ], obj: {a: 1, } /* keep */ // keep"

    def test_removes_trailing_commas(self, tmp_json):
        content = '{"a": 1, "b": [1, 2, 3,],}'
        path = tmp_json("trailing.json", content)
        data, _msg, _repaired = clean_and_parse_json(path)
        assert data == {"a": 1, "b": [1, 2, 3]}

    def test_handles_utf8_bom(self, tmp_json):
        path = tmp_json("bom.json", '{"ok": true}', encoding="utf-8-sig")
        data, msg, repaired = clean_and_parse_json(path)
        assert data == {"ok": True}
        assert msg is None
        assert repaired is False

    def test_missing_file_returns_error_tuple(self, tmp_path):
        missing = str(tmp_path / "does_not_exist.json")
        data, msg, repaired = clean_and_parse_json(missing)
        assert data is None
        assert msg is not None and "Error" in msg
        assert repaired is False

    def test_returns_none_on_unrecoverable_error(self, tmp_json):
        path = tmp_json("broken.json", "{{not json at all}}")
        data, msg, repaired = clean_and_parse_json(path)
        assert data is None
        assert msg is not None and "Error" in msg
        assert repaired is False


# ── repair_mojibake ──────────────────────────────────────────────────


class TestRepairMojibake:
    def test_repairs_utf8_decoded_as_latin1(self):
        broken = "Patients understand that it\u00e2\u0080\u0099s costly\u00c2 here."
        assert repair_mojibake(broken) == "Patients understand that it\u2019s costly here."

    def test_preserves_valid_unicode(self):
        valid = "Consultation costs \u20b93,000 \u2014 includes follow-up."
        assert repair_mojibake(valid) == valid


# ── load_data ────────────────────────────────────────────────────────


def _make_chat_file(tmp_json, turns: list[dict]) -> str:
    return tmp_json("chat.json", json.dumps({"conversation_turns": turns}))


def _make_ctx_file(
    tmp_json,
    vector_texts: list[str],
    final_response: str | list[str] = "",
) -> str:
    ctx = {
        "data": {
            "vector_data": [{"id": i, "text": t} for i, t in enumerate(vector_texts)],
            "sources": {"final_response": final_response},
        }
    }
    return tmp_json("ctx.json", json.dumps(ctx))


class TestLoadData:
    def test_missing_chat_file(self, tmp_json):
        ctx = _make_ctx_file(tmp_json, ["text"])
        dataset, logs = load_data("nonexistent.json", ctx)
        assert dataset == []
        assert any("not found" in log for log in logs)

    def test_missing_context_file(self, tmp_json):
        chat = _make_chat_file(tmp_json, [])
        dataset, logs = load_data(chat, "nonexistent.json")
        assert dataset == []
        assert any("not found" in log for log in logs)

    def test_empty_chat_log(self, tmp_json):
        chat = _make_chat_file(tmp_json, [])
        ctx = _make_ctx_file(tmp_json, ["context text"], final_response="answer")
        dataset, logs = load_data(chat, ctx)
        assert dataset == []
        assert any("empty" in log.lower() for log in logs)

    def test_matched_response_from_chat(self, tmp_json):
        ai_msg = "The answer is that our rooms cost Rs 800 per night."
        turns = [
            {"turn": 1, "role": "User", "message": "How much do rooms cost?"},
            {"turn": 2, "role": "AI/Chatbot", "message": ai_msg},
        ]
        chat = _make_chat_file(tmp_json, turns)
        ctx = _make_ctx_file(
            tmp_json,
            ["Rooms cost Rs 800 per night."],
            final_response=ai_msg,
        )
        dataset, _logs = load_data(chat, ctx)
        assert len(dataset) == 1
        assert dataset[0]["query"] == "How much do rooms cost?"
        assert dataset[0]["response"] == ai_msg
        assert "Rs 800" in dataset[0]["context"]

    def test_short_ai_turn_does_not_false_match(self, tmp_json):
        """Regression: short messages like '.' or 'OK' must not match substring checks."""
        target = "Gopal Mansion rooms cost Rs 800 per night and include TV. OK."
        turns = [
            {"turn": 1, "role": "User", "message": "First question"},
            {"turn": 2, "role": "AI/Chatbot", "message": "OK."},
            {"turn": 3, "role": "User", "message": "Room prices please?"},
            {"turn": 4, "role": "AI/Chatbot", "message": target},
        ]
        chat = _make_chat_file(tmp_json, turns)
        ctx = _make_ctx_file(tmp_json, ["Rooms cost Rs 800."], final_response=target)
        dataset, _logs = load_data(chat, ctx)
        assert len(dataset) == 1
        assert dataset[0]["query"] == "Room prices please?"
        assert dataset[0]["response"] == target

    def test_walks_back_past_consecutive_ai_turns_for_user_query(self, tmp_json):
        target = "Here are the detailed room charges for Gopal Mansion."
        turns = [
            {"turn": 1, "role": "User", "message": "Tell me room charges."},
            {"turn": 2, "role": "AI/Chatbot", "message": "Let me check that for you."},
            {"turn": 3, "role": "AI/Chatbot", "message": target},
        ]
        chat = _make_chat_file(tmp_json, turns)
        ctx = _make_ctx_file(tmp_json, ["Gopal Mansion charges."], final_response=target)
        dataset, _logs = load_data(chat, ctx)
        assert dataset[0]["query"] == "Tell me room charges."

    def test_handles_null_fields_gracefully(self, tmp_json):
        chat = tmp_json(
            "chat_null.json",
            json.dumps(
                {
                    "conversation_turns": [
                        {"role": "User", "message": None},
                        {"role": "User", "message": "Actual question?"},
                        {"role": "AI/Chatbot", "message": None},
                    ]
                }
            ),
        )
        ctx = tmp_json("ctx_null.json", json.dumps({"data": None}))
        dataset, logs = load_data(chat, ctx)
        assert dataset == []
        assert any("No AI response" in log for log in logs)

    def test_fallback_when_ai_turn_missing(self, tmp_json):
        turns = [
            {"turn": 1, "role": "User", "message": "What is the cost?"},
        ]
        chat = _make_chat_file(tmp_json, turns)
        ctx = _make_ctx_file(
            tmp_json,
            ["Cost is Rs 3,00,000."],
            final_response="A cycle costs Rs 3,00,000.",
        )
        dataset, logs = load_data(chat, ctx)
        assert len(dataset) == 1
        assert dataset[0]["query"] == "What is the cost?"
        assert dataset[0]["response"] == "A cycle costs Rs 3,00,000."
        assert any("missing from Chat Log" in log for log in logs)

    def test_fallback_when_final_response_absent_uses_latest_ai_turn(self, tmp_json):
        turns = [
            {"turn": 1, "role": "User", "message": "Where is the clinic?"},
            {
                "turn": 2,
                "role": "AI/Chatbot",
                "message": "It is located at Colaba, Mumbai.",
            },
        ]
        chat = _make_chat_file(tmp_json, turns)
        ctx = _make_ctx_file(tmp_json, ["Clinic address is Colaba, Mumbai."], final_response="")
        dataset, logs = load_data(chat, ctx)
        assert len(dataset) == 1
        assert dataset[0]["query"] == "Where is the clinic?"
        assert dataset[0]["response"] == "It is located at Colaba, Mumbai."
        assert any("latest AI turn" in log for log in logs)

    def test_list_final_response_normalised_to_string(self, tmp_json):
        turns = [
            {"turn": 1, "role": "User", "message": "Tell me more."},
        ]
        chat = _make_chat_file(tmp_json, turns)
        ctx = _make_ctx_file(
            tmp_json,
            ["Some context."],
            final_response=["part one", "part two"],
        )
        dataset, _logs = load_data(chat, ctx)
        assert len(dataset) == 1
        assert dataset[0]["response"] == "part one part two"

    def test_include_all_turns_extracts_all_pairs(self, tmp_json):
        turns = [
            {"turn": 1, "role": "AI/Chatbot", "message": "Hello! Welcome."},
            {"turn": 2, "role": "User", "message": "Where are you?"},
            {"turn": 3, "role": "AI/Chatbot", "message": "We are in Mumbai, Colaba."},
            {"turn": 4, "role": "User", "message": "How much is a consult?"},
            {"turn": 5, "role": "AI/Chatbot", "message": "Consultations cost Rs 3,000."},
        ]
        chat = _make_chat_file(tmp_json, turns)
        ctx = _make_ctx_file(tmp_json, ["Colaba, Mumbai. Rs 3,000."])
        dataset, _logs = load_data(chat, ctx, include_all_turns=True)
        assert len(dataset) == 2
        assert [r["turn"] for r in dataset] == [3, 5]

    def test_return_shape_is_always_tuple(self, tmp_json):
        """Regression: main.py previously assumed load_data returned a list."""
        chat = _make_chat_file(tmp_json, [])
        ctx = _make_ctx_file(tmp_json, ["text"])
        result = load_data(chat, ctx)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_real_sample_dataset(self):
        dataset, logs = load_data("data/chat_history.json", "data/context_data.json")
        assert logs == []
        assert len(dataset) == 1
        assert dataset[0]["turn"] == 14
        assert len(dataset[0]["chunks"]) == 34
        assert sum(1 for c in dataset[0]["chunks"] if c["used"]) == 3
