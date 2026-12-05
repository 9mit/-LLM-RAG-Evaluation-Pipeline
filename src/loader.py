"""Robust JSON loader and data matcher for the LLM evaluation pipeline.

Handles messy input data: invalid JSON syntax (C-style line/block comments,
trailing commas, UTF-8 BOM), mojibake encoding artifacts, mismatched records,
null fields, and inconsistent response formats.
"""

from __future__ import annotations

import difflib
import json
import logging
import os
import re
from typing import Any, TypedDict

logger = logging.getLogger(__name__)

# Role aliases (normalised to lowercase)
_AI_ROLES = frozenset({"ai/chatbot", "ai", "assistant", "chatbot", "bot", "model"})
_USER_ROLES = frozenset({"user", "human", "customer", "client"})

_MIN_MATCH_LEN = 10
_MATCH_PREFIX_LEN = 30
_FUZZY_MATCH_THRESHOLD = 0.72

# String-aware regexes so comments/trailing commas inside JSON strings are untouched.
_COMMENTS_RE = re.compile(
    r'("(?:[^"\\]|\\.)*")'  # group 1: JSON string literal (keep intact)
    r"|(//[^\r\n]*)"        # group 2: single-line comment
    r"|(/\*[\s\S]*?\*/)"    # group 3: block comment
)
_TRAILING_COMMAS_RE = re.compile(
    r'("(?:[^"\\]|\\.)*")'  # group 1: JSON string literal (keep intact)
    r"|(,\s*(?=[}\]]))"     # group 2: trailing comma before } or ]
)
_MOJIBAKE_SEQ_RE = re.compile(r"[\u00c2-\u00f4][\u0080-\u00bf]{1,3}")
_STRAY_C2_RE = re.compile(r"\u00c2(?=\s)")


class ContextChunk(TypedDict):
    """Structured metadata for a single retrieved context chunk."""

    id: Any
    text: str
    source_url: str | None
    retrieval_score: float | None
    used: bool


class EvalRecord(TypedDict):
    """Single normalised evaluation case passed to the metrics engine."""

    query: str
    response: str
    context: str
    chunks: list[ContextChunk]
    turn: int | None
    evaluation_note: str | None
    query_found: bool


LogMessages = list[str]
ParseResult = tuple[Any | None, str | None, bool]


def repair_mojibake(text: str) -> str:
    """Fix common UTF-8-decoded-as-Latin-1 artifacts without altering valid text."""
    if not text:
        return text

    def _fix_match(match: re.Match[str]) -> str:
        segment = match.group(0)
        try:
            return segment.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return segment

    fixed = _MOJIBAKE_SEQ_RE.sub(_fix_match, text)
    return _STRAY_C2_RE.sub("", fixed)


def _strip_comments_and_trailing_commas(raw: str) -> str:
    """Strip C-style comments and trailing commas outside JSON string literals."""
    no_comments = _COMMENTS_RE.sub(
        lambda m: m.group(1) if m.group(1) is not None else "",
        raw,
    )
    return _TRAILING_COMMAS_RE.sub(
        lambda m: m.group(1) if m.group(1) is not None else "",
        no_comments,
    )


def clean_and_parse_json(file_path: str) -> ParseResult:
    """Read a file, auto-repair common JSON issues, and return parsed data.

    Returns:
        A 3-tuple of ``(parsed_data, warning_message, was_repaired)``.
        On failure, ``parsed_data`` is ``None`` and ``warning_message``
        contains the human-readable error.
    """
    file_name = os.path.basename(file_path)

    try:
        with open(file_path, encoding="utf-8-sig") as f:
            raw = f.read()
    except (OSError, UnicodeDecodeError) as exc:
        return None, f"❌ **Error ({file_name}):** {exc!s}", False

    # Fast path: valid standard JSON
    try:
        return json.loads(raw), None, False
    except json.JSONDecodeError:
        pass

    # Slow path: strip comments (//, /* */) and trailing commas safely
    try:
        repaired = _strip_comments_and_trailing_commas(raw)
        data = json.loads(repaired)
        msg = (
            f"⚠️ **Format Warning ({file_name}):** "
            "Auto-repaired comments/trailing commas."
        )
        return data, msg, True
    except json.JSONDecodeError as exc:
        return None, f"❌ **Error ({file_name}):** {exc!s}", False


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _normalise_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(str(item) for item in value if item is not None).strip()
    return str(value).strip()


def _clean_for_matching(text: str) -> str:
    """Strip markdown link URLs and formatting markers for turn matching."""
    text = re.sub(r"\[([^\]]*)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def _extract_chunks(ctx_data: Any) -> tuple[list[ContextChunk], str, str]:
    """Extract structured chunks, concatenated context text, and target response."""
    if isinstance(ctx_data, list):
        raw_vectors = ctx_data
        sources: dict[str, Any] = {}
    else:
        ctx_dict = _as_dict(ctx_data)
        data_block = _as_dict(ctx_dict.get("data"))
        raw_vectors = _as_list(data_block.get("vector_data"))
        if not raw_vectors:
            raw_vectors = _as_list(ctx_dict.get("vector_data"))
        sources = _as_dict(data_block.get("sources"))
        if not sources:
            sources = _as_dict(ctx_dict.get("sources"))

    used_ids = set(_as_list(sources.get("vectors_used")))
    score_by_id: dict[Any, float] = {}
    for info in _as_list(sources.get("vectors_info")):
        info_dict = _as_dict(info)
        vid = info_dict.get("vector_id")
        score = info_dict.get("score")
        if vid is not None and isinstance(score, (int, float)):
            score_by_id[vid] = float(score)

    chunks: list[ContextChunk] = []
    for item in raw_vectors:
        item_dict = _as_dict(item)
        raw_text = _normalise_text(item_dict.get("text"))
        if not raw_text:
            continue
        cleaned_text = repair_mojibake(raw_text)
        cid = item_dict.get("id")
        source_url = item_dict.get("source_url")
        chunks.append(
            {
                "id": cid,
                "text": cleaned_text,
                "source_url": str(source_url) if source_url else None,
                "retrieval_score": score_by_id.get(cid),
                "used": cid in used_ids,
            }
        )

    context_text = "\n\n".join(c["text"] for c in chunks)
    target_response = _normalise_text(sources.get("final_response"))
    return chunks, context_text, repair_mojibake(target_response)


def _extract_turns(chat_data: Any) -> list[dict[str, Any]]:
    if isinstance(chat_data, list):
        return [t for t in chat_data if isinstance(t, dict)]
    chat_dict = _as_dict(chat_data)
    raw_turns = _as_list(
        chat_dict.get("conversation_turns")
        or chat_dict.get("messages")
        or chat_dict.get("turns")
    )
    return [t for t in raw_turns if isinstance(t, dict)]


def _role_of(turn: dict[str, Any]) -> str:
    return str(turn.get("role") or "").strip().lower()


def _find_preceding_user_query(turns: list[dict[str, Any]], ai_index: int) -> str | None:
    """Walk backwards from *ai_index* to locate the closest preceding user query."""
    for idx in range(ai_index - 1, -1, -1):
        if _role_of(turns[idx]) in _USER_ROLES:
            msg = _normalise_text(turns[idx].get("message") or turns[idx].get("content"))
            if msg:
                return repair_mojibake(msg)
    return None


def _match_target_ai_turn(
    turns: list[dict[str, Any]],
    target_response: str,
) -> int | None:
    """Find the index of the AI turn best matching *target_response*."""
    target_clean = _clean_for_matching(target_response)
    if len(target_clean) <= _MIN_MATCH_LEN:
        return None

    # Pass 1: exact / prefix substring match (requires both sides > _MIN_MATCH_LEN)
    target_prefix = target_clean[:_MATCH_PREFIX_LEN]
    for i, turn in enumerate(turns):
        if _role_of(turn) not in _AI_ROLES:
            continue
        msg = _normalise_text(turn.get("message") or turn.get("content"))
        msg_clean = _clean_for_matching(msg)
        if len(msg_clean) <= _MIN_MATCH_LEN:
            continue
        if target_prefix in msg_clean or msg_clean[:_MATCH_PREFIX_LEN] in target_clean:
            return i

    # Pass 2: fuzzy similarity fallback
    best_idx: int | None = None
    best_ratio = 0.0
    for i, turn in enumerate(turns):
        if _role_of(turn) not in _AI_ROLES:
            continue
        msg = _normalise_text(turn.get("message") or turn.get("content"))
        msg_clean = _clean_for_matching(msg)
        if len(msg_clean) <= _MIN_MATCH_LEN:
            continue
        ratio = difflib.SequenceMatcher(
            None,
            target_clean[:300],
            msg_clean[:300],
        ).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_idx = i

    if best_ratio >= _FUZZY_MATCH_THRESHOLD:
        return best_idx
    return None


def _build_record(
    query: str | None,
    response: str,
    context_text: str,
    chunks: list[ContextChunk],
    turn_num: int | None = None,
    evaluation_note: str | None = None,
) -> EvalRecord:
    return {
        "query": query if query else "Unknown Query",
        "response": response,
        "context": context_text,
        "chunks": chunks,
        "turn": turn_num,
        "evaluation_note": evaluation_note,
        "query_found": bool(query),
    }


def load_data(
    chat_path: str,
    context_path: str,
    *,
    include_all_turns: bool = False,
) -> tuple[list[EvalRecord], LogMessages]:
    """Load and merge chat history with context data for evaluation.

    Args:
        chat_path: Path to the conversation JSON file.
        context_path: Path to the retrieved context / vector JSON file.
        include_all_turns: If ``True``, emit every User->AI turn pair from the
            chat log (plus any missing target response) instead of only the
            matched target turn.

    Returns:
        A 2-tuple of ``(dataset, logs)`` where ``dataset`` is a list of
        normalised evaluation records and ``logs`` contains diagnostic warnings
        or errors.
    """
    logs: LogMessages = []

    for path in (chat_path, context_path):
        if not os.path.exists(path):
            return [], [f"❌ Error: {path} not found"]

    chat_data, chat_msg, _ = clean_and_parse_json(chat_path)
    ctx_data, ctx_msg, _ = clean_and_parse_json(context_path)

    if chat_msg:
        logs.append(chat_msg)
    if ctx_msg:
        logs.append(ctx_msg)
    if chat_data is None or ctx_data is None:
        return [], logs

    try:
        chunks, context_text, target_response = _extract_chunks(ctx_data)
        turns = _extract_turns(chat_data)

        if not turns:
            logs.append("❌ Error: Chat log is empty.")
            return [], logs

        matched_idx = _match_target_ai_turn(turns, target_response)

        if include_all_turns:
            records: list[EvalRecord] = []
            for i, turn in enumerate(turns):
                if _role_of(turn) not in _AI_ROLES:
                    continue
                msg = repair_mojibake(
                    _normalise_text(turn.get("message") or turn.get("content"))
                )
                if not msg:
                    continue
                user_query = _find_preceding_user_query(turns, i)
                # Skip opening AI greeting before any user query
                if user_query is None:
                    continue
                turn_num = turn.get("turn")
                note = turn.get("evaluation_note")
                records.append(
                    _build_record(
                        query=user_query,
                        response=msg,
                        context_text=context_text,
                        chunks=chunks,
                        turn_num=int(turn_num) if isinstance(turn_num, int) else None,
                        evaluation_note=str(note) if note else None,
                    )
                )

            if matched_idx is None and target_response:
                last_user = _find_preceding_user_query(turns, len(turns))
                records.append(
                    _build_record(
                        query=last_user,
                        response=target_response,
                        context_text=context_text,
                        chunks=chunks,
                    )
                )
                logs.append(
                    "ℹ️ **Note:** AI response missing from Chat Log. "
                    "Extracted directly from Vector Data."
                )

            if not records:
                logs.append("❌ Error: No evaluable User/AI pairs found.")
                return [], logs
            return records, logs

        # Default single-target-turn mode
        if matched_idx is not None:
            turn = turns[matched_idx]
            found_response = repair_mojibake(
                _normalise_text(turn.get("message") or turn.get("content"))
            )
            user_query = _find_preceding_user_query(turns, matched_idx)
            turn_num = turn.get("turn")
            note = turn.get("evaluation_note")
            return [
                _build_record(
                    query=user_query,
                    response=found_response,
                    context_text=context_text,
                    chunks=chunks,
                    turn_num=int(turn_num) if isinstance(turn_num, int) else None,
                    evaluation_note=str(note) if note else None,
                )
            ], logs

        # Fallback: target response was missing from chat log (e.g. Set 02)
        if target_response:
            last_user = _find_preceding_user_query(turns, len(turns))
            logs.append(
                "ℹ️ **Note:** AI response missing from Chat Log. "
                "Extracted directly from Vector Data."
            )
            return [
                _build_record(
                    query=last_user,
                    response=target_response,
                    context_text=context_text,
                    chunks=chunks,
                )
            ], logs

        # Secondary fallback: no final_response in context file, use last AI turn
        for i in range(len(turns) - 1, -1, -1):
            if _role_of(turns[i]) in _AI_ROLES:
                msg = repair_mojibake(
                    _normalise_text(turns[i].get("message") or turns[i].get("content"))
                )
                if msg:
                    user_query = _find_preceding_user_query(turns, i)
                    turn_num = turns[i].get("turn")
                    note = turns[i].get("evaluation_note")
                    logs.append(
                        "ℹ️ **Note:** `sources.final_response` absent; "
                        "evaluating the latest AI turn from Chat Log."
                    )
                    return [
                        _build_record(
                            query=user_query,
                            response=msg,
                            context_text=context_text,
                            chunks=chunks,
                            turn_num=int(turn_num) if isinstance(turn_num, int) else None,
                            evaluation_note=str(note) if note else None,
                        )
                    ], logs

        logs.append("❌ Error: No AI response found in Chat Log or Context Data.")
        return [], logs

    except (KeyError, TypeError, IndexError, ValueError) as exc:
        logs.append(f"❌ **Processing Error:** {exc!s}")
        return [], logs
