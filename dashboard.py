"""Streamlit dashboard for local-first LLM / RAG quality assurance."""

from __future__ import annotations

import json
import os
import tempfile
import time
from typing import Any, Literal

import pandas as pd
import streamlit as st

from src.loader import ContextChunk, EvalRecord, load_data
from src.metrics import (
    MODEL_PRESETS,
    ClaimEvaluation,
    ClaimStatus,
    EvaluationResult,
    LLMEvaluator,
)

DEFAULT_CHAT_FILE = "data/chat_history.json"
DEFAULT_CTX_FILE = "data/context_data.json"
DEFAULT_THRESHOLD = 0.70

_BadgeColor = Literal[
    "red", "orange", "yellow", "blue", "green", "violet", "gray", "grey", "primary"
]

_CLAIM_BADGE_MAP: dict[ClaimStatus, tuple[_BadgeColor, str]] = {
    "Supported": ("green", ":material/check_circle:"),
    "Unsupported": ("orange", ":material/help:"),
    "Contradicted": ("red", ":material/cancel:"),
}


def _escape_dollars(text: str) -> str:
    """Prevent Streamlit markdown from treating currency signs as KaTeX math."""
    return text.replace("$", r"\$")


@st.cache_resource(show_spinner=False)
def _get_evaluator(relevance_model: str, nli_model: str) -> LLMEvaluator:
    return LLMEvaluator(relevance_model=relevance_model, nli_model=nli_model)


def _load_uploaded_dataset(
    chat_bytes: bytes,
    ctx_bytes: bytes,
    *,
    include_all_turns: bool,
) -> tuple[list[EvalRecord], list[str]]:
    """Persist uploaded JSON payloads temporarily so load_data can parse and repair them."""
    chat_path: str | None = None
    ctx_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as f_chat:
            f_chat.write(chat_bytes)
            chat_path = f_chat.name
        with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as f_ctx:
            f_ctx.write(ctx_bytes)
            ctx_path = f_ctx.name
        return load_data(chat_path, ctx_path, include_all_turns=include_all_turns)
    finally:
        for path in (chat_path, ctx_path):
            if path and os.path.exists(path):
                os.unlink(path)


def _build_playground_record(query: str, context: str, response: str) -> list[EvalRecord]:
    raw_chunks = [p.strip() for p in context.split("\n\n") if p.strip()]
    chunks: list[ContextChunk] = [
        {
            "id": idx + 1,
            "text": text,
            "source_url": None,
            "retrieval_score": None,
            "used": True,
        }
        for idx, text in enumerate(raw_chunks)
    ]
    return [
        {
            "query": query.strip(),
            "response": response.strip(),
            "context": context.strip(),
            "chunks": chunks,
            "turn": None,
            "evaluation_note": None,
            "query_found": bool(query.strip()),
        }
    ]


def _render_styles() -> None:
    st.markdown(
        """
        <style>
            div[data-testid="stMetricValue"] {
                font-variant-numeric: tabular-nums;
                font-size: 28px;
                font-weight: 500;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_claim_card(idx: int, claim: ClaimEvaluation) -> None:
    status: ClaimStatus = claim["status"]
    color, icon = _CLAIM_BADGE_MAP[status]
    with st.container(border=True):
        c_left, c_right = st.columns([4, 2], vertical_alignment="center")
        with c_left:
            st.markdown(f"**Claim {idx}:** {_escape_dollars(claim['claim'])}")
        with c_right:
            st.badge(
                f"{status} · {claim['support_score']:.2f}",
                icon=icon,
                color=color,
            )

        st.caption(
            f"Entailment: {claim['entailment']:.3f}  |  "
            f"Neutral: {claim['neutral']:.3f}  |  "
            f"Contradiction: {claim['contradiction']:.3f}"
        )
        with st.expander("Matched context evidence", expanded=status != "Supported"):
            st.write(_escape_dollars(claim["evidence"]))
            if claim.get("source_url"):
                st.caption(f"Source: {claim['source_url']}")


def _render_context_explorer(chunks: list[ContextChunk]) -> None:
    if not chunks:
        st.info("No structured context chunks available for this case.")
        return

    c_filter, c_toggle = st.columns([3, 1], vertical_alignment="bottom")
    with c_filter:
        search_term = st.text_input(
            "Filter retrieved chunks",
            placeholder="Search by keyword, price, or hotel name",
            key="chunk_search_input",
        )
    has_used_flags = any(c["used"] for c in chunks)
    with c_toggle:
        only_used = (
            st.toggle("Only vectors_used", value=False, key="only_used_chunks")
            if has_used_flags
            else False
        )

    filtered = [
        c
        for c in chunks
        if (not only_used or c["used"])
        and (not search_term.strip() or search_term.strip().lower() in c["text"].lower())
    ]

    st.caption(f"Showing {len(filtered)} of {len(chunks)} retrieved chunk(s)")
    for idx, chunk in enumerate(filtered, start=1):
        with st.container(border=True):
            meta_parts = [f"Chunk #{idx}"]
            if chunk["id"] is not None:
                meta_parts.append(f"ID {chunk['id']}")
            if chunk["retrieval_score"] is not None:
                meta_parts.append(f"Vector score {chunk['retrieval_score']:.3f}")
            header_col, badge_col = st.columns([5, 1], vertical_alignment="center")
            with header_col:
                st.markdown(f"**{' · '.join(meta_parts)}**")
            with badge_col:
                if chunk["used"]:
                    st.badge("Used", color="green")
            st.write(_escape_dollars(chunk["text"]))
            if chunk["source_url"]:
                st.caption(chunk["source_url"])


def main() -> None:
    """Render the Streamlit evaluation dashboard."""
    st.set_page_config(
        page_title="RAG Quality Bench",
        page_icon=":material/fact_check:",
        layout="wide",
    )
    _render_styles()

    st.title("RAG Quality Bench")
    st.caption(
        "Local-first evaluation for answer relevance, context retrieval quality, "
        "and claim-level hallucination detection"
    )

    # ── Sidebar Controls ─────────────────────────────────────────────
    with st.sidebar:
        st.header("Evaluation setup")

        source_mode = st.segmented_control(
            "Data source",
            options=["Sample dataset", "Upload JSON", "Playground"],
            default="Sample dataset",
        ) or "Sample dataset"

        include_all_turns = False
        uploaded_chat = None
        uploaded_ctx = None
        pg_query = ""
        pg_context = ""
        pg_response = ""

        if source_mode == "Sample dataset":
            st.caption(f"Chat: `{DEFAULT_CHAT_FILE}`\n\nContext: `{DEFAULT_CTX_FILE}`")
            include_all_turns = st.toggle(
                "Evaluate all conversation turns",
                value=False,
                help="Evaluate every User/AI turn pair instead of only the target evaluation turn.",
            )
        elif source_mode == "Upload JSON":
            uploaded_chat = st.file_uploader("Chat history JSON", type=["json"])
            uploaded_ctx = st.file_uploader("Context data JSON", type=["json"])
            include_all_turns = st.toggle("Evaluate all conversation turns", value=False)
        else:
            pg_query = st.text_area(
                "User query",
                value="How much do rooms at Gopal Mansion cost per night?",
                height=72,
            )
            pg_context = st.text_area(
                "Retrieved context (separate chunks with blank lines)",
                value=(
                    "Gopal Mansion is a 50-room guest house near the clinic. "
                    "An air-conditioned room with TV and bath costs Rs 800 per night.\n\n"
                    "Happy Home Hotel offers single rooms for Rs 1400 and double rooms for Rs 2000."
                ),
                height=140,
            )
            pg_response = st.text_area(
                "AI response",
                value=(
                    "Gopal Mansion air-conditioned rooms cost Rs 800 per night. "
                    "Our clinic also provides subsidized AC rooms for Rs 2000 per night."
                ),
                height=110,
            )

        st.divider()
        preset_name = st.selectbox(
            "Local model preset",
            options=list(MODEL_PRESETS.keys()),
            index=0,
        )
        threshold = st.slider(
            "Faithfulness threshold",
            min_value=0.0,
            max_value=1.0,
            value=DEFAULT_THRESHOLD,
            step=0.05,
        )
        st.caption(f"Responses scoring below {threshold:.2f} are flagged as hallucinations")

        run_btn = st.button(
            "Run evaluation",
            type="primary",
            icon=":material/play_arrow:",
            use_container_width=True,
        )

    # ── Execution & Session Persistence ──────────────────────────────
    if run_btn:
        dataset: list[EvalRecord] = []
        logs: list[str] = []

        with st.spinner("Loading and validating input records..."):
            if source_mode == "Sample dataset":
                dataset, logs = load_data(
                    DEFAULT_CHAT_FILE,
                    DEFAULT_CTX_FILE,
                    include_all_turns=include_all_turns,
                )
            elif source_mode == "Upload JSON":
                if uploaded_chat is None or uploaded_ctx is None:
                    st.error("Upload both chat history and context data JSON files to evaluate.")
                    st.stop()
                dataset, logs = _load_uploaded_dataset(
                    uploaded_chat.getvalue(),
                    uploaded_ctx.getvalue(),
                    include_all_turns=include_all_turns,
                )
            else:
                if not pg_query.strip() or not pg_context.strip() or not pg_response.strip():
                    st.error("Provide a query, retrieved context, and AI response in Playground mode.")
                    st.stop()
                dataset = _build_playground_record(pg_query, pg_context, pg_response)

        if not dataset:
            for log in logs:
                st.error(log)
            st.error("Evaluation stopped because no valid evaluation cases were found.")
            st.stop()

        rel_model, nli_model = MODEL_PRESETS[preset_name]
        with st.spinner(f"Initializing local models ({rel_model} + {nli_model})..."):
            evaluator = _get_evaluator(rel_model, nli_model)

        eval_results: list[EvaluationResult] = []
        progress = st.progress(0.0, text="Evaluating claims against retrieved context...")
        t_batch_start = time.perf_counter()
        for idx, item in enumerate(dataset):
            res = evaluator.evaluate(
                item["query"],
                item["response"],
                item["context"],
                chunks=item.get("chunks"),
            )
            eval_results.append(res)
            progress.progress((idx + 1) / len(dataset))
        progress.empty()

        st.session_state["eval_payload"] = {
            "dataset": dataset,
            "results": eval_results,
            "logs": logs,
            "preset_name": preset_name,
            "models": {"embedding": rel_model, "nli": nli_model},
            "total_ms": (time.perf_counter() - t_batch_start) * 1000.0,
        }

    payload: dict[str, Any] | None = st.session_state.get("eval_payload")
    if payload is None:
        st.info(
            "Select a data source and threshold in the sidebar, then click **Run evaluation**.",
            icon=":material/info:",
        )
        return

    dataset = payload["dataset"]
    eval_results = payload["results"]
    logs = payload["logs"]

    if logs:
        with st.expander(f"Input validation logs ({len(logs)})", expanded=False):
            for log in logs:
                if "Error" in log:
                    st.error(log)
                else:
                    st.warning(log)

    # ── Batch Summary Header ─────────────────────────────────────────
    avg_faith = sum(r["faithfulness"] for r in eval_results) / len(eval_results)
    avg_ans_rel = sum(r["answer_relevance"] for r in eval_results) / len(eval_results)
    avg_ctx_rel = sum(r["context_relevance"] for r in eval_results) / len(eval_results)
    pass_count = sum(1 for r in eval_results if r["faithfulness"] >= threshold)

    head_left, head_right = st.columns([5, 1], vertical_alignment="center")
    with head_left:
        st.caption(
            f"Preset: `{payload['preset_name']}`  ·  "
            f"Evaluated {len(dataset)} case(s) in {payload['total_ms']:.0f} ms"
        )
    with head_right:
        export_blob = json.dumps(
            {
                "preset": payload["preset_name"],
                "models": payload["models"],
                "threshold": threshold,
                "cases": [
                    {
                        "case": i + 1,
                        "turn": rec.get("turn"),
                        "query": rec["query"],
                        "response": rec["response"],
                        "passed": res["faithfulness"] >= threshold,
                        **res,
                    }
                    for i, (rec, res) in enumerate(zip(dataset, eval_results, strict=True))
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
        st.download_button(
            "Export JSON",
            data=export_blob,
            file_name="rag_evaluation_report.json",
            mime="application/json",
            icon=":material/download:",
            use_container_width=True,
        )

    faith_delta_color: Literal["normal", "inverse"] = (
        "normal" if avg_faith >= threshold else "inverse"
    )
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric(
            "Faithfulness",
            f"{avg_faith:.2f}",
            delta=f"{avg_faith - threshold:+.2f} vs threshold",
            delta_color=faith_delta_color,
        )
    with k2:
        st.metric("Answer relevance", f"{avg_ans_rel:.2f}")
    with k3:
        st.metric("Context relevance", f"{avg_ctx_rel:.2f}")
    with k4:
        st.metric("Cases passed", f"{pass_count}/{len(eval_results)}")

    # ── Multi-case Overview Table & Chart ────────────────────────────
    if len(dataset) > 1:
        with st.expander("Batch comparison across turns", expanded=True):
            rows = []
            for idx, (rec, res) in enumerate(zip(dataset, eval_results, strict=True)):
                label = f"Turn {rec['turn']}" if rec.get("turn") is not None else f"Case {idx + 1}"
                rows.append(
                    {
                        "Case": label,
                        "Faithfulness": round(res["faithfulness"], 3),
                        "Answer relevance": round(res["answer_relevance"], 3),
                        "Context relevance": round(res["context_relevance"], 3),
                        "Claims supported": f"{res['supported_claims']}/{res['total_claims']}",
                        "Status": "PASS" if res["faithfulness"] >= threshold else "HALLUCINATION",
                    }
                )
            df = pd.DataFrame(rows)
            col_table, col_chart = st.columns([3, 2])
            with col_table:
                st.dataframe(df, hide_index=True, use_container_width=True)
            with col_chart:
                chart_df = df.set_index("Case")[
                    ["Faithfulness", "Answer relevance", "Context relevance"]
                ]
                st.bar_chart(chart_df, height=240)

    # ── Case Selection & Detailed Tabs ───────────────────────────────
    if len(dataset) > 1:
        case_labels = [
            (
                f"Case {i + 1}"
                + (f" (Turn {rec['turn']})" if rec.get("turn") is not None else "")
                + (" — Flagged" if res["faithfulness"] < threshold else " — Passed")
            )
            for i, (rec, res) in enumerate(zip(dataset, eval_results, strict=True))
        ]
        selected_label = st.selectbox("Inspect case", options=case_labels, index=0)
        case_idx = case_labels.index(selected_label)
    else:
        case_idx = 0

    active_record = dataset[case_idx]
    active_result = eval_results[case_idx]
    active_passed = active_result["faithfulness"] >= threshold

    if active_passed:
        st.success(
            f"Grounded response — Faithfulness {active_result['faithfulness']:.2f} "
            f"(>= {threshold:.2f}), {active_result['supported_claims']}/{active_result['total_claims']} "
            f"claims supported in {active_result['latency_ms']:.0f} ms",
            icon=":material/verified:",
        )
    else:
        st.error(
            f"Hallucination detected — Faithfulness {active_result['faithfulness']:.2f} "
            f"(< {threshold:.2f}), {active_result['supported_claims']}/{active_result['total_claims']} "
            f"claims supported in {active_result['latency_ms']:.0f} ms",
            icon=":material/warning:",
        )

    tab_audit, tab_context = st.tabs(["Claim audit & conversation", "Retrieved context explorer"])

    with tab_audit:
        col_chat, col_claims = st.columns([1, 1], gap="large")

        with col_chat:
            st.subheader("Conversation")
            with st.container(border=True):
                with st.chat_message("user"):
                    st.markdown("**User query**")
                    st.write(_escape_dollars(active_record["query"]))

                with st.chat_message("assistant"):
                    st.markdown("**AI response**")
                    st.markdown(_escape_dollars(active_record["response"]))

            eval_note = active_record.get("evaluation_note")
            if eval_note:
                st.info(
                    f"**Dataset ground-truth note:** {_escape_dollars(eval_note)}",
                    icon=":material/sticky_note_2:",
                )

            c_sub1, c_sub2, c_sub3 = st.columns(3)
            with c_sub1:
                st.metric("Answer relevance", f"{active_result['answer_relevance']:.2f}")
            with c_sub2:
                st.metric("Context relevance", f"{active_result['context_relevance']:.2f}")
            with c_sub3:
                st.metric("Eval latency", f"{active_result['latency_ms']:.0f} ms")

        with col_claims:
            st.subheader("Claim-by-claim verification")
            if not active_result["claims"]:
                st.warning("No atomic claims could be extracted for verification.")
            else:
                for c_idx, claim_item in enumerate(active_result["claims"], start=1):
                    _render_claim_card(c_idx, claim_item)

    with tab_context:
        _render_context_explorer(active_record.get("chunks", []))


if __name__ == "__main__":
    main()
