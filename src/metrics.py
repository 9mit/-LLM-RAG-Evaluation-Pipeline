"""Local NLP-based evaluation metrics for LLM / RAG responses.

Implements the local-first RAG Triad without external API calls:
- **Answer Relevance**: Semantic alignment between user query and response.
- **Context Relevance**: Retrieval quality between user query and context chunks.
- **Faithfulness / Groundedness**: Claim-level Natural Language Inference (NLI)
  across the full context using hybrid (semantic + lexical/numeric) retrieval
  with sliding sentence-boundary windows and ordered chunk extracts.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from collections.abc import Mapping, Sequence
from typing import Any, Literal, TypedDict

import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

logger = logging.getLogger(__name__)

# Default local models (lightweight, CPU-friendly, no trust_remote_code needed)
DEFAULT_RELEVANCE_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-small"

# Legacy model identifiers kept for benchmarking / optional selection
LEGACY_RELEVANCE_MODEL = "all-MiniLM-L6-v2"
LEGACY_NLI_MODEL = "cross-encoder/nli-distilroberta-base"

MODEL_PRESETS: dict[str, tuple[str, str]] = {
    "Modern Balanced (BGE-Small + DeBERTa-v3)": (
        DEFAULT_RELEVANCE_MODEL,
        DEFAULT_NLI_MODEL,
    ),
    "Legacy Fast (MiniLM-L6 + DistilRoBERTa)": (
        LEGACY_RELEVANCE_MODEL,
        LEGACY_NLI_MODEL,
    ),
}

_ABBREV_RE = re.compile(
    r"\b(?:Dr|Mr|Mrs|Ms|Prof|Rs|St|No|Opp|Approx|Tel|Ltd|Inc|Dept|Co|Jr|Sr|vs|etc|e\.g|i\.e|U\.S|U\.K)\.$",
    re.IGNORECASE,
)
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z][a-z])")
_URL_RE = re.compile(r"https?://\S+")
_NUM_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")
_TOKEN_RE = re.compile(r"[a-z]+|\d+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
        "could", "do", "does", "for", "from", "had", "has", "have", "he", "her",
        "here", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its",
        "may", "me", "more", "most", "my", "no", "not", "of", "on", "or", "our",
        "out", "she", "should", "so", "some", "such", "than", "that", "the",
        "their", "them", "then", "there", "these", "they", "this", "those", "to",
        "too", "us", "very", "was", "we", "were", "what", "when", "where",
        "which", "who", "will", "with", "would", "you", "your",
    }
)

_DEFAULT_NLI_INDICES = (0, 1, 2)  # (contradiction, entailment, neutral)
_SUPPORT_THRESHOLD = 0.60
_CONTRADICTION_THRESHOLD = 0.70


ClaimStatus = Literal["Supported", "Unsupported", "Contradicted"]


class ClaimEvaluation(TypedDict):
    """Per-claim faithfulness breakdown returned by :meth:`LLMEvaluator.evaluate`."""

    claim: str
    status: ClaimStatus
    support_score: float
    entailment: float
    contradiction: float
    neutral: float
    evidence: str
    source_url: str | None


class EvaluationResult(TypedDict):
    """Full RAG Triad + claim-level evaluation report for one test case."""

    answer_relevance: float
    context_relevance: float
    faithfulness: float
    mean_claim_score: float
    min_claim_score: float
    supported_claims: int
    unsupported_claims: int
    contradicted_claims: int
    total_claims: int
    claims: list[ClaimEvaluation]
    latency_ms: float


def _normalize_text_for_nlp(text: str) -> str:
    """Strip markdown syntax, URLs, and number commas for cleaner NLP inference."""
    text = re.sub(r"\[([^\]]*)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\*{1,2}([^*]+)\*{1,2}", r"\1", text)
    text = _CAMEL_SPLIT_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _NUM_COMMA_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences while respecting common abbreviations."""
    normalized = _normalize_text_for_nlp(text.replace("\n", ". "))
    if not normalized:
        return []
    raw_parts = re.split(r"(?<=[.!?])\s+", normalized)
    merged: list[str] = []
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        if merged and _ABBREV_RE.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    # Keep substantive sentences, but fall back to full normalized text if short
    filtered = [p for p in merged if len(p) > 4]
    return filtered or [normalized]


def _lexical_overlap(claim: str, passage: str) -> float:
    """Compute non-stopword alphanumeric + numeric overlap between claim and passage."""
    claim_tokens = {
        t
        for t in _TOKEN_RE.findall(claim.lower())
        if (len(t) >= 2 and t not in _STOPWORDS) or t.isdigit()
    }
    passage_tokens = {
        t
        for t in _TOKEN_RE.findall(passage.lower())
        if (len(t) >= 2 and t not in _STOPWORDS) or t.isdigit()
    }
    if not claim_tokens:
        return 0.0
    claim_nums = {t for t in claim_tokens if t.isdigit()}
    tok_hit = len(claim_tokens & passage_tokens) / len(claim_tokens)
    if claim_nums:
        num_hit = len(claim_nums & passage_tokens) / len(claim_nums)
        return 0.6 * tok_hit + 0.4 * num_hit
    return tok_hit


def _resolve_nli_indices(nli_model: Any) -> tuple[int, int, int]:
    """Read (contradiction, entailment, neutral) indices from model config."""
    try:
        id2label = nli_model.model.config.id2label
    except AttributeError:
        return _DEFAULT_NLI_INDICES

    if not isinstance(id2label, dict) or len(id2label) < 3:
        return _DEFAULT_NLI_INDICES

    con_idx: int | None = None
    ent_idx: int | None = None
    neu_idx: int | None = None
    for idx, label in id2label.items():
        low = str(label).lower()
        int_idx = int(idx)
        if "contradict" in low:
            con_idx = int_idx
        elif "entail" in low:
            ent_idx = int_idx
        elif "neutral" in low:
            neu_idx = int_idx

    if con_idx is not None and ent_idx is not None and neu_idx is not None:
        return con_idx, ent_idx, neu_idx
    return _DEFAULT_NLI_INDICES


class LLMEvaluator:
    """Compute answer relevance, context relevance, and claim-level faithfulness."""

    def __init__(
        self,
        device: str | None = None,
        *,
        relevance_model: str = DEFAULT_RELEVANCE_MODEL,
        nli_model: str = DEFAULT_NLI_MODEL,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.relevance_model_name = relevance_model
        self.nli_model_name = nli_model
        logger.info(
            "Initializing local models (%s, %s) on %s",
            relevance_model,
            nli_model,
            self.device,
        )

        self.embed_model = SentenceTransformer(relevance_model, device=self.device)
        self.nli_model = CrossEncoder(nli_model, device=self.device)
        self._con_idx, self._ent_idx, self._neu_idx = _resolve_nli_indices(self.nli_model)
        self._index_cache: tuple[str, list[str], list[int], list[str], list[int], np.ndarray, np.ndarray] | None = None

    def calc_relevance(self, query: str, response: str) -> float:
        """Semantic similarity between *query* and *response* (0.0–1.0)."""
        if not query or not query.strip() or not response or not response.strip():
            return 0.0

        clean_query = _normalize_text_for_nlp(query) or query.strip()
        clean_resp = _normalize_text_for_nlp(response) or response.strip()
        embeddings = self.embed_model.encode(
            [clean_query, clean_resp],
            normalize_embeddings=True,
        )
        score = float(np.dot(embeddings[0], embeddings[1]))
        return float(np.clip(score, 0.0, 1.0))

    def calc_context_relevance(
        self,
        query: str,
        context: str | Sequence[str],
        *,
        chunks: Sequence[Mapping[str, Any]] | None = None,
    ) -> float:
        """Measure how well retrieved context matches *query* (top-3 mean cosine)."""
        if not query or not query.strip():
            return 0.0
        chunk_texts, _ = self._extract_chunk_texts(context, chunks)
        if not chunk_texts:
            return 0.0

        clean_query = _normalize_text_for_nlp(query) or query.strip()
        normalized_chunks = [_normalize_text_for_nlp(c) or c for c in chunk_texts]
        q_emb = self.embed_model.encode([clean_query], normalize_embeddings=True)[0]
        c_embs = self.embed_model.encode(normalized_chunks, normalize_embeddings=True)
        sims = np.sort(c_embs @ q_emb)[::-1]
        top_k = sims[: min(3, len(sims))]
        return float(np.clip(np.mean(top_k), 0.0, 1.0))

    def calc_faithfulness(
        self,
        context: str,
        response: str,
        *,
        chunks: Sequence[Mapping[str, Any]] | None = None,
    ) -> float:
        """Check if *response* claims are grounded across the full *context* (0.0–1.0)."""
        if not context or not context.strip() or not response or not response.strip():
            return 0.0
        claim_evals = self._evaluate_claims(context, response, chunks=chunks)
        if not claim_evals:
            return 0.0
        scores = [c["support_score"] for c in claim_evals]
        return float(np.clip(0.65 * np.mean(scores) + 0.35 * np.min(scores), 0.0, 1.0))

    def evaluate(
        self,
        query: str,
        response: str,
        context: str,
        *,
        chunks: Sequence[Mapping[str, Any]] | None = None,
    ) -> EvaluationResult:
        """Run full RAG Triad + claim-level verification in one pass."""
        t0 = time.perf_counter()

        ans_rel = self.calc_relevance(query, response)
        ctx_rel = self.calc_context_relevance(query, context, chunks=chunks)
        claim_evals = self._evaluate_claims(context, response, chunks=chunks)

        if claim_evals:
            scores = [c["support_score"] for c in claim_evals]
            mean_score = float(np.mean(scores))
            min_score = float(np.min(scores))
            faith = float(np.clip(0.65 * mean_score + 0.35 * min_score, 0.0, 1.0))
        else:
            mean_score = 0.0
            min_score = 0.0
            faith = 0.0

        supported = sum(1 for c in claim_evals if c["status"] == "Supported")
        contradicted = sum(1 for c in claim_evals if c["status"] == "Contradicted")
        unsupported = len(claim_evals) - supported - contradicted
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "answer_relevance": ans_rel,
            "context_relevance": ctx_rel,
            "faithfulness": faith,
            "mean_claim_score": mean_score,
            "min_claim_score": min_score,
            "supported_claims": supported,
            "unsupported_claims": unsupported,
            "contradicted_claims": contradicted,
            "total_claims": len(claim_evals),
            "claims": claim_evals,
            "latency_ms": latency_ms,
        }

    def _extract_chunk_texts(
        self,
        context: str | Sequence[str],
        chunks: Sequence[Mapping[str, Any]] | None = None,
    ) -> tuple[list[str], list[str | None]]:
        if chunks:
            texts: list[str] = []
            urls: list[str | None] = []
            for item in chunks:
                text = str(item.get("text") or "").strip()
                if text:
                    texts.append(text)
                    raw_url = item.get("source_url")
                    urls.append(str(raw_url) if raw_url else None)
            if texts:
                return texts, urls

        if isinstance(context, str):
            parts = [p.strip() for p in re.split(r"\n{2,}", context) if p.strip()]
            if not parts and context.strip():
                parts = [context.strip()]
            return parts, [None] * len(parts)

        parts = [str(p).strip() for p in context if str(p).strip()]
        return parts, [None] * len(parts)

    def _evaluate_claims(
        self,
        context: str,
        response: str,
        *,
        chunks: Sequence[Mapping[str, Any]] | None = None,
    ) -> list[ClaimEvaluation]:
        if not context or not context.strip() or not response or not response.strip():
            return []

        chunk_texts, chunk_urls = self._extract_chunk_texts(context, chunks)
        if not chunk_texts:
            return []

        claims = _split_sentences(response)
        if not claims:
            return []

        cache_key = hashlib.sha256("\x1f".join(chunk_texts).encode("utf-8")).hexdigest()
        if self._index_cache is not None and self._index_cache[0] == cache_key:
            _, sent_texts, sent_chunk_ids, dedup_fine, dedup_fine_cids, s_embs, f_embs = (
                self._index_cache
            )
        else:
            # Build sentence index & overlapping 2-sentence windows across ALL chunks
            sent_texts = []
            sent_chunk_ids = []
            fine_windows: list[str] = []
            fine_window_cids: list[int] = []

            for cid, ch in enumerate(chunk_texts):
                sents = _split_sentences(ch)
                for si, s in enumerate(sents):
                    words = s.split()
                    if len(words) > 90:
                        for start in range(0, len(words), 50):
                            sub = " ".join(words[start : start + 80])
                            sent_texts.append(sub)
                            sent_chunk_ids.append(cid)
                    else:
                        sent_texts.append(s)
                        sent_chunk_ids.append(cid)

                    w2 = " ".join(sents[si : si + 2])
                    w2_words = w2.split()
                    if len(w2_words) <= 140:
                        fine_windows.append(w2)
                        fine_window_cids.append(cid)
                    else:
                        truncated = " ".join(w2_words[:140])
                        fine_windows.append(truncated)
                        fine_window_cids.append(cid)

            # Deduplicate fine windows while keeping chunk mapping
            dedup_fine = []
            dedup_fine_cids = []
            seen_windows: set[str] = set()
            for w, cid in zip(fine_windows, fine_window_cids, strict=True):
                if w and w not in seen_windows:
                    seen_windows.add(w)
                    dedup_fine.append(w)
                    dedup_fine_cids.append(cid)

            if not dedup_fine or not sent_texts:
                return []

            s_embs = np.asarray(self.embed_model.encode(sent_texts, normalize_embeddings=True))
            f_embs = np.asarray(self.embed_model.encode(dedup_fine, normalize_embeddings=True))
            self._index_cache = (
                cache_key,
                sent_texts,
                sent_chunk_ids,
                dedup_fine,
                dedup_fine_cids,
                s_embs,
                f_embs,
            )

        c_embs = np.asarray(self.embed_model.encode(claims, normalize_embeddings=True))

        # Gather candidate passages for all claims first so NLI runs in one batch
        per_claim_cands: list[list[tuple[str, int]]] = []
        all_pairs: list[tuple[str, str]] = []
        claim_slices: list[tuple[int, int]] = []

        for ci, claim in enumerate(claims):
            q_emb = c_embs[ci]

            # 1. Top hybrid & top lexical fine windows
            f_sem = f_embs @ q_emb
            f_lex = np.array([_lexical_overlap(claim, w) for w in dedup_fine])
            f_hyb = 0.65 * f_sem + 0.35 * f_lex

            cand_entries: list[tuple[str, int]] = []
            seen_cand: set[str] = set()
            for idx in np.argsort(f_hyb)[::-1][:3]:
                w = dedup_fine[int(idx)]
                if w not in seen_cand:
                    seen_cand.add(w)
                    cand_entries.append((w, dedup_fine_cids[int(idx)]))
            for idx in np.argsort(f_lex)[::-1][:2]:
                w = dedup_fine[int(idx)]
                if w not in seen_cand:
                    seen_cand.add(w)
                    cand_entries.append((w, dedup_fine_cids[int(idx)]))

            # 2. Synthesized ordered extracts from top-2 chunks (captures compound claims)
            s_sem = s_embs @ q_emb
            s_lex = np.array([_lexical_overlap(claim, w) for w in sent_texts])
            s_hyb = 0.65 * s_sem + 0.35 * s_lex

            chunk_best: dict[int, float] = {}
            for idx, score in enumerate(s_hyb):
                cid = sent_chunk_ids[idx]
                f_score = float(score)
                if cid not in chunk_best or f_score > chunk_best[cid]:
                    chunk_best[cid] = f_score

            for cid, _ in sorted(chunk_best.items(), key=lambda item: -item[1])[:2]:
                idxs_in_chunk = [i for i, c in enumerate(sent_chunk_ids) if c == cid]
                top_sent_idxs = sorted(sorted(idxs_in_chunk, key=lambda i: -s_hyb[i])[:4])
                extract = " ".join(sent_texts[i] for i in top_sent_idxs)
                extract_words = extract.split()
                if len(extract_words) > 180:
                    extract = " ".join(extract_words[:180])
                if extract and extract not in seen_cand:
                    seen_cand.add(extract)
                    cand_entries.append((extract, cid))

            start_idx = len(all_pairs)
            all_pairs.extend((passage, claim) for passage, _ in cand_entries)
            claim_slices.append((start_idx, len(all_pairs)))
            per_claim_cands.append(cand_entries)

        if not all_pairs:
            return []

        raw_logits = np.asarray(self.nli_model.predict(all_pairs))
        if raw_logits.ndim == 1:
            raw_logits = raw_logits[np.newaxis, :]
        all_probs = self._softmax(raw_logits)

        results: list[ClaimEvaluation] = []
        for ci, claim in enumerate(claims):
            cand_entries = per_claim_cands[ci]
            start_idx, end_idx = claim_slices[ci]
            probs = all_probs[start_idx:end_idx]

            ent_probs = probs[:, self._ent_idx]
            con_probs = probs[:, self._con_idx]
            best_support_idx = int(np.argmax(ent_probs - 0.5 * con_probs))

            # Only check contradictions on passages with meaningful topic overlap
            cand_relevances = np.array([_lexical_overlap(claim, w) for w, _ in cand_entries])
            on_topic_mask = cand_relevances >= 0.25
            best_contra_idx = (
                int(np.argmax(np.where(on_topic_mask, con_probs, -1.0)))
                if np.any(on_topic_mask)
                else 0
            )

            if (
                ent_probs[best_support_idx] >= 0.30
                and ent_probs[best_support_idx] > con_probs[best_support_idx]
            ):
                best_j = best_support_idx
            elif (
                np.any(on_topic_mask)
                and con_probs[best_contra_idx] >= _CONTRADICTION_THRESHOLD
            ):
                best_j = best_contra_idx
            else:
                # Neither supported nor contradicted: show closest retrieved evidence
                best_j = 0

            p_con = float(probs[best_j, self._con_idx])
            p_ent = float(probs[best_j, self._ent_idx])
            p_neu = float(probs[best_j, self._neu_idx])

            denom = p_ent + 0.25 * p_neu + p_con
            support_score = float(p_ent / denom) if denom > 0.0 else 0.0
            support_score = float(np.clip(support_score, 0.0, 1.0))

            if (
                bool(on_topic_mask[best_j])
                and p_con >= _CONTRADICTION_THRESHOLD
                and p_con > p_ent
            ):
                status: ClaimStatus = "Contradicted"
            elif support_score >= _SUPPORT_THRESHOLD:
                status = "Supported"
            else:
                status = "Unsupported"

            best_passage, best_cid = cand_entries[best_j]
            results.append(
                {
                    "claim": claim,
                    "status": status,
                    "support_score": support_score,
                    "entailment": p_ent,
                    "contradiction": p_con,
                    "neutral": p_neu,
                    "evidence": best_passage,
                    "source_url": chunk_urls[best_cid] if 0 <= best_cid < len(chunk_urls) else None,
                }
            )

        return results

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        """Numerically-stable softmax supporting 1D and 2D arrays."""
        arr = np.asarray(x, dtype=np.float64)
        axis = -1
        shifted = arr - np.max(arr, axis=axis, keepdims=True)
        e_x = np.exp(shifted)
        return e_x / np.sum(e_x, axis=axis, keepdims=True)
