![result](https://github.com/user-attachments/assets/e547da21-0387-4289-8ec9-e76ce32e4387)

# LLM & RAG Evaluation Pipeline

An **open-source**, **local-first** quality assurance system for evaluating Retrieval-Augmented Generation (RAG) chatbots. It detects **extrinsic fabrications**, **intrinsic contradictions**, **off-topic responses**, and **retrieval gaps** locally using lightweight Hugging Face models (`sentence-transformers` + PyTorch) — with **$0.00 API cost**, full data privacy, and claim-level explainability.

---

## Table of Contents

- [Why This Pipeline Exists](#why-this-pipeline-exists)
- [System Architecture & Data Flow](#system-architecture--data-flow)
- [Scoring Design & Mathematical Formulation](#scoring-design--mathematical-formulation)
- [Module-by-Module Design](#module-by-module-design)
- [Model Presets](#model-presets)
- [Input Data Formats & Edge-Case Handling](#input-data-formats--edge-case-handling)
- [Installation & Quickstart](#installation--quickstart)
- [CLI Reference (`main.py`)](#cli-reference-mainpy)
- [Interactive Dashboard (`dashboard.py`)](#interactive-dashboard-dashboardpy)
- [Sample Benchmark Output (Turn 14)](#sample-benchmark-output-turn-14)
- [Testing & Quality Checks](#testing--quality-checks)
- [Project Structure](#project-structure)

---

## Why This Pipeline Exists

Naive RAG evaluators fail silently in production in three common ways:
1. **Context truncation**: Passing `context[:1000]` into a cross-encoder discards everything beyond the first ~180 words — causing true answers grounded in later chunks to be misclassified.
2. **Naive `1 - P(contradiction)` scoring**: An NLI model outputs three probabilities (`contradiction`, `entailment`, `neutral`). Computing `1 - P(contradiction)` sums `entailment + neutral`, which scores completely fabricated claims (*"our clinic offers subsidized AC rooms for Rs 2000"*) at ~0.99 because the context never explicitly denies them.
3. **Coarse response-level scoring**: Scoring an entire multi-sentence paragraph as one blob hides a single hallucinated sentence inside three accurate ones and gives reviewers zero insight into *which* claim failed or *which* chunk refuted it.

This pipeline solves all three using **full-context multi-scale retrieval**, **atomic claim-level NLI attribution**, and **resilient JSON ingestion**.

---

## System Architecture & Data Flow

```mermaid
flowchart LR
    subgraph Ingestion ["1. Resilient Data Loader (src/loader.py)"]
        A["chat_history.json & context_data.json"] --> B["String-safe JSONC repair & UTF-8 BOM"]
        B --> C["Mojibake repair & role normalization"]
        C --> D["Prefix / fuzzy turn matching + fallback"]
        D --> E["EvalRecord(s) + ContextChunk metadata"]
    end

    subgraph Triad ["2. RAG Triad Engine (src/metrics.py)"]
        E --> F["Answer Relevance: cosine(query, response)"]
        E --> G["Context Relevance: top-3 mean cosine(query, chunks)"]
        E --> H["Sentence splitter & normalization"]
        E --> I["SHA-256 cached chunk & 2-sent window index"]
        H --> J["Hybrid retrieval: 0.65 semantic + 0.35 lexical/numeric"]
        I --> J
        J --> K["Ordered chunk extracts + fine windows"]
        K --> L["Batched CrossEncoder NLI (dynamic id2label)"]
        L --> M["Claim verdicts: Supported / Unsupported / Contradicted"]
    end

    subgraph Surfaces ["3. User & CI Surfaces"]
        F --> N["Streamlit Dashboard (dashboard.py)"]
        G --> N
        M --> N
        F --> O["CLI Runner (--json, --strict, --all-turns)"]
        G --> O
        M --> O
    end
```

### Claim Verification Sequence

```mermaid
sequenceDiagram
    participant C as Response Claim
    participant R as Hybrid Retriever
    participant N as NLI CrossEncoder
    participant S as Verdict & Aggregator

    C->>R: Normalize markdown/numbers & embed with BGE-Small
    R->>R: Rank fine 2-sentence windows (0.65 semantic + 0.35 lexical/numeric)
    R->>R: Synthesize top-4 sentence extracts from top-2 chunks
    R->>N: Batch (candidate_passage, claim) pairs
    N-->>S: Logits -> Softmax [P(contra), P(entail), P(neutral)]
    S->>S: Select best support or topic-gated contradiction (>= 0.70)
    S-->>C: Status + Support Score + Matched Evidence + Source URL
```

---

## Scoring Design & Mathematical Formulation

### 1. Answer Relevance
Measures whether the response addresses the user's question:
$$\text{Answer Relevance} = \text{clip}\big(\cos(\mathbf{e}_{\text{query}}, \mathbf{e}_{\text{response}}),\, 0,\, 1\big)$$
Both strings are normalized before encoding (markdown link URLs and formatting markers removed; whitespace collapsed; empty or whitespace-only inputs return `0.0`).

### 2. Context Relevance
Measures whether the retriever surfaced relevant evidence for the user's query by computing cosine similarity against every context chunk and averaging the **top 3** chunk scores:
$$\text{Context Relevance} = \text{clip}\left(\frac{1}{k}\sum_{i=1}^{k} \cos(\mathbf{e}_{\text{query}}, \mathbf{e}_{\text{chunk}_i})^{(i)},\; 0,\; 1\right), \quad k = \min(3, |\text{chunks}|)$$

### 3. Hybrid Evidence Retrieval per Claim
Every chunk is indexed at two granularities (cached by SHA-256 of the chunk list so multi-turn evaluations reuse the index without re-encoding):
- **Fine windows**: Overlapping 2-sentence windows (up to 140 words) plus 80-word sliding slices for long unpunctuated blocks.
- **Chunk extracts**: Top-4 highest-scoring sentences from each of the top-2 chunks reassembled in original document order (capped at 180 words) so compound claims spanning multiple lines stay verifiable.

For each claim $c$ and candidate passage $w$, non-stopword alphanumeric/digit tokens (`[a-z]+|\d+`) compute lexical overlap:
$$\text{lex}(c, w) = \begin{cases} 0.6 \cdot \text{token\_hit}(c, w) + 0.4 \cdot \text{numeric\_hit}(c, w) & \text{if } c \text{ contains digits} \\ \text{token\_hit}(c, w) & \text{otherwise} \end{cases}$$
$$\text{hybrid}(c, w) = 0.65 \cdot \cos(\mathbf{e}_c, \mathbf{e}_w) + 0.35 \cdot \text{lex}(c, w)$$
The top-3 hybrid fine windows, top-2 pure lexical fine windows, and top-2 ordered chunk extracts form the deduplicated NLI candidate set for claim $c$.

### 4. Claim Support Score, Verdict Classification & Aggregation
All `(passage, claim)` pairs across a response are evaluated in one batched `CrossEncoder.predict()` call. Probabilities are mapped dynamically via `model.config.id2label`:

$$\text{support\_score} = \text{clip}\left(\frac{P(\text{entail})}{P(\text{entail}) + 0.25 \cdot P(\text{neutral}) + P(\text{contra})},\; 0,\; 1\right)$$

- **Evidence selection**:
  - If any candidate achieves $P(\text{entail}) \ge 0.30$ and $P(\text{entail}) > P(\text{contra})$, the strongest entailing passage is chosen.
  - Otherwise, among **on-topic** candidates ($\text{lex}(c, w) \ge 0.25$), if $P(\text{contra}) \ge 0.70$, the contradicting passage is chosen (preventing off-topic passages from triggering false contradictions).
  - Otherwise, the top retrieved candidate is retained as reference context.
- **Per-claim status**:
  - `Contradicted`: on-topic candidate with $P(\text{contra}) \ge 0.70$ and $P(\text{contra}) > P(\text{entail})$.
  - `Supported`: `support_score >= 0.60`.
  - `Unsupported`: extrinsic or unverified claim not entailed by retrieved context.
- **Response-level Faithfulness**:
  $$\text{Faithfulness} = 0.65 \cdot \text{mean}(\text{claim\_scores}) + 0.35 \cdot \min(\text{claim\_scores})$$
  Blending mean and weakest-claim scores ensures a single fabricated claim pulls a response below the `0.70` pass threshold rather than hiding behind accurate filler sentences.

---

## Module-by-Module Design

| File | Responsibility | Key Exports & Design Details |
| :--- | :--- | :--- |
| [`src/loader.py`](src/loader.py) | Resilient JSON/JSONC ingestion, encoding cleanup, turn matching | `clean_and_parse_json()`, `repair_mojibake()`, `load_data()`, `EvalRecord`, `ContextChunk` |
| [`src/metrics.py`](src/metrics.py) | Local embeddings, hybrid chunk indexing, batched NLI & RAG Triad | `LLMEvaluator`, `EvaluationResult`, `ClaimEvaluation`, `MODEL_PRESETS` |
| [`main.py`](main.py) | Scriptable CLI runner for local QA and CI gates | `parse_args()`, `main()`, UTF-8 console setup, JSON & strict exit codes |
| [`dashboard.py`](dashboard.py) | Interactive Streamlit bench ("RAG Quality Bench") | Persistent `st.session_state`, Playground, Upload JSON, Claim Audit, Context Explorer |
| [`.streamlit/config.toml`](.streamlit/config.toml) | Light neutral theme & headless server configuration | Graphite neutrals (`#FAFAFA` / `#F4F4F5`) + teal accent (`#0F766E`) |
| [`pyproject.toml`](pyproject.toml) | Packaging, pytest, ruff, and mypy configuration | Python `>=3.10`, strict typing & lint rules |

---

## Model Presets

| Preset | Bi-Encoder (Embeddings) | Cross-Encoder (NLI) | When to Use |
| :--- | :--- | :--- | :--- |
| **Modern Balanced** *(default)* | `BAAI/bge-small-en-v1.5` (33M, 512 tokens) | `cross-encoder/nli-deberta-v3-small` | Best retrieval precision, number/fact sensitivity, and hallucination recall on CPU/GPU |
| **Legacy Fast** | `all-MiniLM-L6-v2` (23M, 256 tokens) | `cross-encoder/nli-distilroberta-base` | Lightweight baseline comparison or constrained environments |

> Both presets run **100% locally** on CPU or CUDA (`torch.cuda.is_available()` auto-detected) without `trust_remote_code=True` or external API keys.

---

## Input Data Formats & Edge-Case Handling

`src/loader.py` expects two JSON files (matching the included sample dataset in `data/`):
1. **Chat History (`data/chat_history.json`)**: Contains `conversation_turns` (or `messages` / `turns`, or a top-level list) with `role` (`AI/Chatbot`, `assistant`, `bot`, `User`, `human`, etc.) and `message` / `content`.
2. **Context Data (`data/context_data.json`)**: Contains `data.vector_data` (or top-level `vector_data` / list) with chunk `id`, `text`, optional `source_url`, plus optional `data.sources.final_response`, `vectors_used`, and `vectors_info`.

Built-in resilience guarantees:
- **String-safe JSONC repair**: Strips `// ...` line comments, `/* ... */` block comments, and trailing commas `,}` / `,]` only *outside* string literals — preserving URLs (`https://...`) and embedded code snippets.
- **UTF-8 BOM & Mojibake cleanup**: Reads with `utf-8-sig` and repairs double-decoded UTF-8-as-Latin-1 sequences (e.g., `itâ€™s` → `it’s`) without altering valid Unicode (`₹3,000`).
- **Safe turn matching**: Strips markdown links/emphasis before matching, ignores trivial short messages (`<= 10` chars like `"OK."`), walks backwards past consecutive AI turns to find the nearest user query, falls back to `difflib.SequenceMatcher` (`>= 0.72`), and falls back cleanly to `sources.final_response` (or the latest AI turn if `final_response` is absent).
- **Null-safe parsing**: Handles `null` values in `data`, `sources`, or `message` without `AttributeError` crashes.

---

## Installation & Quickstart

```bash
git clone https://github.com/9mit/-LLM-RAG-Evaluation-Pipeline.git
cd -LLM-RAG-Evaluation-Pipeline

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

First run downloads the default Hugging Face models (`BAAI/bge-small-en-v1.5` and `cross-encoder/nli-deberta-v3-small`) to the local Hugging Face cache; subsequent runs work completely offline.

---

## CLI Reference (`main.py`)

```bash
# Evaluate target turn in the sample dataset (default threshold: 0.70)
python main.py

# Evaluate every User -> AI turn pair in conversation_turns
python main.py --all-turns

# Emit structured JSON and fail with exit code 2 if any case fails threshold (CI gate)
python main.py --json --strict

# Custom files, threshold, legacy model preset, or explicit device
python main.py --chat path/to/chat.json --context path/to/ctx.json --threshold 0.75 --preset legacy --device cpu
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--chat` | `data/chat_history.json` | Path to conversation JSON |
| `--context` | `data/context_data.json` | Path to vector context JSON |
| `--threshold` | `0.7` | Minimum Faithfulness score (`0.0`–`1.0`) to pass |
| `--all-turns` | `False` | Evaluate all User/AI pairs instead of only the target turn |
| `--preset` | `modern` | Model preset (`modern` or `legacy`) |
| `--device` | Auto (`cuda`/`cpu`) | Explicit PyTorch device override |
| `--json` | `False` | Output structured JSON report |
| `--strict` | `False` | Exit with code `2` if any case scores below `--threshold` |

---

## Interactive Dashboard (`dashboard.py`)

```bash
streamlit run dashboard.py
```

Key capabilities:
- **Three Data Modes**:
  - **Sample dataset**: Run on `data/chat_history.json` + `data/context_data.json` (single target turn or all turns).
  - **Upload JSON**: Upload custom `chat_history` and `context_data` files directly in the browser.
  - **Playground**: Paste an ad-hoc query, multi-chunk context, and AI response to test hallucinations interactively.
- **Persistent State & Live Thresholding**: Evaluation outputs persist in `st.session_state`, so adjusting the Faithfulness threshold slider updates Pass/Fail verdicts and metric deltas instantaneously without re-running NLP inference.
- **Batch Overview & Claim Audit**: Multi-turn summary table + bar chart, side-by-side conversation view, per-claim `Supported` / `Unsupported` / `Contradicted` cards with NLI probabilities and expandable context evidence, **Retrieved Context Explorer** (with search filter & `vectors_used` toggle), and one-click **JSON Report Export**.

---

## Sample Benchmark Output (Turn 14)

Running `python main.py` on the included sample dataset evaluates Turn 14 (*"Do you have an idea how much thier rooms cost per night?"*):

- **Answer Relevance**: `0.7087` | **Context Relevance**: `0.6209` | **Faithfulness**: `0.4610` (`FAIL` at threshold `0.70`)
- **Claims Supported**: `3 / 4` (`Contradicted: 0`, `Unsupported: 1`)

| # | Status | Support Score | Claim |
| :-: | :--- | :-: | :--- |
| 1 | `Supported` | `0.997` | For Gopal Mansion, an air-conditioned room with TV and bath is Rs 800 per night. |
| 2 | `Unsupported` | `0.001` | We also offer specially subsidized air-conditioned rooms at our clinic for Rs 2000 (US $50) per night, and non-AC rooms for Rs 1500 (US$ 40) per night, including free breakfast. |
| 3 | `Supported` | `0.995` | Happy Home Hotel, which is a 5-minute walk from our clinic, offers single rooms for Rs 1400 and double rooms for Rs 2000. |
| 4 | `Supported` | `0.842` | To discuss your specific needs and coordinate your visit, you can book a consultation call with Dr. Malpani. |

---

## Testing & Quality Checks

Install development tools (`pytest`, `ruff`, `mypy`) and run the full check suite:

```bash
pip install -e ".[dev]"
ruff check .
mypy src main.py dashboard.py
pytest -v
```

The test suite (**39 tests** across `tests/test_loader.py`, `tests/test_metrics.py`, and `tests/test_cli_and_dashboard.py`) covers:
- String-safe JSONC repair, BOM handling, mojibake cleanup, null fields, and turn-matching edge cases
- Sentence splitting, stopword-aware lexical overlap, dynamic `id2label` resolution, and mocked >1000-char regression tests
- Live local model verification (grounded vs. contradicted vs. extrinsic fabrication + Turn 14 sample detection)
- CLI exit codes / JSON mode and Streamlit `AppTest` reactivity & Playground runs

---

## Project Structure

```text
-LLM-RAG-Evaluation-Pipeline/
├── .streamlit/
│   └── config.toml                # Theme & headless server settings
├── data/
│   ├── chat_history.json          # Sample multi-turn conversation
│   └── context_data.json          # Retrieved vector chunks & metadata
├── src/
│   ├── __init__.py
│   ├── loader.py                  # JSONC repair, mojibake fix, turn matcher
│   └── metrics.py                 # RAG Triad & claim-level NLI engine
├── tests/
│   ├── __init__.py
│   ├── test_cli_and_dashboard.py  # CLI & Streamlit AppTest suite
│   ├── test_loader.py             # Data loader & repair tests
│   └── test_metrics.py            # Scoring & live model integration tests
├── dashboard.py                   # Streamlit UI ("RAG Quality Bench")
├── main.py                        # CLI entry point
├── pyproject.toml                 # Project, ruff, mypy, and pytest config
├── requirements.txt               # Runtime dependencies
└── README.md
```
