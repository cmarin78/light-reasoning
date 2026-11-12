# CPU Cross-Encoder Reranker

Status: **implemented** — `src/retrieval/reranker.py` re-scores the two
retrieval channels of Synap before anything reaches the 14B model.

---

## 1. Why a reranker

Synap retrieves through two channels, and both are noisy:

1. **`web_search`** — raw SearXNG snippets (5-10 per query) with wildly
   different information density.
2. **Associative memory** — USearch HNSW neighbours plus the KùzuDB graph
   expansion; the bi-encoder cosine similarity is a weak relevance signal
   (a concept can be semantically close and still be irrelevant to the
   question).

The bi-encoder and the lexical search both over-retrieve. A cross-encoder
reads the *pair* (question, candidate) and re-scores it, which removes the
semantic noise before the tokens reach the model.

## 2. `CognitiveReranker`

```python
reranker = CognitiveReranker(model_path=None, max_length=256, num_threads=4)
ranked = reranker.rerank(query, documents, top_k=3)
order  = reranker.rerank_indices(query, documents, top_k=3)
scores = reranker.score(query, documents)
```

* **Documents** may be plain strings or mappings (`title`, `snippet`,
  `content`, `summary`, `name`); mappings are returned enriched with a
  `rerank_score` key.
* **Output** — the documents ordered by descending relevance, truncated to
  `top_k`.
* **Backends** — `reranker.backend` reports `"onnx"` or `"lexical"`.

### 2.1 ONNX cross-encoder (CPU only)

A quantised ONNX cross-encoder (`bge-reranker-base` or
`ms-marco-MiniLM-L-6-v2`) is executed through `onnxruntime` with:

* `providers=["CPUExecutionProvider"]` — **0 MB of VRAM** is used, the 16 GB
  card stays exclusively for the KV cache and the model weights;
* `intra_op_num_threads=4`, `inter_op_num_threads=1` — the reranker uses the
  9950X without starving the inference loop;
* graph optimisation enabled at load time.

The weights are discovered in this order: the `SYNAP_RERANKER_MODEL`
environment variable, then `./models/reranker/model_quantized.onnx`,
`./models/bge-reranker-base/onnx/model_quantized.onnx`,
`./models/ms-marco-MiniLM-L-6-v2/onnx/model_quantized.onnx` and
`~/.cache/synap/reranker/model_quantized.onnx`; the matching `tokenizer.json`
is resolved the same way.

The optional dependencies are declared as an extra:

```bash
pip install "synap[rerank]"     # onnxruntime + tokenizers
```

### 2.2 Lexical fallback (deterministic)

When `onnxruntime`, `tokenizers` or the model file are missing, the reranker
falls back to a deterministic hybrid score, so the system never fails in a
minimal environment and the ranking stays reproducible:

$$
\text{score}(d) = 0.55\,\widehat{\text{BM25}}(d) + 0.25\,\text{Jaccard}_3(d) + 0.20\,\text{coverage}(d)
$$

* **BM25** ($k_1 = 1.5$, $b = 0.75$) over the candidate pool, so a term
  shared by every candidate carries less information.
* **Jaccard** similarity of the character 3-grams (catches morphological
  variants such as *cache* / *caching*).
* **Coverage** of the distinct query terms, which favours the snippet that
  actually answers the question over one that merely repeats a keyword.

The tokens are lower-cased, stop-word filtered and lightly stemmed
(`stores → store`, `caching → cach`), so *stores* and *store* match.

## 3. Integration

### 3.1 `web_search` (`src/mcp/tools/web_search.py`)

SearXNG is asked for a **wider pool** (3× the requested count, at least 10
and at most 15 results); the pool is reranked and only the best
`max_results` snippets are returned:

```json
{"query": "...", "total_found": 3, "results": [...], "status": "success",
 "pool_size": 10, "reranked": true, "reranker": "lexical"}
```

### 3.2 Associative memory (`src/cli/chat_session.py`)

The fast path re-scores both retrieved families against the last user turn
before they are injected into the 14B context:

* the **concepts** returned by the HNSW search are re-ranked against the
  question, so the spurious nodes never become spreading-activation seeds;
* the **rolling buffer turns** are re-ranked as well, and the most relevant
  ones are injected into Zone 3 (kept chronological for the model).

The reranking cost is negligible: the lexical backend scores ten candidates
in well under a millisecond, so the < 50 ms fast-path budget is untouched
(measured fast path: **1.5 ms** average).

## 4. Verification

`tests/test_reranker.py` covers:

* the **semantic ordering** — the snippet that answers the question outranks
  the generic filler;
* the **fallback** — no ONNX runtime, no model file, deterministic order;
* the **latency** — ten candidates reranked in < 30 ms (worst case) and
  < 20 ms (average);
* the **`web_search` integration** — a stubbed SearXNG pool is reranked, the
  result is truncated to `max_results` and carries the scores.

```bash
.venv/bin/python -m pytest tests/test_reranker.py -q
.venv/bin/python -m mypy --strict src tests
```
