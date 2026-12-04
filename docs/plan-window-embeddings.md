# Plan: embed chunks as windows that fit the embedder (option A)

Status: implemented and evaluated on dev, 2026-12-04. No detectable change in gold papers found; MRR +0.08 (CI touching 0) for the dense strategies; +330–600 context tokens per search; window reranking 2× slower than reranking the first 512 tokens with no gain, so `rerank_windows` defaults to false. See README, "Window embeddings: before / after". Test confirmation not run.

## Problem (measured 2026-12-04 on 7,993 chunks)

- `BAAI/bge-small-en-v1.5` reads at most 512 WordPiece tokens. Chunks are capped at 800
  **cl100k** tokens, which is 607 WordPiece tokens at the median and up to 1,647.
- 57.6 % of chunks are truncated; 26.8 % of all chunk text is never embedded.
- The reranker (`reranker_max_length: 256`) sees a median 36 % of a chunk; 83 % are cut.

## Goal

Dense retrieval and reranking see the whole chunk. Chunks stay as they are: the same IDs,
text, citations, gold data and LLM context. Only how a chunk is **scored** changes.

## Design

1. **Windows from the embedder's own tokenizer** (`ingest/windows.py`, new).
   `window_spans(text, tokenizer, max_tokens, overlap) -> list[tuple[int, int]]` gives
   character spans. It uses `return_offsets_mapping`, so the spans map back to the chunk
   text. `max_tokens = max_seq_length - 2` (CLS/SEP), with an overlap of ~64 tokens. A chunk
   that fits is one window, so ~42 % of chunks are unchanged. The longest chunk needs 4
   windows.
2. **Embedder protocol.** Add `window_spans(text)` and `max_input_tokens` to `Embedder`.
   `SentenceTransformerEmbedder` uses `model.tokenizer` / `model.max_seq_length`. The fake
   embedder in the tests splits on whitespace.
3. **Index layout** (`ingest/index.py`). Chroma stores one record per window:
   `id = "<chunk_id>#w<i>"`, chunk metadata plus `parent_id` and `window`, and the full chunk
   text as the document. That's about 1.6 records per chunk, a few tens of MB. BM25 stays
   one entry per chunk.
   - The collection metadata gets `layout: "windows-v1"`, `window_tokens` and
     `window_overlap`. If they don't match, `ChunkIndexError` says to rebuild with
     `--rebuild`, like an embedding-model change does today.
   - `count()` counts chunks (from BM25), not Chroma records. `get(chunk_id)` reads
     window 0 by `parent_id`. `delete_paper` keeps working through the `arxiv_id` filter.
4. **Dense search = best window per chunk.** Query `k * 3` windows, group them by
   `parent_id`, score each chunk by its best window (max similarity) and return the top-`k`
   chunks. If there are fewer than `k` distinct chunks, query again with more windows,
   up to 2 rounds. `ScoredChunk` gains no new fields.
5. **Reranker.** Set `reranker_max_length` to 512. In `rerank()`, score
   `section + window` for each window of a chunk (budget: 512 minus the query tokens) and
   take the best one. This costs about 3–4× more CPU per query, which is acceptable because
   rerank strategies are not the interactive default. The setting
   `retrieval.rerank_windows: true` makes it switchable, so the latency can be measured.
6. **Guard against regressions.**
   - Unit tests: windows cover the whole chunk, each window ≤ `max_tokens`, overlap
     respected; dense search returns each chunk once, with its best-window score; an index
     built with the old layout is rejected.
   - `scripts/check_embed_fit.py` turns the scratch measurement into a script: share of
     chunks/text that is truncated, for the embedder and the reranker.
   - An integration test (`@pytest.mark.integration`) using the real tokenizer on
     `data/processed`: 0 tokens truncated by the embedder.
7. **Help index** (`app_guide.py`) uses the same embedder. Check its section lengths with the
   same script; use windows there only if sections are actually truncated.

## Evaluation (comparison on the same corpus)

The corpus grew on 2026-12-04 (mlsec.org additions), so the old results are not a valid
"before".

1. Rebuild the current, truncating index on the new corpus and run the retrieval eval on dev
   for `baseline_dense`, `baseline_dense_tuned` and `full_tuned`. This is the **before**.
2. Implement A, run `ingest.py --rebuild`, repeat the same runs. This is the **after**.
3. If dev improves, confirm once on test, as with the earlier confirmations. Don't retune and
   confirm on the same split.
4. The gold set has no questions about the new papers. Note this in the README; adding gold
   questions is a separate step.

## Order of work

1. `windows.py` + tests → 2. Embedder protocol → 3. Index layout + dense search + tests →
4. Reranker windows + setting → 5. `check_embed_fit.py` + integration test →
6. "Before" eval run, rebuild, "after" eval run → 7. README (Limitations, Roadmap, numbers),
`.env.example` unchanged. Every step ends with `uv run pytest` and `uv run ruff check .`.

## Open questions

- Window overlap (64 tokens) and oversampling factor (3) are guesses; tune them on dev only.
- Max over windows favours long chunks slightly (more chances to match). If the eval shows
  this, compare against mean-of-top-2.
