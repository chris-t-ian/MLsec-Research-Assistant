"""Windows that fit a model's input length (ingest/windows.py), the windowed Chroma layout
(ingest/index.py) and windowed cross-encoder scoring (retrieval/rerank.py)."""

from __future__ import annotations

import hashlib
import itertools
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
import pytest
from chromadb.config import Settings as ChromaSettings
from hypothesis import given, settings
from hypothesis import strategies as st

from research_assistant.ingest.index import (
    CHROMA_DIR,
    ChunkIndex,
    ChunkIndexError,
    WindowingEmbedder,
    document_windows,
    tokenize,
)
from research_assistant.ingest.windows import measure_fit, window_spans
from research_assistant.models import Chunk, ScoredChunk
from research_assistant.retrieval.rerank import CrossEncoderReranker, rerank

# Fake subword tokenizer: words of up to 4 characters, longer words are cut into 4-char
# pieces glued together (like WordPiece "##" continuations), punctuation is its own token.
_PIECE_RE = re.compile(r"\w{1,4}|[^\w\s]")


def offsets(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _PIECE_RE.finditer(text)]


def n_tokens(text: str) -> int:
    return len(offsets(text))


# --------------------------------------------------------------------------- window_spans


def test_text_that_fits_is_one_window() -> None:
    text = "  short text, fits.  "
    assert window_spans(text, offsets, 10, 2) == [(0, len(text))]
    assert window_spans("", offsets, 10, 2) == []
    assert window_spans("   \n ", offsets, 10, 2) == []


def test_invalid_parameters_are_rejected() -> None:
    with pytest.raises(ValueError):
        window_spans("a b", offsets, 0, 0)
    with pytest.raises(ValueError):
        window_spans("a b", offsets, 4, 4)
    with pytest.raises(ValueError):
        window_spans("a b", offsets, 4, -1)


def test_windows_overlap_and_end_at_word_boundaries() -> None:
    text = " ".join(f"w{i}" for i in range(20))  # 20 one-token words
    spans = window_spans(text, offsets, 8, 3)
    windows = [text[s:e] for s, e in spans]
    assert windows[0].startswith("w0 ") and windows[-1].endswith("w19")
    assert all(n_tokens(w) <= 8 for w in windows)
    for a, b in itertools.pairwise(windows):
        assert a.split()[-3:] == b.split()[:3]  # 3 tokens of overlap


def test_long_word_is_not_split_unless_it_must_be() -> None:
    text = "aa bb cc ddddddddeeee ff gg"  # "ddddddddeeee" = 3 glued tokens
    for s, e in window_spans(text, offsets, 4, 1):
        window = text[s:e]
        assert n_tokens(window) <= 4
        assert "ddddddddeeee" in window or "dddd" not in window  # never a piece of it
    huge = "x" * 40  # one word of 10 tokens > max_tokens: cut inside
    spans = window_spans(huge, offsets, 4, 1)
    assert all(n_tokens(huge[s:e]) <= 4 for s, e in spans)
    assert spans[0][0] == 0 and spans[-1][1] == len(huge)


# SentencePiece-like: a token's offsets include the space before it, so tokens are glued.
_SP_RE = re.compile(r"\s?(?:\w{1,4}|[^\w\s])")


def sp_offsets(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _SP_RE.finditer(text)]


def test_sentencepiece_offsets_give_few_full_windows() -> None:
    # Regression: glued offsets made windows snap far back and advance one token at a time.
    # Mostly glued tokens with a rare real boundary (double space), as in LaTeX residue.
    words = [f"word{i % 7}x" + ("  " if i % 45 == 44 else " ") for i in range(400)]
    text = "Section title\n" + "".join(words)
    n = len(sp_offsets(text))
    spans = window_spans(text, sp_offsets, 64, 8)
    assert len(spans) <= math.ceil(n / (64 - 8 - 2 * 8)) + 1
    for s, e in spans:
        assert len(sp_offsets(text[s:e])) <= 64
        assert e - s > 0
    assert spans[0][0] == 0 and spans[-1][1] == len(text)


@settings(max_examples=100, deadline=None)
@given(
    words=st.lists(
        st.tuples(
            st.text(alphabet="abcdefghij", min_size=1, max_size=11),
            st.sampled_from([" ", " ", " ", "  ", "\n", ", ", "-"]),
        ),
        min_size=1,
        max_size=120,
    ),
    max_tokens=st.integers(min_value=16, max_value=40),
)
def test_window_count_is_bounded(words: list[tuple[str, str]], max_tokens: int) -> None:
    text = "".join(w + s for w, s in words)
    overlap = max_tokens // 4
    for off in (offsets, sp_offsets):
        n = len(off(text))
        spans = window_spans(text, off, max_tokens, overlap)
        step = max_tokens - overlap - 2 * (max_tokens // 8) - 1  # worst case per window
        assert len(spans) <= n // step + 2
        assert all(len(off(text[s:e])) <= max_tokens for s, e in spans)


_WORDS = st.text(alphabet="abcdefghij", min_size=1, max_size=11)
_SEPS = st.sampled_from([" ", "  ", "\n", ", ", ". ", "-", "("])


@settings(max_examples=200, deadline=None)
@given(
    words=st.lists(st.tuples(_WORDS, _SEPS), min_size=1, max_size=80),
    max_tokens=st.integers(min_value=3, max_value=30),
    overlap_frac=st.floats(min_value=0.0, max_value=0.5),
)
def test_windows_cover_every_token_and_fit(
    words: list[tuple[str, str]], max_tokens: int, overlap_frac: float
) -> None:
    text = "".join(w + s for w, s in words)
    overlap = int(max_tokens * overlap_frac)
    spans = window_spans(text, offsets, max_tokens, overlap)
    toks = offsets(text)
    assert spans[0][0] == 0 and spans[-1][1] == len(text)
    for s, e in spans:
        assert n_tokens(text[s:e]) <= max_tokens
    starts = [s for s, _ in spans]
    assert starts == sorted(set(starts))  # always moves forward
    for ts, te in toks:  # every token lies inside some window
        assert any(s <= ts and te <= e for s, e in spans)


# --------------------------------------------------------------------------- index


class TruncatingEmbedder:
    """Hashed bag of words that, like a real model, only sees its first ``limit`` tokens."""

    def __init__(self, limit: int = 12, name: str = "test/trunc-bow", windows: bool = True):
        self.limit = limit
        self._name = name
        self._windows = windows
        self.documents: list[str] = []

    @property
    def model_name(self) -> str:
        return self._name

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * 256
        cut = offsets(text)[: self.limit]
        seen = text[: cut[-1][1]] if cut else ""
        for tok in tokenize(seen):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 256] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.documents.extend(texts)
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    def window_spans(self, text: str) -> list[tuple[int, int]]:
        if not self._windows:
            return [(0, len(text))]
        return window_spans(text, offsets, self.limit, 3)


FILLER = " ".join(f"filler{i}" for i in range(30))


def _chunk(cid: str, text: str) -> Chunk:
    arxiv_id = cid.split(":")[0]
    return Chunk(
        id=cid,
        arxiv_id=arxiv_id,
        title=f"Paper {arxiv_id}",
        authors=["A. Author"],
        year=2022,
        section="Method",
        text=text,
        char_start=0,
        char_end=len(text),
    )


LONG = _chunk("1111.11111:0:0", f"{FILLER} the shadow models decide membership")
OTHER = _chunk("2222.22222:0:0", "gradient clipping bounds the sensitivity of DP-SGD")


def test_fakes_follow_the_protocols() -> None:
    assert isinstance(TruncatingEmbedder(), WindowingEmbedder)
    assert document_windows(TruncatingEmbedder(), "a b c") == [(0, 5)]


def test_long_chunk_is_found_by_its_tail(tmp_path: Path) -> None:
    emb = TruncatingEmbedder()
    idx = ChunkIndex(tmp_path, emb)
    idx.upsert([LONG, OTHER])
    assert idx.count() == 2 and idx.window_count() > 2
    assert all(n_tokens(d) <= emb.limit for d in emb.documents)  # nothing truncated
    hits = idx.dense_search("shadow models decide membership", k=2)
    assert [h.chunk.id for h in hits] == [LONG.id, OTHER.id]  # each chunk once
    assert hits[0].chunk == LONG and hits[0].rank == 1 and hits[1].rank == 2
    assert hits[0].score > hits[1].score


def test_without_windows_the_tail_is_invisible(tmp_path: Path) -> None:
    idx = ChunkIndex(tmp_path, TruncatingEmbedder(windows=False))
    idx.upsert([LONG, OTHER])
    hits = idx.dense_search("shadow models decide membership", k=2)
    assert hits[0].score < 0.2  # the documented failure the windows fix


def test_dense_search_fetches_more_windows_until_k_chunks(tmp_path: Path) -> None:
    # Many windows of one chunk match best; still k distinct chunks come back.
    long = _chunk("1111.11111:0:0", " ".join(["membership attack"] * 60))
    others = [_chunk(f"{i}{i}{i}{i}.00000:0:0", f"unrelated text number {i}") for i in range(2, 6)]
    idx = ChunkIndex(tmp_path, TruncatingEmbedder())
    idx.upsert([long, *others])
    assert idx.window_count() > 3 * 3
    hits = idx.dense_search("membership attack", k=3)
    assert len(hits) == 3 and len({h.chunk.id for h in hits}) == 3
    assert hits[0].chunk.id == long.id


def test_reupsert_drops_windows_of_the_old_version(tmp_path: Path) -> None:
    idx = ChunkIndex(tmp_path, TruncatingEmbedder())
    idx.upsert([LONG])
    before = idx.window_count()
    short = _chunk(LONG.id, "now a short chunk")
    idx.upsert([short])
    assert before > 1 and idx.window_count() == 1 and idx.count() == 1
    got = idx.get(LONG.id)
    assert got is not None and got[0] == short and got[1]["parent_id"] == LONG.id
    idx.delete_paper(LONG.arxiv_id)
    assert idx.window_count() == 0 and idx.get(LONG.id) is None


def test_index_with_old_layout_must_be_rebuilt(tmp_path: Path) -> None:
    client = chromadb.PersistentClient(
        path=str(tmp_path / CHROMA_DIR), settings=ChromaSettings(anonymized_telemetry=False)
    )
    client.get_or_create_collection(
        name="chunks", embedding_function=None, metadata={"embedding_model": "test/trunc-bow"}
    )
    del client
    with pytest.raises(ChunkIndexError, match=r"layout.*rebuild"):
        ChunkIndex(tmp_path, TruncatingEmbedder())


# --------------------------------------------------------------------------- reranker


class FakeTokenizer:
    def __call__(self, text: str, **kwargs: Any) -> dict[str, list[Any]]:
        offs = offsets(text)
        return {"input_ids": list(range(len(offs))), "offset_mapping": offs}

    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        return 3 if pair else 2


class FakeCrossEncoder:
    """Scores a pair by whether the window contains 'needle'; records every window."""

    def __init__(self) -> None:
        self.tokenizer = FakeTokenizer()
        self.windows: list[str] = []

    def predict(self, pairs: list[tuple[str, str]], **kwargs: Any) -> np.ndarray:
        self.windows.extend(w for _, w in pairs)
        return np.array([float("needle" in w) - n_tokens(w) / 1000 for _, w in pairs])


def _reranker(windows: bool, max_length: int = 80) -> tuple[CrossEncoderReranker, FakeCrossEncoder]:
    rr = CrossEncoderReranker("fake", max_length=max_length, windows=windows, window_overlap=2)
    model = FakeCrossEncoder()
    rr._model = model
    return rr, model


TAIL = " ".join(f"w{i}" for i in range(200)) + " needle"


def test_reranker_scores_best_window() -> None:
    rr, model = _reranker(windows=True)
    scores = rr.score("query", [TAIL, "short needle", "short"])
    budget = 80 - 1 - 3  # max_length - query tokens - pair specials
    assert all(n_tokens(w) <= budget for w in model.windows)
    assert scores[0] > 0.9 and scores[1] > 0.9 and scores[2] < 0
    assert len(model.windows) > 3  # the long text was split


def test_reranker_without_windows_sees_whole_text_once() -> None:
    rr, model = _reranker(windows=False)
    rr.score("query", [TAIL, "short"])
    assert model.windows == [TAIL, "short"]


def test_reranker_long_query_falls_back_to_truncation() -> None:
    rr, model = _reranker(windows=True)
    rr.score(" ".join(["q"] * 30), [TAIL])  # 80 - 30 - 3 < MIN_WINDOW_TOKENS
    assert model.windows == [TAIL]


def test_rerank_orders_by_best_window() -> None:
    rr, _ = _reranker(windows=True)
    hits = [
        ScoredChunk(chunk=_chunk("1111.11111:0:0", "short"), score=1.0, rank=1, source="dense"),
        ScoredChunk(chunk=_chunk("2222.22222:0:0", TAIL), score=0.5, rank=2, source="dense"),
    ]
    out = rerank("query", hits, rr)
    assert [h.chunk.id for h in out] == ["2222.22222:0:0", "1111.11111:0:0"]


# --------------------------------------------------------------------------- measure_fit


def test_measure_fit_counts_truncation_and_checks_windows() -> None:
    texts = ["a b c", " ".join(f"w{i}" for i in range(25)), "xxxxxxxxxxxxxxxxxxxx"]
    r = measure_fit(texts, offsets, 10, 2)
    assert r.texts == 3 and r.tokens == 3 + 25 + 5
    assert r.truncated_texts == 1 and r.truncated_tokens == 15
    assert r.windows >= 5 and r.max_window_tokens <= 10
    assert r.uncovered_tokens == 0 and r.fits


@pytest.mark.integration
def test_real_corpus_fits_embedder_and_reranker() -> None:
    """Every chunk in data/processed is fully covered by windows that fit both models."""
    from research_assistant.config import get_settings
    from research_assistant.ingest.index import SentenceTransformerEmbedder
    from research_assistant.retrieval.rerank import CrossEncoderReranker

    cfg = get_settings()
    paths = sorted(cfg.paths.resolve().processed_dir.glob("*.jsonl"))
    if not paths:
        pytest.skip("no processed chunks")
    texts = [
        Chunk.model_validate_json(line).text
        for p in paths[:20]
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    emb = SentenceTransformerEmbedder.from_config(cfg.retrieval)
    assert measure_fit(texts, emb.token_offsets, emb.max_input_tokens, emb.window_overlap).fits
    rr = CrossEncoderReranker.from_config(cfg.retrieval)
    budget = rr.window_budget("How does DP-SGD bound the contribution of one example?")
    assert measure_fit(texts, rr.token_offsets, budget, rr.window_overlap(budget)).fits
