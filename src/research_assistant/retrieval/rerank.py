"""Cross-encoder reranking (default model: BAAI/bge-reranker-base, from settings)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, Protocol

from research_assistant.config import RetrievalConfig
from research_assistant.ingest.windows import window_spans
from research_assistant.models import ScoredChunk

logger = logging.getLogger(__name__)

# Below this many tokens per window (query too long), texts are truncated, not windowed.
MIN_WINDOW_TOKENS = 64


class RerankError(RuntimeError):
    """The reranker model could not be loaded or failed to score."""


class Reranker(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """Relevance score per text (higher = more relevant). Raise RerankError on failure."""
        ...


class CrossEncoderReranker:
    """sentence-transformers CrossEncoder, loaded on first use.

    With ``windows`` a text longer than the model input (``max_length`` minus the query and
    special tokens) is split into overlapping windows of the model's own tokens; the text
    scores as its best window. Without, the model truncates the text (only its start counts).
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        max_length: int = 512,
        batch_size: int = 16,
        device: str | None = None,
        windows: bool = True,
        window_overlap: int = 64,
    ) -> None:
        self.model_name = model_name
        self._max_length = max_length
        self._batch_size = batch_size
        self._device = device
        self._windows = windows
        self._window_overlap = window_overlap
        self._model: Any = None

    @classmethod
    def from_config(cls, cfg: RetrievalConfig) -> CrossEncoderReranker:
        return cls(
            cfg.reranker_model,
            cfg.reranker_max_length,
            cfg.reranker_batch_size,
            windows=cfg.rerank_windows,
            window_overlap=cfg.embedding_window_overlap,
        )

    def _load(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder  # heavy import: torch

                logger.info("Loading reranker model %s", self.model_name)
                self._model = CrossEncoder(
                    self.model_name, max_length=self._max_length, device=self._device
                )
            except Exception as exc:  # download / load failures
                raise RerankError(f"Cannot load reranker {self.model_name}") from exc
        return self._model

    def warm_up(self) -> None:
        self._load()

    def token_offsets(self, text: str) -> list[tuple[int, int]]:
        """Character offsets of the model's tokens of ``text`` (no special tokens)."""
        enc = self._load().tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
        )
        return [(int(s), int(e)) for s, e in enc["offset_mapping"]]

    def window_budget(self, query: str) -> int:
        """Text tokens that fit next to ``query`` in one model input."""
        tok = self._load().tokenizer
        query_tokens = len(tok(query, add_special_tokens=False, verbose=False)["input_ids"])
        return self._max_length - query_tokens - tok.num_special_tokens_to_add(pair=True)

    def window_overlap(self, budget: int) -> int:
        return min(self._window_overlap, budget // 2)

    def _text_windows(self, query: str, texts: Sequence[str]) -> list[list[str]]:
        """Per text, the windows to score (one window = the text itself if it fits)."""
        if not self._windows:
            return [[t] for t in texts]
        budget = self.window_budget(query)
        if budget < MIN_WINDOW_TOKENS:  # very long query: fall back to truncation
            return [[t] for t in texts]
        overlap = self.window_overlap(budget)
        return [
            [t[s:e] for s, e in window_spans(t, self.token_offsets, budget, overlap)] or [t]
            for t in texts
        ]

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        model = self._load()
        try:
            windows = self._text_windows(query, texts)
            flat = model.predict(
                [(query, w) for ws in windows for w in ws],
                batch_size=self._batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except Exception as exc:
            raise RerankError("Reranker failed to score candidates") from exc
        scores: list[float] = []
        pos = 0
        for ws in windows:
            scores.append(max(float(x) for x in flat[pos : pos + len(ws)]))
            pos += len(ws)
        return scores


def _rerank_text(hit: ScoredChunk) -> str:
    c = hit.chunk
    return f"{c.section}\n{c.text}" if c.section else c.text


def rerank(query: str, hits: Sequence[ScoredChunk], reranker: Reranker) -> list[ScoredChunk]:
    """Reorder ``hits`` by cross-encoder score; the score is added as ``stage_scores['rerank']``.

    With a windowing reranker the section heading is part of the first window only.
    """
    scores = reranker.score(query, [_rerank_text(h) for h in hits])
    if len(scores) != len(hits):
        raise RerankError("Reranker returned the wrong number of scores")
    order = sorted(range(len(hits)), key=lambda i: (-scores[i], i))
    return [
        hits[i].model_copy(
            update={
                "score": scores[i],
                "rank": rank,
                "source": "rerank",
                "stage_scores": {**hits[i].stage_scores, "rerank": scores[i]},
            }
        )
        for rank, i in enumerate(order, start=1)
    ]


__all__ = ["MIN_WINDOW_TOKENS", "CrossEncoderReranker", "RerankError", "Reranker", "rerank"]
