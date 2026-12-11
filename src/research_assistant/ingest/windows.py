"""Split a text into overlapping windows that fit a model's input length.

Chunks are sized in tiktoken tokens for the answer model, but the embedding model and the
cross-encoder count their own (WordPiece/SentencePiece) tokens and silently truncate
everything past their limit. Windows are cut with the model's own tokenizer, so every
token of a chunk is seen by some window.

The splitting works on token character offsets (``offset_mapping`` of a Hugging Face fast
tokenizer), so it is independent of any particular model and testable with a fake
tokenizer.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

from pydantic import BaseModel

# (start, end) character offsets of each token of a text, without special tokens.
OffsetFn = Callable[[str], Sequence[tuple[int, int]]]


def window_spans(
    text: str, offsets: OffsetFn, max_tokens: int, overlap: int
) -> list[tuple[int, int]]:
    """Character spans of windows of at most ``max_tokens`` tokens of ``text``.

    Consecutive windows share about ``overlap`` tokens. A text that fits is one window
    covering the whole text. Window boundaries snap back to the start of a word, at most
    ``max_tokens // 8`` tokens, so windows rarely start or end inside a word. A token starts
    a word if it is not glued to the previous token, or if whitespace is at or right before
    its start (SentencePiece offsets include the leading space). Each window is re-tokenized
    on its own and shrunk until it fits, since a cut inside a word can tokenize differently.
    Returns ``[]`` for a text without tokens.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if not 0 <= overlap < max_tokens:
        raise ValueError("overlap must be >= 0 and smaller than max_tokens")

    def count(s: int, e: int) -> int:
        return sum(1 for a, b in offsets(text[s:e]) if b > a)

    toks = [(s, e) for s, e in offsets(text) if e > s]
    n = len(toks)
    if n == 0:
        return []
    if n <= max_tokens and count(0, len(text)) <= max_tokens:
        return [(0, len(text))]
    snap = max(1, max_tokens // 8)

    def starts_word(j: int) -> bool:
        if j == 0:
            return True
        a = toks[j][0]
        return a != toks[j - 1][1] or text[a].isspace() or (a > 0 and text[a - 1].isspace())

    def snap_back(i: int, lo: int) -> int:
        """Nearest word start in [max(lo, i - snap), i], else ``i`` (cut inside the word)."""
        for j in range(i, max(lo, i - snap) - 1, -1):
            if starts_word(j):
                return j
        return i

    spans: list[tuple[int, int]] = []
    start = 0
    while True:
        end = min(start + max_tokens, n)  # token index, exclusive
        if end < n:
            end = snap_back(end, start + 1)
        s = toks[start][0] if spans else 0
        e = toks[end - 1][1] if end < n else len(text)
        while end > start + 1 and count(s, e) > max_tokens:  # re-tokenized it is longer
            end -= 1
            e = toks[end - 1][1]
        spans.append((s, e))
        if end == n:
            return spans
        start = max(snap_back(max(end - overlap, start + 1), start + 1), start + 1)


class FitReport(BaseModel):
    """How texts fit a model input of ``max_tokens`` tokens, without and with windows."""

    max_tokens: int
    texts: int = 0
    tokens: int = 0
    truncated_texts: int = 0  # texts longer than max_tokens (cut without windows)
    truncated_tokens: int = 0  # tokens a truncating model never sees
    windows: int = 0
    max_window_tokens: int = 0  # must be <= max_tokens
    uncovered_tokens: int = 0  # tokens in no window; must be 0

    @property
    def fits(self) -> bool:
        return self.max_window_tokens <= self.max_tokens and self.uncovered_tokens == 0


def measure_fit(
    texts: Iterable[str], offsets: OffsetFn, max_tokens: int, overlap: int
) -> FitReport:
    """Count truncation without windows, and check that the windows of every text fit
    ``max_tokens`` (re-tokenized on their own) and together cover all of its tokens."""
    r = FitReport(max_tokens=max_tokens)
    for text in texts:
        toks = [(s, e) for s, e in offsets(text) if e > s]
        spans = window_spans(text, offsets, max_tokens, overlap)
        r.texts += 1
        r.tokens += len(toks)
        if len(toks) > max_tokens:
            r.truncated_texts += 1
            r.truncated_tokens += len(toks) - max_tokens
        r.windows += len(spans)
        for s, e in spans:
            n = sum(1 for a, b in offsets(text[s:e]) if b > a)
            r.max_window_tokens = max(r.max_window_tokens, n)
        r.uncovered_tokens += sum(
            1 for a, b in toks if not any(s <= a and b <= e for s, e in spans)
        )
    return r


__all__ = ["FitReport", "OffsetFn", "measure_fit", "window_spans"]
