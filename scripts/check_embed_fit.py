"""Check that chunks fit the embedding model and the reranker (no truncation).

Usage:
    uv run python scripts/check_embed_fit.py                 # all chunks in data/processed
    uv run python scripts/check_embed_fit.py --limit 500     # first 500 chunks
    uv run python scripts/check_embed_fit.py --no-reranker   # embedder only (faster)

Counts each chunk in the models' own tokens. "Without windows" is what a truncating model
would see; "with windows" checks that the windows ingest and reranking use fit the model
input and cover every token. Exit code 1 if any window is too long or a token is missing.
Loads the models locally (downloaded on first use); no API calls.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from research_assistant.config import ConfigError, get_settings
from research_assistant.ingest.index import SentenceTransformerEmbedder
from research_assistant.ingest.windows import FitReport, measure_fit
from research_assistant.models import Chunk
from research_assistant.retrieval.rerank import CrossEncoderReranker

# A typical question; the reranker's window budget is what remains next to it.
SAMPLE_QUERY = "How does DP-SGD bound the contribution of a single training example?"


def load_chunks(processed_dir: Path, limit: int | None) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(processed_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                chunks.append(Chunk.model_validate_json(line))
            if limit is not None and len(chunks) >= limit:
                return chunks
    return chunks


def show(name: str, r: FitReport) -> None:
    pct = lambda a, b: f"{100 * a / b:.1f}%" if b else "-"  # noqa: E731
    print(f"\n{name} (input: {r.max_tokens} text tokens)")
    print(f"  chunks:                       {r.texts:,} ({r.tokens:,} tokens)")
    print(
        f"  without windows, truncated:   {r.truncated_texts:,} chunks "
        f"({pct(r.truncated_texts, r.texts)}), {pct(r.truncated_tokens, r.tokens)} of tokens unseen"
    )
    per_chunk = r.windows / max(r.texts, 1)
    print(f"  with windows:                 {r.windows:,} windows ({per_chunk:.2f}/chunk)")
    print(f"  longest window:               {r.max_window_tokens} tokens")
    print(f"  tokens in no window:          {r.uncovered_tokens}")
    print(f"  fits:                         {'yes' if r.fits else 'NO'}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--limit", type=int, help="check only the first N chunks")
    p.add_argument("--no-reranker", action="store_true", help="skip the reranker check")
    p.add_argument("--query", default=SAMPLE_QUERY, help="query that sets the reranker budget")
    args = p.parse_args(argv)
    try:
        settings = get_settings()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    chunks = load_chunks(settings.paths.resolve().processed_dir, args.limit)
    if not chunks:
        print("No chunks in data/processed; run scripts/process_corpus.py first.", file=sys.stderr)
        return 2
    texts = [c.text for c in chunks]

    emb = SentenceTransformerEmbedder.from_config(settings.retrieval)
    reports = [
        (
            f"Embedder {emb.model_name}",
            measure_fit(texts, emb.token_offsets, emb.max_input_tokens, emb.window_overlap),
        )
    ]
    if not args.no_reranker:
        rr = CrossEncoderReranker.from_config(settings.retrieval)
        budget = rr.window_budget(args.query)
        # The reranker scores "section\ntext" (see retrieval.rerank._rerank_text).
        rerank_texts = [f"{c.section}\n{c.text}" if c.section else c.text for c in chunks]
        name = f"Reranker {rr.model_name} (next to a {args.query!r}-sized query)"
        if not settings.retrieval.rerank_windows:
            name += " [rerank_windows is off: truncated in practice]"
        reports.append(
            (name, measure_fit(rerank_texts, rr.token_offsets, budget, rr.window_overlap(budget)))
        )
    for name, r in reports:
        show(name, r)
    return 0 if all(r.fits for _, r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
