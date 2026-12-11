# Retrieval tuning tuning-20261204-160800

- Split: **dev**, 18 in-scope questions with gold papers (out-of-scope questions are skipped)
- Strategies: baseline_dense, baseline_dense_tuned, full_tuned; grid: none
- Configurations: 3; reference: `baseline_dense`
- Rewriter model (query translation, self-query): `anthropic/claude-haiku-4.5`. Production uses `models.judge`; strategies with query translation or filters may behave somewhat differently there.
- Commit `b15222ea2a` (dirty tree), gold sha256 `d411e0ecc0ed`, bootstrap 10000 resamples, seed 0
- Rewriter calls this session: 0 new, 36 from cache; 0 input / 0 output tokens

> Dev questions only, and few of them: paired bootstrap CIs are wide, so only large differences are detectable, and a CI that includes 0 means *no detectable difference*. Picking the best of many grid variants on the same questions overfits to them; confirm the chosen configuration once on the test split with eval/run_eval.py.

## Metrics

Paper level: a chunk counts as a hit if it comes from one of the question's gold papers.

- **Gold papers found**: share of the question's gold papers among the selected chunks (matters for comparison questions with several gold papers). Primary sort key.
- **Recall (any)**: 1 if any gold paper is among the selected chunks.
- **Recall@3**: same, within the top 3 chunks.
- **MRR**: 1 / rank of the first gold chunk (0 if none).
- **Context tokens**: tokens of the selected chunk texts, i.e. what one search adds to the answer model's prompt (the cost side of top_k).
- Latency is not compared: rewrites and reranker scores are cached across grid variants, so only the first variant of a strategy pays for them.
- **Pareto**: no other configuration finds at least as many gold papers with fewer context tokens.

## Ranking

| # | Configuration | Pareto | Gold found | Recall (any) | Recall@3 | MRR | Context tok |
|---|---|---|---|---|---|---|---|
| 1 | `full_tuned` | ✓ | 0.63 | 0.94 | 0.89 | 0.83 | 6,082 |
| 2 | `baseline_dense_tuned` |  | 0.60 | 1.00 | 0.78 | 0.64 | 6,500 |
| 3 | `baseline_dense` | ✓ | 0.46 | 0.94 | 0.78 | 0.64 | 4,356 |

## Difference to `baseline_dense` (paired bootstrap, 95% CI)

| Configuration | n | Δ Gold found | Δ MRR | Δ Context tok |
|---|---|---|---|---|
| `full_tuned` | 18 | +0.17 [0.01, 0.32] | +0.19 [-0.03, 0.40] | +1,725 [1,030, 2,290] |
| `baseline_dense_tuned` | 18 | +0.14 [0.09, 0.20] | +0.01 [0.00, 0.02] | +2,144 [1,910, 2,346] |
