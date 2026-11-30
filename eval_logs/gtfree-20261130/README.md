# Per-query logs — GT-free evaluation (2026-11-30)

This directory contains one gzipped JSONL record per query for every run reported
in the revision: six CodeSearchNet languages, AdvTest, and CoSQA, each under the
deployed routing configuration and under an always-cloud reference configuration.

The records are sufficient to recompute every headline metric in the paper
(MRR@10, Success@1/@10, cloud invocation rate, and cost) without access to the
models or the corpus.

## Provenance

| item | value |
|---|---|
| repository state | tag `gtfree-eval-20261130`, which contains this directory |
| retriever | fine-tuned UniXcoder, one checkpoint per language |
| edge model | `qwen2.5-coder:7b` served locally |
| cloud model | `qwen3-coder-flash` (DashScope, OpenAI-compatible API) |
| shortlist width | K = 10, shared by the edge and cloud stages |
| deployed routing | `--top-k 10 --edge-score-mode --edge-stay-margin 1 --edge-stay-require-agree --retriever-margin-stay 0.11` |
| always-cloud | `--top-k 10 --edge-score-mode --force-cloud --skip-ollama` |
| cost unit | CNY (the provider bills in CNY) |

`manifest.json` lists, for every file, the dataset, language, mode, query count,
recomputed MRR and Success@1, cloud call count and rate, cost, and the exact
command-line flags of that run.

## Record schema

`final_rank` is a 0-based position in the *final* ranking produced by the
pipeline, i.e. after the edge rerank and, when the router escalates, after the
cloud pick. `-1` means the ground truth was not in the top-10 shortlist and the
pipeline could not return it; such queries contribute a reciprocal rank of 0.

| field | meaning |
|---|---|
| `query_idx` | 0-based index of the query within the test split, in file order |
| `final_rank` | 0-based rank of the ground truth in the final ranking; `-1` = outside the shortlist |
| `edge_hit` | ground truth present in the bi-encoder top-10 shortlist |
| `bi_score_margin` | top-1 minus top-2 bi-encoder cosine score |
| `retriever_confident` | margin at or above the short-circuit threshold (0.11) |
| `edge_confident` | edge reranker returned a decisive pick (score gap >= 1 and agreement with the top-1) |
| `bi_encoder_ms` | bi-encoder retrieval latency |
| `ollama_ms` | edge SLM rerank latency, 0 when the query short-circuited at retrieval |
| `cloud_ms` | cloud call latency, 0 when no call was made |
| `e2e_ms` | end-to-end latency for the query |
| `edge_rank` | rank the edge reranker assigned to the ground truth, `-1` if absent |
| `ollama_rank`, `cloud_rank` | same, for the edge and cloud picks |
| `ollama_pick_idx`, `cloud_pick_idx` | shortlist index chosen by each stage |
| `cloud_fallback_reason` | routing outcome, e.g. `retriever_confident_stay`, `edge_confident_stay_local`, `cloud_success_after_fallback` |
| `ollama_ok`, `cloud_parsed` | whether the stage returned a parseable structured decision |

## Reproducing the reported numbers

```python
import gzip, json

recs = [json.loads(l) for l in gzip.open("csn_ruby_deploy.jsonl.gz", "rt")]
n = len(recs)

mrr = sum(0.0 if r["final_rank"] < 0 else 1.0 / (r["final_rank"] + 1) for r in recs) / n
top1 = sum(r["final_rank"] == 0 for r in recs) / n
cloud_rate = sum(r["cloud_ms"] > 0 for r in recs) / n
s10 = sum(r["final_rank"] >= 0 for r in recs) / n
```

For CodeSearchNet, the paper reports a macro-average: compute MRR per language
from the six `csn_<language>_*.jsonl.gz` files and average the six values with
equal weight. AdvTest and CoSQA are single-dataset and reported directly.

Cost per run is the sum of the per-call estimates recorded during the run and is
reproduced in `manifest.json`; per-query cost is that total divided by `n`.

## Scope

The always-cloud files are a reference configuration, not the deployed system:
they route every query to the cloud so that the cost-accuracy trade-off of the
deployed router can be read off directly. Ground-truth labels are used only to
*score* the final ranking, never to decide routing.
