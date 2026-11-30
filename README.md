# code-ana1 — UON-Code: two-gate edge–cloud routing for semantic code search

Reference implementation, evaluation harness and per-query logs for the paper
*Adaptive Edge–Cloud Orchestration for Cost-Effective Semantic Code Search*
(Hou and Kasmiran, submitted to the Journal of Systems Architecture).

The system answers one question per query: **how far should this query travel
through the cascade?** A cheap dual-encoder always runs locally; an expensive
cloud reranker runs only when two observable gates say the local result is not
good enough to keep.

## Pipeline

```
query ─▶ UniXcoder bi-encoder (≈125M, on-premise index) ─▶ Top-10 shortlist
                                                             │
                                    Gate 1: top1−top2 cosine margin ≥ τ = 0.11 ?
                                        ├── yes ─▶ return retrieval order      (~51.9%)
                                        └── no  ─▶ edge SLM listwise rerank
                                                   qwen2.5-coder:7b (Ollama)
                                                   integer score 1–10 per candidate
                                                        │
                                    Gate 2: score gap ≥ 1  AND  top pick = retriever top-1 ?
                                        ├── yes ─▶ return edge order            (~16.1%)
                                        └── no  ─▶ cloud rerank of the SAME Top-10
                                                   qwen3-coder-flash (DashScope)  (~32.0%)
                                                        │
                                              reply parses? ── no ─▶ fail closed:
                                                        │             return edge order (2.3%)
                                                        └── yes ─▶ return cloud order
```

Both gates consume only signals that exist at inference time: the retriever's
score margin and the edge model's own scores. **No label takes part in any
routing decision.** Ground truth is used only to score the final ranking.

### What the router does *not* do

* No query rewriting, no second retrieval, no widened candidate pool. Every
  stage permutes the same Top-10, which is why Success@10 equals the shortlist
  hit rate (macro-averaged 0.8936 on the six-language CSN test split).
* No transfer of edge scores to the cloud. The cloud sees the query and the
  ten candidates only.
* No silent degradation. If the cloud reply cannot be parsed, the query falls
  back to the edge ranking and is counted as a cloud failure.

A ground-truth-seeded "oracle rescue" path survives in
`scripts/evaluate_code_search.py` behind an explicit non-deployable flag. It is
excluded from every number reported here, and
`scripts/csn_eval_integrity.py` fails the run if labels reach a deployable code
path.

## Results (label-free evaluation)

Filtered CodeSearchNet, six languages, 52,561 queries. MRR is macro-averaged
over languages (equal weight); the query-weighted value is 0.8413.

| configuration | MRR | cloud calls | cloud cost (CNY) |
|---|---|---|---|
| bi-encoder only (no rerank) | 0.7665 | 0 % | 0 |
| **UON-Code (deployed router)** | **0.8164** | **32.0 %** | **24.73** |
| always-cloud rerank (reference) | 0.8372 | 100 % | 77.64 |

The router keeps 70.6 % of the accuracy gain that always-cloud reranking
obtains (0.0499 of 0.0707) while paying 31.9 % of its cost. We do **not** claim
accuracy superiority over always-cloud reranking; we claim a better operating
point when cost and code egress are constrained. Per-language figures, the
AdvTest and CoSQA results, cost and latency breakdowns, and the fail-closed
counts are in `eval_logs/gtfree-20261130/manifest.json`.

## Repository layout

```
code-ana1/
├── scripts/     evaluation, training, retrieval, log export, integrity checks
├── core/        orchestration, budget control
├── cloud/       provider clients (OpenAI-compatible)
├── edge/        local inference (Ollama), confidence scoring
├── shared/      dataset paths, language profiles, schemas
├── eval_logs/   per-query logs of every reported run (see its README)
├── examples/    tiny Ruby fixture for smoke tests
├── figures/     pipeline diagram (Mermaid)
└── config/      reference thresholds (settings.yaml is local, never committed)
```

## Install

```bash
git clone https://github.com/Ltangwang/code-ana1.git
cd code-ana1
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.9+. A CUDA GPU is recommended for the bi-encoder; the edge SLM runs
under [Ollama](https://ollama.com/) (`ollama pull qwen2.5-coder:7b`).

## Configuration

`config/settings.yaml` is **not** in the repository — create it locally from
your own values. `config/thresholds.yaml` only holds optional reference
numbers.

```yaml
ollama:
  base_url: http://localhost:11434
  model_name: qwen2.5-coder:7b
cloud:
  dashscope:
    api_key: ${DASHSCOPE_API_KEY}     # substituted from the environment
    model: qwen3-coder-flash
```

Put keys in a local `.env` (already gitignored). `.env`, `*.pem`, `*.key` and
machine-specific `settings.yaml` are excluded by `.gitignore`; keep it that way
before pushing anything.

## Reproducing the reported runs

Deployed router, one language (Java runs the evaluator directly, the other five
have a thin wrapper — see the note below):

```bash
export CSN_LANG_DIR=/path/to/CodeSearchNet_clean_Dataset/ruby
python scripts/evaluate_code_search_ruby.py \
  --top-k 10 --llm-pool-k 10 \
  --edge-score-mode --edge-stay-margin 1 --edge-stay-require-agree \
  --retriever-margin-stay 0.11
```

Always-cloud reference on the same shortlist, same contract:

```bash
python scripts/evaluate_code_search_ruby.py \
  --top-k 10 --edge-score-mode --force-cloud --skip-ollama
```

The same flags reach `scripts/evaluate_code_search_non_java.py`, which takes
`--language`; for Java call it directly, since
`scripts/evaluate_code_search.py` is the older Java-only entry point and does
not carry the routing flags:

```bash
CSN_LANG_DIR=/path/to/CodeSearchNet_clean_Dataset/java \
python scripts/evaluate_code_search_non_java.py --language java \
  --top-k 10 --llm-pool-k 10 \
  --edge-score-mode --edge-stay-margin 1 --edge-stay-require-agree \
  --retriever-margin-stay 0.11
```

Logs from both runs are what `eval_logs/gtfree-20261130/*.jsonl.gz` contains;
`scripts/export_per_query_logs.py` produced them from the raw run output.

Smoke test without cloud or GPU:

```bash
export CSN_LANG_DIR=$(pwd)/examples/code_search_smoke/ruby
python scripts/evaluate_code_search_ruby.py --sample 3 --skip-cloud \
  --top-k 10 --llm-pool-k 10 --index-size 20 --pretrained-base-only
```

## Per-query logs

`eval_logs/gtfree-20261130/` holds one gzipped JSONL record per query for all
six languages, AdvTest and CoSQA, under both configurations, plus
`manifest.json` (dataset, mode, query count, recomputed metrics, flags) and a
schema README. Every headline metric in the paper can be recomputed from these
files without the models or the corpus.

## Tests

```bash
pytest
```

`tests/test_csn_eval_integrity.py` asserts that ground truth never reaches a
deployable path, and `scripts/check_gt_leak.py` audits a run directory.

## License

MIT — see `LICENSE`.

## Scope

Research and experimentation code. The cost figures are estimates computed from
provider list prices at run time, not invoices.
