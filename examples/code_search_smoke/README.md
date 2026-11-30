# Code search sample fixture (Ruby)

## Where this document and data live

| What | Path (from repository root) |
|------|------------------------------|
| **This file** | `examples/code_search_smoke/README.md` |
| **Ruby JSONL (index)** | `examples/code_search_smoke/ruby/codebase.jsonl` |
| **Ruby JSONL (queries)** | `examples/code_search_smoke/ruby/test.jsonl` |

On **GitHub**, open the **`examples/code_search_smoke`** folder: this **`README.md`** is rendered in the folder view and sits next to **`ruby/`**.

---

**Why Ruby?** In CodeSearchNet (Husain et al., 2019), **Ruby has the smallest documented-function count** among the six languages (Table 1, ~57k vs larger languages). This folder ships **synthetic JSONL** in GraphCodeBERT-clean style (`docstring`, `original_string`, `url`) to exercise parsers and paths **without the full corpus**.

**Not for publishing benchmark scores.** Use official CodeSearchNet / cleaned splits for MRR and Success@K.

---

## Pipeline this sample follows (conceptual order)

End-to-end design is **three layers** on top of the same Top-K pool (here **K = 10**):

| Stage | What runs | Role |
|-------|-----------|------|
| **1. Dual-tower (bi-encoder)** | UniXcoder encodes query + code | Dense retrieval over `codebase.jsonl` → **Top-K** candidates for each query in `test.jsonl`. |
| **2. Ollama (edge)** | Local LLM | Reranks / interprets the **LLM pool** (aligned with Top-K), returns structured JSON (e.g. best index, whether to escalate). |
| **3. Cloud** | Remote LLM APIs | Used only when the two gates do not settle the query locally: the cloud reranks **the same Top-K shortlist** (no query rewriting, no second retrieval). Unparseable replies fall back to the edge ranking. |

**Optional cross-encoder:** Add `--use-ce` on the full pipeline to rerank the bi-encoder Top-K **before** Ollama. The smoke commands below leave CE **off** for simplicity.

---

## How to run the smoke (three CLI modes)

Run from the **repository root**. Set `CSN_LANG_DIR` to **`examples/code_search_smoke/ruby`**.

**K convention:** keep **`--top-k 10 --llm-pool-k 10`** so the edge and cloud stages permute the same Top-10 shortlist (the Ruby wrapper injects these defaults if you omit them). `--cloud-rescue-k` is still accepted for backward compatibility and is unused by the deployed router.

**Flags are mutually exclusive:** do not combine `--skip-cloud` with `--bi-ollama-only`.

### Mode 3 — **Full pipeline: bi-encoder + Ollama + cloud** (recommended)

This is the **intended** system: dual-tower recall → gate 1 (score margin) → Ollama on the shortlist → gate 2 (decisive pick and agreement) → cloud rerank of the same shortlist.

**Prerequisites:** Ollama running + model pulled (`ollama.model_name` in `config/settings.yaml`); cloud keys in `.env` / `settings.yaml`; local `config/settings.yaml`.

**Linux / macOS**

```bash
export CSN_LANG_DIR="$(pwd)/examples/code_search_smoke/ruby"
python scripts/evaluate_code_search_ruby.py \
  --sample 3 \
  --top-k 10 \
  --llm-pool-k 10 \
  --cloud-rescue-k 10 \
  --index-size 20 \
  --pretrained-base-only
```

**Windows (PowerShell)**

```powershell
$env:CSN_LANG_DIR = "$PWD\examples\code_search_smoke\ruby"
python scripts/evaluate_code_search_ruby.py `
  --sample 3 `
  --top-k 10 `
  --llm-pool-k 10 `
  --cloud-rescue-k 10 `
  --index-size 20 `
  --pretrained-base-only
```

First-time `--pretrained-base-only` downloads UniXcoder **base** weights from Hugging Face.

### Mode 2 — **Bi-encoder + Ollama** (no cloud API calls)

Use **`--bi-ollama-only`**: same dual-tower retrieval and Ollama stage as above, but **no cloud** calls at all. Useful when you have Ollama but **no** cloud keys, or you want to isolate edge LLM behavior.

**Prerequisites:** Ollama + `settings.yaml` as for Mode 3; cloud keys **not** required.

**Linux / macOS**

```bash
export CSN_LANG_DIR="$(pwd)/examples/code_search_smoke/ruby"
python scripts/evaluate_code_search_ruby.py \
  --sample 3 \
  --bi-ollama-only \
  --top-k 10 \
  --llm-pool-k 10 \
  --cloud-rescue-k 10 \
  --index-size 20 \
  --pretrained-base-only
```

**Windows (PowerShell)**

```powershell
$env:CSN_LANG_DIR = "$PWD\examples\code_search_smoke\ruby"
python scripts/evaluate_code_search_ruby.py `
  --sample 3 `
  --bi-ollama-only `
  --top-k 10 `
  --llm-pool-k 10 `
  --cloud-rescue-k 10 `
  --index-size 20 `
  --pretrained-base-only
```

### Mode 1 — **Bi-encoder only** (`--skip-cloud`)

**Neither Ollama nor cloud** run. Metrics reflect **retrieval-only** Success@K on the bi-encoder ranked list. Use for **CI**, quick index smoke, or when you have **no** Ollama and **no** cloud.

```bash
export CSN_LANG_DIR="$(pwd)/examples/code_search_smoke/ruby"
python scripts/evaluate_code_search_ruby.py \
  --sample 3 \
  --skip-cloud \
  --top-k 10 \
  --llm-pool-k 10 \
  --cloud-rescue-k 10 \
  --index-size 20 \
  --pretrained-base-only
```

```powershell
$env:CSN_LANG_DIR = "$PWD\examples\code_search_smoke\ruby"
python scripts/evaluate_code_search_ruby.py `
  --sample 3 `
  --skip-cloud `
  --top-k 10 `
  --llm-pool-k 10 `
  --cloud-rescue-k 10 `
  --index-size 20 `
  --pretrained-base-only
```

---

## Layout

```
examples/code_search_smoke/
├── README.md          # this file (shown on GitHub in this folder)
└── ruby/
    ├── codebase.jsonl   # retrieval index (10 synthetic methods)
    └── test.jsonl       # 3 queries (docstring + gold url)
```

## License / provenance

All snippets and docstrings are **synthetic** for this repository and may be redistributed with the project.
