#!/usr/bin/env python3
"""Export slim per-query audit logs from evaluation result files.

Each run directory produced by scripts/evaluate_code_search*.py holds a
results_*.json with a full per-query record for every query. This script keeps
only the fields needed to recompute the reported metrics and to audit the
routing decision, and writes one gzipped JSONL file per run plus a manifest.

Usage:
    python scripts/export_per_query_logs.py --runs-dir /path/to/rerun_root \
        --out-dir eval_logs/gtfree-20261130
"""
import argparse
import gzip
import json
import pathlib

KEEP = [
    "query_idx", "final_rank", "edge_hit",
    "bi_score_margin", "retriever_confident", "edge_confident",
    "bi_encoder_ms", "ollama_ms", "cloud_ms", "e2e_ms",
    "edge_rank", "ollama_rank", "cloud_rank",
    "ollama_pick_idx", "cloud_pick_idx",
    "cloud_fallback_reason", "ollama_ok", "cloud_parsed",
]

PARAMS_DEPLOY = ("--top-k 10 --edge-score-mode --edge-stay-margin 1 "
                 "--edge-stay-require-agree --retriever-margin-stay 0.11")
PARAMS_CLOUD = "--top-k 10 --edge-score-mode --force-cloud --skip-ollama"


def build_specs(languages):
    specs = []
    for lang in languages:
        specs.append(("csn", lang, "deploy", f"csn_{lang}_pick_F11",
                      f"results_code_search_{lang}.json"))
        specs.append(("csn", lang, "always-cloud", f"csn_{lang}_pickF11_forcecloud",
                      f"results_code_search_{lang}.json"))
    specs.append(("advtest", "python", "deploy", "advtest_pick_F11",
                  "results_code_search_advtest.json"))
    specs.append(("advtest", "python", "always-cloud", "advtest_pickF11_forcecloud",
                  "results_code_search_advtest.json"))
    specs.append(("cosqa", "python", "deploy", "cosqa_pick_F11",
                  "results_code_search_cosqa.json"))
    specs.append(("cosqa", "python", "always-cloud", "cosqa_score10_full_forcecloud",
                  "results_code_search_cosqa.json"))
    return specs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", required=True, type=pathlib.Path)
    ap.add_argument("--out-dir", required=True, type=pathlib.Path)
    ap.add_argument("--languages", nargs="+",
                    default=["java", "python", "php", "go", "javascript", "ruby"])
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []

    for dataset, lang, mode, run_dir, fname in build_specs(args.languages):
        src = args.runs_dir / run_dir / fname
        if not src.exists():
            print(f"skip (missing): {src}")
            continue
        with open(src, encoding="utf-8") as f:
            payload = json.load(f)
        details = payload.get("details") or []
        metrics = payload.get("metrics") or {}
        n = len(details)

        def recip(r):
            rank = r.get("final_rank")
            return 0.0 if (rank is None or rank < 0) else 1.0 / (rank + 1)

        mrr = sum(recip(r) for r in details) / n if n else 0.0
        top1 = sum(1 for r in details if r.get("final_rank") == 0) / n if n else 0.0
        in_pool = sum(1 for r in details
                      if isinstance(r.get("final_rank"), int) and r["final_rank"] >= 0)
        cost = metrics.get("cloud_estimated_cost_cny_total")
        if cost is None:
            cost = metrics.get("cloud_estimated_cost_usd_total")
        calls = sum(1 for r in details if (r.get("cloud_ms") or 0) > 0)

        tag = f"{dataset}_{lang}_{mode}"
        out_path = args.out_dir / f"{tag}.jsonl.gz"
        with gzip.open(out_path, "wt", encoding="utf-8", compresslevel=9) as g:
            for r in details:
                slim = {k: r.get(k) for k in KEEP if k in r}
                g.write(json.dumps(slim, separators=(",", ":"), ensure_ascii=False) + "\n")

        manifest.append({
            "file": out_path.name,
            "dataset": dataset,
            "language": lang,
            "mode": mode,
            "n_queries": n,
            "mrr": round(mrr, 4),
            "top1": round(top1, 4),
            "share_at_10": round(in_pool / n, 4) if n else 0.0,
            "cloud_calls": calls,
            "cloud_call_rate": round(calls / n, 4) if n else 0.0,
            "cost_cny": round(cost, 4) if isinstance(cost, (int, float)) else None,
            "params": PARAMS_CLOUD if mode == "always-cloud" else PARAMS_DEPLOY,
            "source_dir": run_dir,
            "raw_bytes": src.stat().st_size,
            "gz_bytes": out_path.stat().st_size,
        })
        print(f"{tag:38s} n={n:6d} mrr={mrr:.4f} calls={calls:6d} "
              f"gz={out_path.stat().st_size / 1048576:.2f}MB")

    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    total = sum(x["gz_bytes"] for x in manifest)
    print(f"\nfiles={len(manifest)} total={total / 1048576:.2f}MB")


if __name__ == "__main__":
    main()
