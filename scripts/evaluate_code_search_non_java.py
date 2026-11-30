"""Non-Java CodeSearchNet eval (same pipeline as evaluate_code_search.py; paths/prompts per language).

Java: evaluate_code_search.py. Writes ``results_code_search_<lang>.json``."""

import argparse
import asyncio
import json
import time
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))

from shared.autodl_env import apply_autodl_data_disk_env

apply_autodl_data_disk_env()

from core.orchestrator import Orchestrator
from shared.code_search_lang_profiles import (
    LANGUAGE_PROFILES,
    NON_JAVA_LANG_IDS,
    CodeSearchLangProfile,
)
from shared.csn_paths import (
    code_search_eval_results_dir,
    default_csn_clean_dataset_root,
    default_eval_models_parent,
    default_unixcoder_csn_go_output_dir,
    default_unixcoder_csn_javascript_output_dir,
    default_unixcoder_csn_php_output_dir,
    default_unixcoder_csn_ruby_output_dir,
)
from scripts.csn_data import load_csn_dataset
from scripts.csn_retriever import CSNRetriever
from scripts.csn_ce_rerank import load_csn_cross_encoder, rerank_candidates
from scripts.csn_eval_integrity import (
    audit_file as _audit_gt_integrity,
    check_pool_k,
    final_rank_for_metrics,
    gt_rank_after_pick,
    gt_rank_under_score_sort,
    override_rank,
    retrieval_only_reason,
)

_CODE_SEARCH_USE_CE = False


def _default_results_dir() -> Path:
    """evaluation_runs/ under cwd."""
    p = Path.cwd() / "evaluation_runs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _next_results_code_search_path(out_dir: Path, lang: str) -> Path:
    """``results_code_search_<lang>.json`` with numeric suffix if needed."""
    prefix = f"results_code_search_{lang}"
    seen: List[int] = []
    for p in out_dir.glob(f"{prefix}*.json"):
        if p.name == f"{prefix}.json":
            seen.append(0)
            continue
        m = re.fullmatch(rf"{re.escape(prefix)}(\d+)\.json", p.name)
        if m:
            seen.append(int(m.group(1)))
    if not seen:
        return out_dir / f"{prefix}.json"
    return out_dir / f"{prefix}{max(seen) + 1}.json"


def _build_rerank_prompt(
    query: str, candidates: List[Dict[str, Any]], code_fence: str
) -> str:
    prompt = f"## User Search Query\n\"{query}\"\n\n## Candidate Code Snippets\n"
    for i, cand in enumerate(candidates):
        code = cand.get("code", "") or ""
        prompt += f"### Candidate {i}\n```{code_fence}\n{code}\n```\n\n"

    prompt += """## Instructions
1. Output a <thinking> block where you briefly analyze how well each candidate matches the query based on method name, parameters, return type, and core logic.
2. Do NOT assume Candidate 0 is correct; the bi-encoder top-1 may be wrong. Compare ALL candidates independently and be willing to select a non-zero index if it better implements the query.
3. Output your final decision as a JSON object matching this schema:
{"best_candidate_index": <int>}
Where <int> is the index (0, 1, 2, ...) of the best matching candidate. If none match well, choose the one that is closest.
"""
    return prompt


def _build_no_edge_refine_prompt(nl_query: str, profile: CodeSearchLangProfile) -> str:
    return (
        profile.refine_query_label
        + f'"{nl_query}"\n\n'
        "## Task\n"
        "Produce a single refined search query string for a second embedding retrieval attempt.\n\n"
        "## Output format\n"
        'A single JSON object only, e.g. {"refined_search_query": "..."}\n'
    )


def _build_ollama_rerank_prompt(
    query: str, candidates: List[Dict[str, Any]], profile: CodeSearchLangProfile
) -> str:
    lines = [
        "## Dataset context",
        profile.ollama_dataset_context,
        "",
        "## Natural language query",
        f'"{query}"',
        "",
        "## Candidates (indices 0..n-1 are fixed; answer must refer to these indices)",
    ]
    for i, cand in enumerate(candidates):
        code = cand.get("code", "") or ""
        lines.append(
            f"### Index {i}\n```{profile.code_fence}\n{code}\n```\n"
        )
    n = len(candidates)
    lines.append(
        "## Instructions\n"
        "1) In a <thinking> block, compare each index: documentation intent vs code behavior, "
        "signature fit, and whether the code plausibly implements the described responsibility.\n"
        "2) Then output a single JSON object only (no extra text after it):\n"
        '{"best_candidate_index": <int>, "needs_escalation": <bool>}\n'
        f"best_candidate_index must be 0..{n-1}. "
        "Do NOT default to index 0; pick the candidate that best implements the query even if it is not first. "
        "Set needs_escalation to true ONLY if you cannot choose any candidate at all; "
        "otherwise choose the best index and set needs_escalation to false."
    )
    return "\n".join(lines)


SCORE_OLLAMA_SYSTEM = """You are an expert Software Engineer scoring code search results.
Given a natural-language query and N candidate code snippets, rate how well EACH candidate implements what the query asks.
Score every candidate on its own merits against the query; do not rank candidates against each other.
The candidates are listed in retrieval order, which is NOT a hint of correctness: the first one is often wrong."""


def _build_ollama_score_prompt(
    query: str, candidates: List[Dict[str, Any]], profile: CodeSearchLangProfile
) -> str:
    """Listwise 1-10 scoring prompt (--edge-score-mode).  Same candidate block as the pick prompt."""
    lines = [
        "## Dataset context",
        profile.ollama_dataset_context,
        "",
        "## Natural language query",
        f'"{query}"',
        "",
        "## Candidates (indices 0..n-1 are fixed; scores must refer to these indices)",
    ]
    for i, cand in enumerate(candidates):
        code = cand.get("code", "") or ""
        lines.append(f"### Index {i}\n```{profile.code_fence}\n{code}\n```\n")
    n = len(candidates)
    lines.append(
        "## Scoring scale (integer 1-10)\n"
        "10 = implements exactly what the query describes (same responsibility, inputs and return)\n"
        " 8 = implements it with minor differences that do not change the behaviour\n"
        " 6 = related to the query, but does not carry out the described responsibility\n"
        " 4 = only the general topic or API area matches\n"
        " 2 = unrelated\n"
        "Use an odd number when a candidate falls between two of these descriptions.\n\n"
        "## Rules\n"
        "- Give the same score to candidates that are equally good; do not break ties artificially.\n"
        "- Do not spread the scores apart just to make them look different. "
        "If you cannot tell two candidates apart, give them the same score.\n"
        "- If no candidate is a good match, give low scores to all of them.\n\n"
        "## How your scores are used\n"
        "- If one candidate scores clearly higher than every other one, it is returned as the answer.\n"
        "- If the top scores are close, the query is sent to a stronger cloud model instead.\n\n"
        "## Output\n"
        "A single JSON object and no other text:\n"
        '{"scores": [<int>, ..., <int>]}\n'
        f"The list must contain exactly {n} integers, in index order (candidate 0 first)."
    )
    return "\n".join(lines)


def _valid_scores(parsed: dict, pool_len: int) -> Optional[List[int]]:
    """pool_len integers in 1..10 from {"scores": [...]}; anything else is None."""
    v = parsed.get("scores")
    if not isinstance(v, list) or len(v) != pool_len:
        return None
    out: List[int] = []
    for x in v:
        if isinstance(x, float) and x.is_integer():
            x = int(x)
        if isinstance(x, bool) or not isinstance(x, int) or not (1 <= x <= 10):
            return None
        out.append(x)
    return out


def _ground_truth_index(candidates: List[Dict[str, Any]], ground_truth_url: str) -> int:
    for i, c in enumerate(candidates):
        if c.get("url") == ground_truth_url:
            return i
    return -1


def _refined_search_query_from_parsed(parsed: dict) -> str:
    for k in ("refined_search_query", "refined_query", "search_query"):
        v = parsed.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def _valid_best_candidate_index(parsed: dict, pool_len: int) -> Optional[int]:
    """best_candidate_index if int in range, else None."""
    if "best_candidate_index" not in parsed:
        return None
    v: Any = parsed["best_candidate_index"]
    if isinstance(v, bool):
        return None
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if not isinstance(v, int):
        return None
    if v < 0 or v >= pool_len:
        return None
    return v


def _json_truthy(d: dict, *keys: str) -> bool:
    """True if any key is truthy (escalation-style flags)."""
    for k in keys:
        if k not in d:
            continue
        v = d[k]
        if v is True:
            return True
        if isinstance(v, str) and v.strip().lower() in ("true", "yes", "1"):
            return True
        if isinstance(v, (int, float)) and v == 1 and not isinstance(v, bool):
            return True
    return False


def _ollama_requests_escalation(parsed: dict) -> bool:
    return _json_truthy(
        parsed, "needs_escalation", "uncertain", "needs_cloud", "request_cloud"
    )

def _brace_match_end(s: str, start: int) -> int:
    depth = 0
    i = start
    n = len(s)
    in_str = False
    esc = False
    str_quote = ""
    while i < n:
        c = s[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == str_quote:
                in_str = False
        else:
            if c in ('"', "'"):
                in_str = True
                str_quote = c
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    return -1

def _repair_json_loose(s: str) -> str:
    t = s.strip()
    t = re.sub(r",\s*([}\]])", r"\1", t)
    return t

def _iter_json_candidates(text: str) -> List[str]:
    out: List[str] = []
    if not text:
        return out
    for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE):
        chunk = m.group(1).strip()
        if chunk.startswith("{"):
            out.append(chunk)
    i = 0
    while i < len(text):
        j = text.find("{", i)
        if j < 0:
            break
        e = _brace_match_end(text, j)
        if e > j:
            out.append(text[j : e + 1])
        i = j + 1
    return out

def _loads_dict_candidates(raw: str) -> Optional[dict]:
    for variant in (raw, _repair_json_loose(raw)):
        try:
            data = json.loads(variant)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            continue
    return None

def extract_json_from_text(text: str) -> dict:
    for cand in _iter_json_candidates(text):
        d = _loads_dict_candidates(cand)
        if d is not None:
            return d
    return {}


def _norm_ws_lower(s: str) -> str:
    return " ".join(s.lower().split())


def _query_body_overlap_hint(nl: str, code: str) -> str:
    """Coarse check: after whitespace normalization, does the full query (docstring) or its first line still look like a substring in code?"""
    if not nl or not code:
        return "empty_query_or_code"
    nln = _norm_ws_lower(nl)
    cdn = code.lower()
    if len(nln) >= 16 and nln in cdn:
        return "likely_substring_norm_ws"
    first = nl.strip().split("\n")[0].strip()
    fl = _norm_ws_lower(first)
    if len(fl) >= 16 and fl in cdn:
        return "likely_substring_first_line"
    return "no_obvious_whitespace_norm_substring"


async def _print_leakage_debug_samples_on_edge_rr0(
    orchestrator: Orchestrator,
    test_queries: List[Dict[str, Any]],
    results: List[Dict[str, Any]],
    *,
    max_samples: int,
    retrieve_k: int,
    query_max_len: int,
) -> None:
    """
    Re-run the bi-encoder for samples with edge_rank==0 and print the query and top-1 code (same as the "docstring literal in code" self-check).
    Indexing uses only records[].code (see csn_retriever); the query is encoded separately with encode(nl_query).
    """
    if max_samples <= 0 or orchestrator.csn_retriever is None:
        return
    print(
        "\n=== High-score self-check (--leakage-debug-samples): query vs top-1 bi-encoder code ===\n"
        "Index: vectors only for each record's `code` field; retrieval: sim = code_embeddings @ encode(query).\n"
        "Data: in `iter_csn_jsonl`, `code` comes from func_code_string / original_string; full functions often include docstrings,\n"
        "consistent with common CodeSearchNet setups; if the overlap heuristic is often a substring, literal overlap greatly lowers task difficulty.\n"
        "=================="
    )
    printed = 0
    rk = max(1, int(retrieve_k))
    for r in results:
        if printed >= max_samples:
            break
        if int(r.get("edge_rank", -1)) != 0:
            continue
        idx = int(r["query_idx"])
        if idx < 0 or idx >= len(test_queries):
            continue
        item = test_queries[idx]
        nl = (item.get("nl_query") or "").strip()
        gt_url = (item.get("url") or "").strip()

        def _search_one() -> List[Dict[str, Any]]:
            return orchestrator.csn_retriever.search(
                orchestrator,
                nl,
                top_k=rk,
                max_length=query_max_len,
            )

        cands = await asyncio.to_thread(_search_one)
        if not cands:
            print(f"\n===== Leakage debug query_idx={idx} =====\n(bi-encoder returned no results)\n====================")
            printed += 1
            continue
        top = cands[0]
        code0 = (top.get("code") or "").strip()
        url0 = (top.get("url") or "").strip()
        hint = _query_body_overlap_hint(nl, code0)
        gt_ok = bool(gt_url and url0 == gt_url)

        def _trunc(s: str, lim: int) -> str:
            t = s.replace("\r\n", "\n")
            return t if len(t) <= lim else t[: lim - 3] + "..."

        print(f"\n===== Leakage debug [{printed + 1}/{max_samples}] query_idx={idx} =====")
        print(f"GT_url==top1_url: {gt_ok} | overlap hint: {hint}")
        print("Query (nl_query):")
        print(_trunc(nl, 800))
        print("--------------------")
        print("Top-1 bi-encoder code (the `code` field sent to the encoder):")
        print(_trunc(code0, 1600))
        print("====================")
        printed += 1
    if printed == 0:
        print(
            "\n(No edge_rank==0 samples sampled: increase --leakage-debug-samples or check for almost no rank-0 results)"
        )


def load_unixcoder_base(
    orchestrator: Orchestrator,
    config: dict,
    *,
    language: str,
    pretrained_base_only: bool = False,
) -> str:
    """Load UniXcoder; return string used for embedding cache keys. ``pretrained_base_only`` → HF base only."""
    if orchestrator.code_encoder is not None and orchestrator.code_tokenizer is not None:
        return str(getattr(orchestrator, "_csn_embed_model_tag", ""))
    import torch
    from transformers import RobertaModel, RobertaTokenizer

    cd = config.get("clone_detection") or {}
    uc = cd.get("unixcoder") or {}
    model_name = uc.get("fallback_pretrained", "microsoft/unixcoder-base")
    lang = str(language).strip().lower()

    if pretrained_base_only:
        print(
            "Note: --pretrained-base-only is on; bi-encoder uses HuggingFace base "
            f"{model_name} (no local fine-tuned checkpoint)."
        )
    elif lang in ("python", "advtest", "cosqa"):
        # advtest / cosqa 均为 Python 函数检索，复用 CSN-python 微调双塔权重
        cs = config.get("code_search") or {}
        py_path = (cs.get("unixcoder_model_path_python") or "").strip()
        env_path = os.environ.get("CODE_SEARCH_UNIXCODER_PYTHON_PATH", "").strip()
        chosen: Optional[str] = None
        for raw in (py_path, env_path):
            if not raw:
                continue
            p = Path(raw).expanduser()
            if p.is_dir():
                chosen = str(p.resolve())
                break
        if chosen:
            model_name = chosen
        else:
            print(
                "Warning: no Python-specific UniXcoder directory found (set code_search.unixcoder_model_path_python "
                "or CODE_SEARCH_UNIXCODER_PYTHON_PATH); falling back to HuggingFace base."
            )
    elif lang == "java":
        cs = config.get("code_search") or {}
        java_path = (cs.get("unixcoder_model_path") or "").strip()
        env_path = os.environ.get("CODE_SEARCH_UNIXCODER_JAVA_PATH", "").strip()
        chosen: Optional[str] = None
        for raw in (java_path, env_path, (uc.get("model_path") or "").strip()):
            if not raw:
                continue
            p = Path(raw).expanduser()
            if p.is_dir():
                chosen = str(p.resolve())
                break
        if chosen:
            model_name = chosen
        else:
            print(
                "Warning: no Java-specific UniXcoder directory found (set code_search.unixcoder_model_path "
                "or CODE_SEARCH_UNIXCODER_JAVA_PATH); falling back to HF base."
            )
    elif lang == "go":
        cs = config.get("code_search") or {}
        go_path = (cs.get("unixcoder_model_path_go") or "").strip()
        env_path = os.environ.get("CODE_SEARCH_UNIXCODER_GO_PATH", "").strip()
        train_default = str(default_unixcoder_csn_go_output_dir().resolve())
        seen: set[str] = set()
        candidates: list[str] = []
        for raw in (go_path, env_path, train_default):
            if not raw or raw in seen:
                continue
            seen.add(raw)
            candidates.append(raw)
        chosen: Optional[str] = None
        for raw in candidates:
            p = Path(raw).expanduser()
            if p.is_dir():
                chosen = str(p.resolve())
                break
        if chosen:
            model_name = chosen
        else:
            print(
                "Warning: no Go-specific UniXcoder directory found (set code_search.unixcoder_model_path_go "
                "or CODE_SEARCH_UNIXCODER_GO_PATH); falling back to clone_detection.unixcoder.model_path / base."
            )
            model_path = (uc.get("model_path") or "").strip()
            if model_path:
                p = Path(model_path)
                if p.exists():
                    model_name = str(p)
    elif lang == "javascript":
        cs = config.get("code_search") or {}
        js_path = (cs.get("unixcoder_model_path_javascript") or "").strip()
        env_path = os.environ.get("CODE_SEARCH_UNIXCODER_JAVASCRIPT_PATH", "").strip()
        train_default = str(default_unixcoder_csn_javascript_output_dir().resolve())
        seen: set[str] = set()
        candidates: list[str] = []
        for raw in (js_path, env_path, train_default):
            if not raw or raw in seen:
                continue
            seen.add(raw)
            candidates.append(raw)
        chosen: Optional[str] = None
        for raw in candidates:
            p = Path(raw).expanduser()
            if p.is_dir():
                chosen = str(p.resolve())
                break
        if chosen:
            model_name = chosen
        else:
            print(
                "Warning: no JavaScript-specific UniXcoder directory found (set code_search.unixcoder_model_path_javascript "
                "or CODE_SEARCH_UNIXCODER_JAVASCRIPT_PATH); falling back to clone_detection.unixcoder.model_path / base."
            )
            model_path = (uc.get("model_path") or "").strip()
            if model_path:
                p = Path(model_path)
                if p.exists():
                    model_name = str(p)
    elif lang == "php":
        cs = config.get("code_search") or {}
        php_path = (cs.get("unixcoder_model_path_php") or "").strip()
        env_path = os.environ.get("CODE_SEARCH_UNIXCODER_PHP_PATH", "").strip()
        train_default = str(default_unixcoder_csn_php_output_dir().resolve())
        seen: set[str] = set()
        candidates: list[str] = []
        for raw in (php_path, env_path, train_default):
            if not raw or raw in seen:
                continue
            seen.add(raw)
            candidates.append(raw)
        chosen: Optional[str] = None
        for raw in candidates:
            p = Path(raw).expanduser()
            if p.is_dir():
                chosen = str(p.resolve())
                break
        if chosen:
            model_name = chosen
        else:
            print(
                "Warning: no PHP-specific UniXcoder directory found (set code_search.unixcoder_model_path_php "
                "or CODE_SEARCH_UNIXCODER_PHP_PATH); falling back to clone_detection.unixcoder.model_path / base."
            )
            model_path = (uc.get("model_path") or "").strip()
            if model_path:
                p = Path(model_path)
                if p.exists():
                    model_name = str(p)
    elif lang == "ruby":
        cs = config.get("code_search") or {}
        rb_path = (cs.get("unixcoder_model_path_ruby") or "").strip()
        env_path = os.environ.get("CODE_SEARCH_UNIXCODER_RUBY_PATH", "").strip()
        train_default = str(default_unixcoder_csn_ruby_output_dir().resolve())
        seen: set[str] = set()
        candidates: list[str] = []
        for raw in (rb_path, env_path, train_default):
            if not raw or raw in seen:
                continue
            seen.add(raw)
            candidates.append(raw)
        chosen: Optional[str] = None
        for raw in candidates:
            p = Path(raw).expanduser()
            if p.is_dir():
                chosen = str(p.resolve())
                break
        if chosen:
            model_name = chosen
        else:
            print(
                "Warning: no Ruby-specific UniXcoder directory found (set code_search.unixcoder_model_path_ruby "
                "or CODE_SEARCH_UNIXCODER_RUBY_PATH); falling back to clone_detection.unixcoder.model_path / base."
            )
            model_path = (uc.get("model_path") or "").strip()
            if model_path:
                p = Path(model_path)
                if p.exists():
                    model_name = str(p)
    else:
        model_path = (uc.get("model_path") or "").strip()
        if model_path:
            p = Path(model_path)
            if p.exists():
                model_name = str(p)

    print(f"Loading UniXcoder Base Model: {model_name} ...")
    orchestrator.code_tokenizer = RobertaTokenizer.from_pretrained(model_name)
    orchestrator.code_encoder = RobertaModel.from_pretrained(model_name)

    device_s = (uc.get("device") or "").strip().lower()
    if device_s in ("cpu", "cuda", "cuda:0"):
        device = torch.device(device_s)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    orchestrator.code_encoder.to(device)
    orchestrator.code_encoder.eval()
    setattr(orchestrator, "_csn_embed_model_tag", model_name)
    return model_name

def _chunk_indexed_evenly(
    indexed: List[Tuple[int, Dict[str, Any]]], num_parts: int
) -> List[List[Tuple[int, Dict[str, Any]]]]:
    """Split a list of (global index, sample) into num_parts chunks; at most as many parts as samples."""
    n = len(indexed)
    if n == 0:
        return []
    num_parts = max(1, min(int(num_parts), n))
    base, rem = divmod(n, num_parts)
    out: List[List[Tuple[int, Dict[str, Any]]]] = []
    start = 0
    for i in range(num_parts):
        sz = base + (1 if i < rem else 0)
        out.append(indexed[start : start + sz])
        start += sz
    return out


def _empty_stages(
    query_idx: int,
    edge_hit: bool,
    edge_rank: int,
    cloud_fallback_reason: str = "none",
) -> Dict[str, Any]:
    return {
        "query_idx": query_idx,
        "edge_hit": edge_hit,
        "edge_rank": edge_rank,
        "ce_rank": -1,
        "ollama_rank": -1,
        "ollama_parsed": False,
        "ollama_ok": False,
        "ollama_pick_idx": None,
        "cloud_rank": -1,
        "cloud_parsed": False,
        "cloud_pick_idx": None,
        "cloud_fallback_reason": cloud_fallback_reason,
    }


def _attach_latency(
    result: Dict[str, Any], lat: Dict[str, float], t0: float
) -> Dict[str, Any]:
    """Attach per-stage latency (ms) to one query result."""
    out = dict(result)
    out["bi_encoder_ms"] = round(float(lat.get("bi_encoder_ms", 0.0)), 3)
    out["ollama_ms"] = round(float(lat.get("ollama_ms", 0.0)), 3)
    out["cloud_ms"] = round(float(lat.get("cloud_ms", 0.0)), 3)
    out["e2e_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return out


def _percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return float(sorted_vals[f])
    return float(sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f))


def _latency_summary(values: List[float]) -> Dict[str, float]:
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    return {
        "count": len(vals),
        "mean_ms": round(sum(vals) / len(vals), 3),
        "p50_ms": round(_percentile(vals, 50), 3),
        "p95_ms": round(_percentile(vals, 95), 3),
    }


def _aggregate_latency_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate bi-encoder / Ollama / cloud / e2e latency summaries."""
    bi = [float(r["bi_encoder_ms"]) for r in results if float(r.get("bi_encoder_ms", 0) or 0) > 0]
    ol = [float(r["ollama_ms"]) for r in results if float(r.get("ollama_ms", 0) or 0) > 0]
    cl = [float(r["cloud_ms"]) for r in results if float(r.get("cloud_ms", 0) or 0) > 0]
    e2e = [float(r["e2e_ms"]) for r in results if float(r.get("e2e_ms", 0) or 0) > 0]
    return {
        "bi_encoder_latency": _latency_summary(bi),
        "ollama_latency": _latency_summary(ol),
        "cloud_latency": _latency_summary(cl),
        "e2e_latency": _latency_summary(e2e),
    }


async def _no_edge_cloud_rescue(
    idx: int,
    nl_query: str,
    ground_truth_url: str,
    edge_rank: int,
    orchestrator: Orchestrator,
    config: dict,
    pl: Dict[str, Any],
    query_max_length: int,
    search_lock: Optional[asyncio.Lock],
    lat: Optional[Dict[str, float]] = None,
    t0: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Cloud rescue when GT is absent from the first retrieve_k shortlist (oracle path).

    Explicitly non-deployable: it runs only with ``--oracle-routing`` and treats a missing
    ground truth as a failed first retrieval.  Returns ``None`` when GT was retrieved, in
    which case the caller continues on the normal path.
    """
    if edge_rank >= 0:
        return None
    if lat is None:
        lat = {"bi_encoder_ms": 0.0, "ollama_ms": 0.0, "cloud_ms": 0.0}
    if t0 is None:
        t0 = time.perf_counter()

    rescue_k = max(int(pl.get("cloud_rescue_k", 50)), int(pl.get("retrieve_k", 10)))
    use_refine = bool(pl.get("cloud_rescue_refine", True))

    arb = config.get("clone_detection", {}).get("cloud_arbitration", {})
    est_cloud_cost = float(arb.get("estimated_cost_cny", 0.002))
    rounds = 2 if use_refine else 1
    if not await orchestrator.budget_controller.can_afford(est_cloud_cost * rounds):
        return _attach_latency(
            {
                "query_idx": idx,
                "edge_hit": False,
                "edge_rank": -1,
                "ce_rank": -1,
                "ollama_rank": -1,
                "ollama_parsed": False,
                "ollama_ok": False,
                "ollama_pick_idx": None,
                "cloud_rank": -1,
                "cloud_parsed": False,
                "cloud_pick_idx": None,
                "cloud_fallback_reason": "budget_no_edge_rescue",
            },
            lat,
            t0,
        )

    cloud_client = orchestrator.cloud_factory.get_client()
    cloud_rank = -1
    cloud_parsed = False
    cloud_pick_idx: Optional[int] = None
    cloud_fallback_reason = "no_edge_rescue_pending"
    profile: CodeSearchLangProfile = pl["lang_profile"]

    search_query_for_pool = nl_query
    if use_refine:
        try:
            _tc = time.perf_counter()
            r0 = await cloud_client._call_api(
                _build_no_edge_refine_prompt(nl_query, profile),
                system_prompt=profile.no_edge_refine_system,
                max_tokens=512,
                json_response_format=False,
            )
            lat["cloud_ms"] += (time.perf_counter() - _tc) * 1000.0
            c0 = r0.get("content", "")
            p0 = extract_json_from_text(c0)
            rq = _refined_search_query_from_parsed(p0)
            if rq:
                search_query_for_pool = rq
            await orchestrator.budget_controller.record_expense(
                est_cloud_cost,
                orchestrator.cloud_factory.default_provider,
                cloud_client.model,
                int(r0.get("tokens") or 0),
                "code_search_no_edge_refine",
                details=f"query={idx}",
            )
        except Exception as e:
            print(f"  analyze_query {idx} no_edge 云端改写 query 调用失败，回退原 query: {e}")
            search_query_for_pool = nl_query

    def _run_rescue_pool() -> List[Dict[str, Any]]:
        if pl.get("no_bi_encoder"):
            cl = pl.get("corpus_list") or []
            return build_random_corpus_pool(
                cl,
                ground_truth_url,
                rescue_k,
                idx,
                seed=int(pl.get("random_pool_seed", 42)) + 79_199,
            )
        return orchestrator.csn_retriever.search(
            orchestrator,
            search_query_for_pool,
            top_k=rescue_k,
            max_length=query_max_length,
        )

    _tb = time.perf_counter()
    if search_lock is not None:
        async with search_lock:
            rescue_pool = await asyncio.to_thread(_run_rescue_pool)
    else:
        rescue_pool = await asyncio.to_thread(_run_rescue_pool)
    lat["bi_encoder_ms"] += (time.perf_counter() - _tb) * 1000.0

    gt_in_pool = _ground_truth_index(rescue_pool, ground_truth_url)

    try:
        _tc = time.perf_counter()
        response = await cloud_client._call_api(
            _build_rerank_prompt(nl_query, rescue_pool, profile.code_fence),
            system_prompt=profile.rerank_system,
            max_tokens=1024,
            json_response_format=False,
        )
        lat["cloud_ms"] += (time.perf_counter() - _tc) * 1000.0
        content = response.get("content", "")
        parsed = extract_json_from_text(content)
        best_c = _valid_best_candidate_index(parsed, len(rescue_pool))
        if best_c is None:
            print(f"  analyze_query {idx}: no_edge 解救云返回无有效 best_candidate_index")
            cloud_fallback_reason = "no_edge_rescue_cloud_invalid_parse"
            cloud_parsed = False
        else:
            cloud_rank = gt_rank_after_pick(gt_in_pool, best_c, len(rescue_pool))
            cloud_parsed = True
            cloud_pick_idx = best_c
            cloud_fallback_reason = "cloud_success_no_edge_rescue"
            await orchestrator.budget_controller.record_expense(
                est_cloud_cost,
                orchestrator.cloud_factory.default_provider,
                cloud_client.model,
                int(response.get("tokens") or 0),
                "code_search_no_edge_rescue",
                details=f"query={idx}",
            )
    except Exception as e:
        print(f"  analyze_query {idx} no_edge cloud rescue error: {e}")
        cloud_parsed = False
        cloud_pick_idx = None
        cloud_rank = -1
        cloud_fallback_reason = "no_edge_rescue_cloud_api_error"

    return _attach_latency(
        {
            "query_idx": idx,
            "edge_hit": False,
            "edge_rank": -1,
            "ce_rank": -1,
            "ollama_rank": -1,
            "ollama_parsed": False,
            "ollama_ok": False,
            "ollama_pick_idx": None,
            "cloud_rank": cloud_rank,
            "cloud_parsed": cloud_parsed,
            "cloud_pick_idx": cloud_pick_idx,
            "cloud_fallback_reason": cloud_fallback_reason,
        },
        lat,
        t0,
    )


async def analyze_query(
    query_item: Dict[str, Any],
    idx: int,
    config: dict,
    orchestrator: Orchestrator,
    pl: Dict[str, Any],
    query_max_length: int = 512,
    skip_cloud: bool = False,
    search_lock: Optional[asyncio.Lock] = None,
) -> Dict[str, Any]:
    retrieve_k = int(pl["retrieve_k"])
    llm_pool_k = int(pl["llm_pool_k"])
    use_ce = bool(pl["use_ce"])
    ce_model = pl.get("ce_model")
    ce_max_code_chars = int(pl["ce_max_code_chars"])
    ce_batch_size = int(pl["ce_batch_size"])
    ollama_deep_max_tokens = int(pl["ollama_deep_max_tokens"])
    ollama_deep_timeout = float(pl["ollama_deep_timeout"])
    profile: CodeSearchLangProfile = pl["lang_profile"]

    t0 = time.perf_counter()
    lat: Dict[str, float] = {
        "bi_encoder_ms": 0.0,
        "ollama_ms": 0.0,
        "cloud_ms": 0.0,
    }

    def _fin(d: Dict[str, Any]) -> Dict[str, Any]:
        # Override-guard bookkeeping (None = this stage produced no usable pick).
        d.setdefault("ollama_override_applied", ollama_override_applied)
        d.setdefault("ollama_override_veto_reason", ollama_override_veto_reason)
        d.setdefault("cloud_override_applied", cloud_override_applied)
        d.setdefault("cloud_override_veto_reason", cloud_override_veto_reason)
        return _attach_latency(d, lat, t0)

    edge_hit = False
    edge_rank = -1
    # Override-guard state (set only when a stage returns a usable pick).
    ollama_override_applied: Optional[bool] = None
    ollama_override_veto_reason = "none"
    cloud_override_applied: Optional[bool] = None
    cloud_override_veto_reason = "none"
    try:
        nl_query = query_item["nl_query"]
        ground_truth_url = query_item["url"]

        def _sync_search_only() -> List[Dict[str, Any]]:
            return orchestrator.csn_retriever.search(
                orchestrator, nl_query, top_k=retrieve_k, max_length=query_max_length
            )

        def _random_topk() -> List[Dict[str, Any]]:
            import random as _rnd

            rng = _rnd.Random(idx * 1000003 + retrieve_k)
            recs = orchestrator.csn_retriever.records
            k = min(retrieve_k, len(recs))
            picks = rng.sample(range(len(recs)), k)
            return [dict(recs[i]) for i in picks]

        def _sync_bi_topk() -> List[Dict[str, Any]]:
            return orchestrator.csn_retriever.search(
                orchestrator, nl_query, top_k=retrieve_k, max_length=query_max_length
            )

        def _sync_ce_on(c_topk: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            if use_ce and ce_model is not None:
                return rerank_candidates(
                    nl_query,
                    c_topk,
                    ce_model,
                    max_code_chars=ce_max_code_chars,
                    batch_size=ce_batch_size,
                )
            return [dict(x) for x in c_topk]

        if skip_cloud:
            _tb = time.perf_counter()
            if pl.get("no_bi_encoder"):
                if search_lock is not None:
                    async with search_lock:
                        candidates_wide = await asyncio.to_thread(_random_topk)
                else:
                    candidates_wide = await asyncio.to_thread(_random_topk)
            else:
                if search_lock is not None:
                    async with search_lock:
                        candidates_wide = await asyncio.to_thread(_sync_search_only)
                else:
                    candidates_wide = await asyncio.to_thread(_sync_search_only)
            lat["bi_encoder_ms"] += (time.perf_counter() - _tb) * 1000.0
            edge_rank = _ground_truth_index(candidates_wide, ground_truth_url)
            # Retrieval only: no later stage exists.  GT is read to score and label the
            # record; whether it was retrieved decides nothing about execution.
            return _fin(
                _empty_stages(
                    idx, edge_rank >= 0, edge_rank, retrieval_only_reason(edge_rank)
                )
            )

        _tb = time.perf_counter()
        if pl.get("no_bi_encoder"):
            if search_lock is not None:
                async with search_lock:
                    candidates_wide = await asyncio.to_thread(_random_topk)
            else:
                candidates_wide = await asyncio.to_thread(_random_topk)
        else:
            if search_lock is not None:
                async with search_lock:
                    candidates_wide = await asyncio.to_thread(_sync_bi_topk)
            else:
                candidates_wide = await asyncio.to_thread(_sync_bi_topk)
        lat["bi_encoder_ms"] += (time.perf_counter() - _tb) * 1000.0

        edge_rank = _ground_truth_index(candidates_wide, ground_truth_url)
        edge_hit = edge_rank >= 0

        # shortlist score margin (top1 vs topK); no GT
        _sims = [
            float(c.get("similarity", 0.0) or 0.0) for c in candidates_wide[:retrieve_k]
        ]
        bi_top1_score = _sims[0] if _sims else 0.0
        bi_topk_score = _sims[-1] if _sims else 0.0
        bi_score_margin = bi_top1_score - bi_topk_score
        score_margin_threshold = float(pl.get("score_margin_threshold", -1.0))
        low_margin_trigger = (
            score_margin_threshold >= 0.0
            and bi_score_margin < score_margin_threshold
        )
        # GT-free override guard (csn_eval_integrity.override_allowed).  It can only VETO a
        # pick -- never choose one -- and never reads the ground truth.  A vetoed pick leaves
        # the candidate order unchanged.  Defaults = legacy behaviour (every pick applied).
        _max_promote = pl.get("override_max_promote_rank")
        _edge_override_policy: Dict[str, Any] = dict(
            max_promote_rank=None if _max_promote is None else int(_max_promote),
            low_margin_only=bool(pl.get("edge_override_low_margin_only", False)),
            low_margin=low_margin_trigger,
        )
        _cloud_override_policy: Dict[str, Any] = dict(
            max_promote_rank=None if _max_promote is None else int(_max_promote),
            low_margin_only=bool(pl.get("cloud_override_low_margin_only", False)),
            low_margin=low_margin_trigger,
        )

        # GT integrity: whether the ground truth is in the shortlist must not change
        # which stages run.  Deployable runs and the always-cloud baseline therefore
        # continue below for every query (a GT-absent query just scores 0).  Ablations
        # also continue, so their cost includes GT-absent queries like a real deployment.
        # The only GT-driven branch is the oracle upper bound, behind --oracle-routing.
        if (
            not (pl.get("bi_ce_only") or pl.get("bi_ollama_only"))
            and pl.get("oracle_routing", False)
            and pl.get("enable_cloud_rescue", True)
        ):
            rescued = await _no_edge_cloud_rescue(
                idx,
                nl_query,
                ground_truth_url,
                edge_rank,
                orchestrator,
                config,
                pl,
                query_max_length,
                search_lock,
                lat=lat,
                t0=t0,
            )
            if rescued is not None:  # gt-audit: allow oracle-only
                return _fin(rescued)

        if search_lock is not None:
            async with search_lock:
                ranked_full = await asyncio.to_thread(
                    lambda: _sync_ce_on(candidates_wide)
                )
        else:
            ranked_full = await asyncio.to_thread(lambda: _sync_ce_on(candidates_wide))

        pool = ranked_full[:llm_pool_k]
        ce_rank = _ground_truth_index(pool, ground_truth_url)

        if pl.get("bi_ce_only"):
            return _fin(
                {
                    "query_idx": idx,
                    "edge_hit": edge_hit,
                    "edge_rank": edge_rank,
                    "ce_rank": ce_rank,
                    "ollama_rank": -1,
                    "ollama_parsed": False,
                    "ollama_ok": False,
                    "ollama_pick_idx": None,
                    "cloud_rank": -1,
                    "cloud_parsed": False,
                    "cloud_pick_idx": None,
                    "cloud_fallback_reason": "bi_ce_only",
                }
            )

        # Retrieval-confidence short-circuit (--retriever-margin-stay): a retriever whose
        # top-1 clearly dominates the shortlist is trusted outright; neither the edge SLM
        # nor the cloud is invoked.  Decided from the retriever similarity scores only,
        # never from the ground truth.  Not an oracle: GT-present and GT-absent queries
        # with the same margin take the same path.
        _rm_stay = pl.get("retriever_margin_stay")
        if (
            _rm_stay is not None
            and not (pl.get("bi_ce_only") or pl.get("bi_ollama_only"))
            and not pl.get("oracle_routing", False)
            and bi_score_margin >= float(_rm_stay)
        ):
            return _fin(
                {
                    "query_idx": idx,
                    "edge_hit": edge_hit,
                    "edge_rank": edge_rank,
                    "ce_rank": ce_rank,
                    "ollama_rank": -1,
                    "ollama_parsed": False,
                    "ollama_pick_idx": None,
                    "ollama_scores": None,
                    "score_margin": None,
                    "edge_confident": None,
                    "retriever_confident": True,
                    "ollama_ok": False,
                    "cloud_rank": -1,
                    "cloud_parsed": False,
                    "cloud_pick_idx": None,
                    "cloud_fallback_reason": "retriever_confident_stay",
                    "bi_top1_score": bi_top1_score,
                    "bi_topk_score": bi_topk_score,
                    "bi_score_margin": bi_score_margin,
                }
            )

        ollama_rank = -1
        ollama_parsed = False
        ollama_ok = False
        # Index the edge SLM picked (None = no usable index).  Logged for auditing.
        ollama_pick_idx: Optional[int] = None
        # --edge-score-mode only: per-candidate scores and (top-1 minus top-2) margin.
        ollama_scores: Optional[List[int]] = None
        score_margin: Optional[int] = None
        pre_cloud_trigger = "none"
        # --edge-stay-margin only: True = the edge was confident and kept the query,
        # False = not confident (or no usable scores) and the cloud was asked, None = rule off.
        edge_confident: Optional[bool] = None

        if pl.get("skip_ollama"):
            pre_cloud_trigger = "skip_ollama_direct_cloud"
        else:
            li = orchestrator.local_inference
            if li is None:
                raise RuntimeError("local_inference is not initialized")
            try:
                _to = time.perf_counter()
                _score_mode = bool(pl.get("edge_score_mode", False))
                ollama_text = await li.generate_text(
                    _build_ollama_score_prompt(nl_query, pool, profile)
                    if _score_mode
                    else _build_ollama_rerank_prompt(nl_query, pool, profile),
                    system=SCORE_OLLAMA_SYSTEM if _score_mode else profile.ollama_system,
                    max_tokens=ollama_deep_max_tokens,
                    timeout_sec=ollama_deep_timeout,
                )
                lat["ollama_ms"] += (time.perf_counter() - _to) * 1000.0
                if not (ollama_text and ollama_text.strip()):
                    print(f"  analyze_query {idx}: Ollama 空响应，触发云端重排")
                    pre_cloud_trigger = "ollama_empty_response"
                else:
                    op = extract_json_from_text(ollama_text)
                    if pl.get("edge_score_mode", False):
                        # Listwise rerank: the shortlist is sorted by score, ties keeping the
                        # retrieval order.  Whether the margin
                        # is wide enough to stay local is decided in code from the logged scores,
                        # never by the model, so the threshold is tunable without another run.
                        _scores = _valid_scores(op, len(pool))
                        wants_escalation = False
                        if _scores is not None:
                            _order = sorted(range(len(_scores)), key=lambda i: (-_scores[i], i))
                            best_o = _order[0]
                            ollama_scores = _scores
                            score_margin = _scores[_order[0]] - _scores[_order[1]] if len(_order) > 1 else 0
                        else:
                            best_o = None
                    else:
                        wants_escalation = _ollama_requests_escalation(op)
                        best_o = _valid_best_candidate_index(op, len(pool))
                    if wants_escalation:
                        pre_cloud_trigger = "ollama_needs_escalation"
                        if best_o is not None:
                            # Scored like any reranking pick: the pick moves to top-1, so a wrong
                            # pick ranked after the GT pushes it down one slot.
                            ollama_rank, ollama_override_applied, ollama_override_veto_reason = override_rank(
                                ce_rank, best_o, len(pool), **_edge_override_policy
                            )
                            ollama_parsed = True
                            ollama_pick_idx = best_o
                        print(
                            f"  analyze_query {idx}: Ollama needs_escalation=true，触发云端重排"
                        )
                    elif best_o is not None:
                        if _score_mode:
                            # listwise rerank: every candidate moves to its score-sorted position
                            ollama_rank = gt_rank_under_score_sort(ollama_scores, ce_rank, len(pool))
                            ollama_override_applied = best_o != 0
                            ollama_override_veto_reason = "score_sort"
                        else:
                            ollama_rank, ollama_override_applied, ollama_override_veto_reason = override_rank(
                                ce_rank, best_o, len(pool), **_edge_override_policy
                            )
                        ollama_parsed = True
                        ollama_pick_idx = best_o
                        ollama_ok = True
                        pre_cloud_trigger = "none"
                    else:
                        pre_cloud_trigger = "ollama_invalid_index"
                        print(
                            f"  analyze_query {idx}: Ollama 无有效 best_candidate_index，触发云端重排"
                        )
            except Exception as e:
                print(f"  analyze_query {idx} Ollama error: {e}，触发云端重排")
                pre_cloud_trigger = "ollama_exception"

        if pl.get("bi_ollama_only"):
            _cfr = "bi_ollama_only" if ollama_ok else f"bi_ollama_only_{pre_cloud_trigger}"
            return _fin(
                {
                    "query_idx": idx,
                    "edge_hit": edge_hit,
                    "edge_rank": edge_rank,
                    "ce_rank": ce_rank,
                    "ollama_rank": ollama_rank,
                    "ollama_parsed": ollama_parsed,
                    "ollama_pick_idx": ollama_pick_idx,
                    "ollama_scores": ollama_scores,
                    "score_margin": score_margin,
                "edge_confident": edge_confident,
                    "ollama_ok": ollama_ok,
                    "cloud_rank": -1,
                    "cloud_parsed": False,
                    "cloud_pick_idx": None,
                    "cloud_fallback_reason": _cfr,
                    "bi_top1_score": bi_top1_score,
                    "bi_topk_score": bi_topk_score,
                    "bi_score_margin": bi_score_margin,
                }
            )

        cloud_rank = -1
        cloud_parsed = False
        # Index the cloud LLM picked (None = not invoked or no usable index).
        cloud_pick_idx: Optional[int] = None
        cloud_fallback_reason = "none"
        _cloud_score_mode = bool(pl.get("cloud_score_mode", False))
        cloud_scores: Optional[List[int]] = None

        force_cloud = bool(pl.get("force_cloud", False))
        # Edge-first rule (--edge-stay-margin).  The edge keeps the query when it is confident:
        # its top-1 minus top-2 score margin is wide enough and, optionally, its top-1 is also
        # the retriever's top-1.  Decided from the logged scores only; the ground truth is never
        # read.  Every other query goes to the cloud, and the cloud call is physically skipped
        # for the queries the edge keeps.  With the rule on, the legacy retriever-margin trigger
        # is not used (one rule, stated in one place).
        _stay_margin = pl.get("edge_stay_margin")
        edge_stay = False
        if _stay_margin is not None:
            if ollama_ok:
                _conf = bool(
                    ollama_scores is not None
                    and score_margin is not None
                    and float(score_margin) >= float(_stay_margin)
                )
                if pl.get("edge_stay_require_agree"):
                    _conf = _conf and ollama_pick_idx == 0
                edge_confident = _conf
                edge_stay = _conf and not force_cloud
                if not edge_stay:
                    pre_cloud_trigger = "force_cloud_always" if force_cloud else "edge_not_confident"
            else:
                edge_confident = False
        if edge_stay:
            cloud_fallback_reason = "edge_confident_stay_local"
        elif _stay_margin is None and low_margin_trigger and ollama_ok and not force_cloud:
            # low score margin -> cloud even if Ollama ok
            pre_cloud_trigger = "low_score_margin"
            cloud_fallback_reason = "low_score_margin"
            cloud_client = orchestrator.cloud_factory.get_client()
            cloud_prompt = (
                _build_ollama_score_prompt(nl_query, pool, profile)
                if _cloud_score_mode
                else _build_rerank_prompt(nl_query, pool, profile.code_fence)
            )
            arb = config.get("clone_detection", {}).get("cloud_arbitration", {})
            est_cloud_cost = float(arb.get("estimated_cost_cny", 0.002))

            if not await orchestrator.budget_controller.can_afford(est_cloud_cost):
                print(
                    f"  DEBUG query {idx}: Budget insufficient，无法发起云端重排"
                )
                cloud_fallback_reason = "budget_low_score_margin"
            else:
                try:
                    _tc = time.perf_counter()
                    response = await cloud_client._call_api(
                        cloud_prompt,
                        system_prompt=(
                            SCORE_OLLAMA_SYSTEM
                            if _cloud_score_mode
                            else profile.rerank_system
                        ),
                        max_tokens=1024,
                        json_response_format=False,
                    )
                    lat["cloud_ms"] += (time.perf_counter() - _tc) * 1000.0
                    content = response.get("content", "")
                    parsed = extract_json_from_text(content)
                    if _cloud_score_mode:
                        _cs = _valid_scores(parsed, len(pool))
                        if _cs is None:
                            best_c = None
                        else:
                            cloud_scores = _cs
                            best_c = sorted(range(len(_cs)), key=lambda i: (-_cs[i], i))[0]
                    else:
                        best_c = _valid_best_candidate_index(parsed, len(pool))
                    if best_c is None:
                        print(
                        f"  analyze_query {idx}: cloud returned no usable index; keeping the current "
                        "order (the API call completed and is charged)"
                        )
                        cloud_fallback_reason = "cloud_invalid_parse_low_margin"
                        cloud_parsed = False
                        cloud_pick_idx = None
                        from shared.prompts import estimate_cost
                        # Tokens were consumed even though the output was unusable: charge the call.
                        await orchestrator.budget_controller.record_expense(
                            estimate_cost(cloud_prompt, int(response.get("tokens") or 0), cloud_client.model),
                            orchestrator.cloud_factory.default_provider,
                            cloud_client.model,
                            int(response.get("tokens") or 0),
                            "code_search_rerank_low_margin",
                            details=f"query={idx}",
                        )
                    else:
                        if _cloud_score_mode:
                            cloud_rank = gt_rank_under_score_sort(cloud_scores, ce_rank, len(pool))
                            cloud_override_applied = best_c != 0
                            cloud_override_veto_reason = "score_sort"
                        else:
                            cloud_rank, cloud_override_applied, cloud_override_veto_reason = override_rank(
                                ce_rank, best_c, len(pool), **_cloud_override_policy
                            )
                        cloud_parsed = True
                        cloud_pick_idx = best_c
                        cloud_fallback_reason = "cloud_success_low_margin"
                        from shared.prompts import estimate_cost
                        _est = estimate_cost(
                            cloud_prompt,
                            int(response.get("tokens") or 0),
                            cloud_client.model,
                        )
                        await orchestrator.budget_controller.record_expense(
                            _est,
                            orchestrator.cloud_factory.default_provider,
                            cloud_client.model,
                            int(response.get("tokens") or 0),
                            "code_search_rerank_low_margin",
                            details=f"query={idx}",
                        )
                except Exception as e:
                    print(f"  analyze_query {idx} cloud error: {e}")
                    cloud_fallback_reason = "cloud_api_error_low_margin"
        elif _stay_margin is None and ollama_ok and not force_cloud:
            cloud_fallback_reason = "none"
        else:
            if force_cloud and ollama_ok:
                pre_cloud_trigger = "force_cloud_always"
            cloud_fallback_reason = pre_cloud_trigger
            cloud_client = orchestrator.cloud_factory.get_client()
            cloud_prompt = (
                _build_ollama_score_prompt(nl_query, pool, profile)
                if _cloud_score_mode
                else _build_rerank_prompt(nl_query, pool, profile.code_fence)
            )
            arb = config.get("clone_detection", {}).get("cloud_arbitration", {})
            est_cloud_cost = float(arb.get("estimated_cost_cny", 0.002))

            if not await orchestrator.budget_controller.can_afford(est_cloud_cost):
                print(
                    f"  DEBUG query {idx}: Budget insufficient, cannot start cloud rerank"
                )
                cloud_fallback_reason = "budget_after_ollama_fail"
            else:
                try:
                    _tc = time.perf_counter()
                    response = await cloud_client._call_api(
                        cloud_prompt,
                        system_prompt=(
                            SCORE_OLLAMA_SYSTEM
                            if _cloud_score_mode
                            else profile.rerank_system
                        ),
                        max_tokens=1024,
                        json_response_format=False,
                    )
                    lat["cloud_ms"] += (time.perf_counter() - _tc) * 1000.0
                    content = response.get("content", "")
                    parsed = extract_json_from_text(content)
                    if _cloud_score_mode:
                        _cs = _valid_scores(parsed, len(pool))
                        if _cs is None:
                            best_c = None
                        else:
                            cloud_scores = _cs
                            best_c = sorted(range(len(_cs)), key=lambda i: (-_cs[i], i))[0]
                    else:
                        best_c = _valid_best_candidate_index(parsed, len(pool))
                    if best_c is None:
                        print(
                        f"  analyze_query {idx}: cloud returned no usable index; keeping the current "
                        "order (the API call completed and is charged)"
                        )
                        cloud_fallback_reason = "cloud_invalid_parse"
                        cloud_parsed = False
                        cloud_pick_idx = None
                        from shared.prompts import estimate_cost
                        # Tokens were consumed even though the output was unusable: charge the call.
                        await orchestrator.budget_controller.record_expense(
                            estimate_cost(cloud_prompt, int(response.get("tokens") or 0), cloud_client.model),
                            orchestrator.cloud_factory.default_provider,
                            cloud_client.model,
                            int(response.get("tokens") or 0),
                            "code_search_rerank",
                            details=f"query={idx}",
                        )
                    else:
                        if _cloud_score_mode:
                            cloud_rank = gt_rank_under_score_sort(cloud_scores, ce_rank, len(pool))
                            cloud_override_applied = best_c != 0
                            cloud_override_veto_reason = "score_sort"
                        else:
                            cloud_rank, cloud_override_applied, cloud_override_veto_reason = override_rank(
                                ce_rank, best_c, len(pool), **_cloud_override_policy
                            )
                        cloud_parsed = True
                        cloud_pick_idx = best_c
                        cloud_fallback_reason = "cloud_success_after_fallback"
                        from shared.prompts import estimate_cost
                        _est = estimate_cost(
                            cloud_prompt,
                            int(response.get("tokens") or 0),
                            cloud_client.model,
                        )
                        await orchestrator.budget_controller.record_expense(
                            _est,
                            orchestrator.cloud_factory.default_provider,
                            cloud_client.model,
                            int(response.get("tokens") or 0),
                            "code_search_rerank",
                            details=f"query={idx}",
                        )
                except Exception as e:
                    print(f"  analyze_query {idx} cloud error: {e}")
                    cloud_fallback_reason = "cloud_api_error"

        return _fin(
            {
                "query_idx": idx,
                "edge_hit": edge_hit,
                "edge_rank": edge_rank,
                "ce_rank": ce_rank,
                "ollama_rank": ollama_rank,
                "ollama_parsed": ollama_parsed,
                "ollama_pick_idx": ollama_pick_idx,
                "ollama_scores": ollama_scores,
                "score_margin": score_margin,
                "edge_confident": edge_confident,
                "ollama_ok": ollama_ok,
                "cloud_rank": cloud_rank,
                "cloud_parsed": cloud_parsed,
                "cloud_pick_idx": cloud_pick_idx,
                "cloud_scores": cloud_scores,
                "cloud_fallback_reason": cloud_fallback_reason,
                "bi_top1_score": bi_top1_score,
                "bi_topk_score": bi_topk_score,
                "bi_score_margin": bi_score_margin,
            }
        )

    except Exception as e:
        print(f"  analyze_query {idx} error: {e}")
        return _fin(
            {
                "query_idx": idx,
                "edge_hit": edge_hit,
                "edge_rank": edge_rank,
                "ce_rank": -1,
                "ollama_rank": -1,
                "ollama_parsed": False,
                "ollama_ok": False,
                "ollama_pick_idx": None,
                "cloud_rank": -1,
                "cloud_parsed": False,
                "cloud_pick_idx": None,
                "cloud_fallback_reason": "pipeline_exception",
            }
        )




async def run_evaluation(args: argparse.Namespace, config: dict):
    # Refuse to run if this script lets the ground truth drive any stage decision.
    _gt_findings = _audit_gt_integrity(__file__)
    if _gt_findings:
        print("Error: ground-truth integrity audit failed for " + str(__file__))
        for _f in _gt_findings:
            print("  " + _f)
        return
    orchestrator = Orchestrator(config)
    lang = str(args.language).strip().lower()
    try:
        await orchestrator.initialize()
        embed_model_tag = load_unixcoder_base(
            orchestrator,
            config,
            language=lang,
            pretrained_base_only=bool(
                getattr(args, "pretrained_base_only", False)
            ),
        )

        clean_root = default_csn_clean_dataset_root()
        env_lang = os.environ.get("CSN_LANG_DIR", "").strip()
        if env_lang:
            dataset_dir = Path(env_lang).expanduser().resolve()
        else:
            dataset_dir = (clean_root / lang).resolve()
        if not dataset_dir.is_dir():
            print(
                f"Error: dataset directory does not exist: {dataset_dir}\n"
                f"  Prepare GraphCodeBERT-clean {lang} data, or set CSN_LANG_DIR to a directory that contains test.jsonl."
            )
            return
        print(f"Dataset directory (GraphCodeBERT clean, language={lang}): {dataset_dir}")
        test_path = dataset_dir / "test.jsonl"
        codebase_path = dataset_dir / "codebase.jsonl"

        cfg_root = Path(str(config.get("models", {}).get("root", "G:/Ollama_Models")))
        if cfg_root.exists():
            cache_dir = cfg_root / "1"
        else:
            cache_dir = default_eval_models_parent(config) / "1"
            cache_dir.mkdir(parents=True, exist_ok=True)

        # Full-corpus index: GraphCodeBERT-style codebase.jsonl; fallback to test.jsonl only if missing.
        index_max = None if int(args.index_size) <= 0 else int(args.index_size)
        if codebase_path.is_file():
            index_path = codebase_path
            corpus_mode = True
            print(f"Indexer: full codebase {index_path.name} (corpus_mode=True).")
        else:
            index_path = test_path
            corpus_mode = False
            print(
                f"Indexer: {index_path.name} only (codebase.jsonl not found under {dataset_dir})."
            )

        cs_eval = config.get("code_search") or {}
        strip_py_idx = bool(cs_eval.get("strip_python_code_docstrings", False)) and (
            str(lang).strip().lower() in ("python", "advtest", "cosqa")
        )

        orchestrator.csn_retriever = CSNRetriever.build_or_load(
            orchestrator,
            data_path=index_path,
            cache_dir=cache_dir,
            max_samples=index_max,
            encode_len=args.encode_len,
            batch_size=32,
            corpus_mode=corpus_mode,
            cache_model_tag=embed_model_tag or "",
            strip_python_docstrings=strip_py_idx,
        )
        
        if orchestrator.csn_retriever is None:
            print("Failed to initialize CSN Retriever.")
            return
            
        # Load test queries
        print(f"Loading test queries from {test_path}...")
        sample_max = None if int(args.sample) <= 0 else int(args.sample)
        test_queries = load_csn_dataset(
            test_path, max_samples=sample_max, require_code=False
        )
        print(f"Loaded {len(test_queries)} test queries.")
        if not test_queries:
            print(
                "Error: zero test queries. Check:\n"
                f"  - test.jsonl exists and is non-empty: {test_path}\n"
                "  - project/data path: this repo may look under code-ana1 / code-anal / code-analyze on the data disk\n"
                "  - clean test.jsonl may be NL + url only (no code); ensure url is non-empty and the file is JSONL\n"
                "  - CSN_LANG_DIR points to a directory with a valid test.jsonl"
            )
            return

        cs = config.get("code_search") or {}
        retrieve_k = max(1, int(args.top_k))
        llm_pool_k = int(cs.get("llm_pool_k", 10))
        if getattr(args, "llm_pool_k", None) is not None:
            llm_pool_k = int(args.llm_pool_k)
        llm_pool_k = min(llm_pool_k, retrieve_k)
        use_ce = bool(
            _CODE_SEARCH_USE_CE or bool(getattr(args, "use_ce", False))
        )
        ce_model_name = str(cs.get("ce_model", "cross-encoder/ms-marco-MiniLM-L-6-v2"))
        if getattr(args, "ce_model", None):
            ce_model_name = str(args.ce_model)
        ce_max_code_chars = int(cs.get("ce_max_code_chars", 2000))
        ce_batch_size = int(cs.get("ce_batch_size", 16))
        ollama_deep_max_tokens = int(cs.get("ollama_deep_max_tokens", 4096))
        ollama_deep_timeout = float(cs.get("ollama_deep_timeout", 120))
        cloud_rescue_k = int(cs.get("cloud_rescue_k", 50))
        if getattr(args, "cloud_rescue_k", None) is not None:
            cloud_rescue_k = int(args.cloud_rescue_k)
        cloud_rescue_refine = bool(cs.get("cloud_rescue_refine", True))
        if getattr(args, "no_cloud_rescue_refine", False):
            cloud_rescue_refine = False
        score_margin_threshold = float(cs.get("score_margin_threshold", -1.0))
        if getattr(args, "score_margin_threshold", None) is not None:
            score_margin_threshold = float(args.score_margin_threshold)
        oracle_routing = bool(getattr(args, "oracle_routing", False))

        try:
            check_pool_k(
                retrieve_k,
                llm_pool_k,
                allow_mismatch=bool(getattr(args, "allow_pool_k_mismatch", False))
                # --bi-ce-only / --bi-ollama-only force pool_k = top-k further below.
                or bool(getattr(args, "bi_ce_only", False))
                or bool(getattr(args, "bi_ollama_only", False)),
            )
        except ValueError as _e:
            print(f"Error: {_e}")
            return

        ce_model = None
        skip_cloud = bool(getattr(args, "skip_cloud", False))
        bi_ce_only = bool(getattr(args, "bi_ce_only", False))
        bi_ollama_only = bool(getattr(args, "bi_ollama_only", False))
        skip_ollama = bool(getattr(args, "skip_ollama", False))
        no_bi_encoder = bool(getattr(args, "no_bi_encoder", False))
        if bi_ce_only and skip_cloud:
            print("Error: --bi-ce-only and --skip-cloud cannot be used together.")
            return
        if bi_ollama_only and skip_cloud:
            print("Error: --bi-ollama-only and --skip-cloud cannot be used together.")
            return
        if bi_ollama_only and bi_ce_only:
            print("Error: --bi-ollama-only and --bi-ce-only cannot be used together.")
            return
        if bi_ce_only:
            use_ce = True
            if llm_pool_k != retrieve_k:
                print(
                    f"[--bi-ce-only] CE pool aligned with bi-encoder Top-K: llm_pool_k "
                    f"{llm_pool_k} -> {retrieve_k} (= --top-k)."
                )
            llm_pool_k = retrieve_k
        if bi_ollama_only:
            if getattr(args, "use_ce", False):
                print("Note: --bi-ollama-only conflicts with --use-ce; running without CE.")
            use_ce = False
            if llm_pool_k != retrieve_k:
                print(
                    f"[--bi-ollama-only] Ollama pool aligned with bi-encoder Top-K: llm_pool_k "
                    f"{llm_pool_k} -> {retrieve_k} (= --top-k)."
                )
            llm_pool_k = retrieve_k

        if bi_ce_only:
            print(f"Loading Cross-Encoder (--bi-ce-only): {ce_model_name} ...")
            ce_model = load_csn_cross_encoder(ce_model_name)
        elif bi_ollama_only:
            print("[--bi-ollama-only] Skipping Cross-Encoder load.")
        elif not skip_cloud and use_ce:
            print(f"Loading Cross-Encoder: {ce_model_name} ...")
            ce_model = load_csn_cross_encoder(ce_model_name)
        elif not skip_cloud and not use_ce:
            print(
                "Cross-Encoder is off (script has _CODE_SEARCH_USE_CE=False); "
                "LLM pool is the bi-encoder order truncated."
            )

        if not skip_cloud and not bi_ce_only:
            ok, omsg = await orchestrator.local_inference.health_check()
            if not ok:
                print(f"Ollama unavailable: {omsg}")
                raise SystemExit(1)
            li = orchestrator.local_inference
            print(
                f"[Ollama] connected {li.base_url.rstrip('/')}, model {li.model_name}"
            )

        force_cloud = bool(getattr(args, "force_cloud", False))
        if bi_ollama_only and force_cloud:
            print("Note: --force-cloud is ignored under --bi-ollama-only.")
        if (
            bool(getattr(args, "edge_score_mode", False))
            or bool(getattr(args, "cloud_score_mode", False))
        ) and (
            getattr(args, "override_max_promote_rank", None) is not None
            or bool(getattr(args, "edge_override_low_margin_only", False))
            or bool(getattr(args, "cloud_override_low_margin_only", False))
        ):
            raise SystemExit(
                "--edge-score-mode reranks the whole shortlist by score; the pick-depth guard "
                "(--override-max-promote-rank, --*-override-low-margin-only) applies to pick mode only"
            )
        _stay_margin_arg = getattr(args, "edge_stay_margin", None)
        if _stay_margin_arg is not None:
            if not bool(getattr(args, "edge_score_mode", False)):
                raise SystemExit(
                    "--edge-stay-margin needs --edge-score-mode (the edge must score every candidate)"
                )
            if force_cloud and not bi_ollama_only:
                raise SystemExit(
                    "--edge-stay-margin and --force-cloud contradict each other: the former skips the "
                    "cloud call for the queries the edge keeps, the latter forces it"
                )
            if getattr(args, "edge_stay_require_agree", False):
                _stay_note = "; --edge-stay-margin %g + top-1 must agree with the retriever" % float(
                    _stay_margin_arg
                )
            else:
                _stay_note = "; --edge-stay-margin %g" % float(_stay_margin_arg)
        _rm_stay_arg = getattr(args, "retriever_margin_stay", None)
        if _rm_stay_arg is not None:
            if force_cloud:
                raise SystemExit(
                    "--retriever-margin-stay and --force-cloud contradict each other: the "
                    "former skips the edge SLM and the cloud for confident retrievals"
                )
            if bi_ollama_only:
                raise SystemExit(
                    "--retriever-margin-stay is meaningless with --bi-ollama-only "
                    "(edge-only ablation: the short-circuit would remove the edge)"
                )
        profile = LANGUAGE_PROFILES[lang]
        pl: Dict[str, Any] = {
            "retrieve_k": retrieve_k,
            "llm_pool_k": llm_pool_k,
            "use_ce": use_ce,
            "ce_model": ce_model,
            "ce_max_code_chars": ce_max_code_chars,
            "ce_batch_size": ce_batch_size,
            "ollama_deep_max_tokens": ollama_deep_max_tokens,
            "ollama_deep_timeout": ollama_deep_timeout,
            "force_cloud": False if bi_ollama_only else force_cloud,
            "cloud_rescue_k": cloud_rescue_k,
            "cloud_rescue_refine": cloud_rescue_refine,
            "enable_cloud_rescue": (
                False
                if bi_ollama_only
                else (not bool(getattr(args, "no_cloud_rescue", False)))
            ),
            "lang_profile": profile,
            "bi_ce_only": bi_ce_only,
            "bi_ollama_only": bi_ollama_only,
            "skip_ollama": skip_ollama,
            "edge_score_mode": bool(getattr(args, "edge_score_mode", False)),
            "edge_stay_margin": getattr(args, "edge_stay_margin", None),
            "edge_stay_require_agree": bool(getattr(args, "edge_stay_require_agree", False)),
            "cloud_score_mode": bool(getattr(args, "cloud_score_mode", False)),
            "retriever_margin_stay": getattr(args, "retriever_margin_stay", None),
            "no_bi_encoder": no_bi_encoder,
            "score_margin_threshold": score_margin_threshold,
            "oracle_routing": oracle_routing,
            "override_max_promote_rank": getattr(args, "override_max_promote_rank", None),
            "edge_override_low_margin_only": bool(getattr(args, "edge_override_low_margin_only", False)),
            "cloud_override_low_margin_only": bool(getattr(args, "cloud_override_low_margin_only", False)),
        }
        if skip_cloud:
            print(
                f"Pipeline: bi-encoder retrieve_k={retrieve_k}, "
                f"eval Success@{args.top_k} on bi list only (--skip-cloud)"
            )
        elif bi_ce_only:
            print(
                f"Pipeline (--bi-ce-only): bi-encoder retrieve_k={retrieve_k}, "
                f"CE rerank pool={llm_pool_k}, eval Success@{args.top_k} uses CE pool rank; "
                f"no Ollama/cloud; no_edge_hit counts as failure"
            )
        elif bi_ollama_only:
            print(
                f"Pipeline (--bi-ollama-only): bi-encoder retrieve_k={retrieve_k}, "
                f"Ollama pool={llm_pool_k}, eval Success@{args.top_k} uses Ollama output rank; "
                f"no CE, no cloud calls; no_edge_hit counts as failure"
            )
        else:
            if skip_ollama:
                cloud_note = "; --skip-ollama (direct cloud)"
            elif force_cloud:
                cloud_note = "; --force-cloud"
            elif _stay_margin_arg is not None:
                cloud_note = _stay_note
            else:
                cloud_note = "; cloud on failure or needs_escalation"
            if getattr(args, "no_cloud_rescue", False) or not oracle_routing:
                rescue_txt = (
                    "no_edge_hit: GT-absent queries run the same stages as every other "
                    "query (deployable / always-cloud baseline); --oracle-routing adds "
                    "the upper-bound cloud rescue"
                )
            elif cloud_rescue_refine:
                rescue_txt = (
                    f"no_edge_hit -> cloud refine + bi-encoder top-{cloud_rescue_k} "
                    "(--oracle-routing)"
                )
            else:
                rescue_txt = (
                    f"no_edge_hit -> bi-encoder top-{cloud_rescue_k}, cloud pick "
                    "(--oracle-routing --no-cloud-rescue-refine)"
                )
            print(
                f"Pipeline: retrieve_k={retrieve_k} (= --top-k), "
                f"Success@{args.top_k}, "
                f"{'CE -> ' if use_ce else 'no CE -> '}"
                f"{'direct cloud' if skip_ollama else 'Ollama'}{cloud_note} "
                f"(pool={llm_pool_k}=min(config, retrieve_k)); "
                f"{rescue_txt}"
            )

        workers = max(1, int(getattr(args, "workers", 1)))
        indexed = list(enumerate(test_queries))
        partitions = _chunk_indexed_evenly(indexed, workers)
        # When using multiple partitions, serialize bi-encoder+CE (GPU) to avoid concurrent coroutines holding the model.
        search_lock: Optional[asyncio.Lock] = (
            asyncio.Lock() if len(partitions) > 1 else None
        )

        # Periodic checkpoint.  The final result file is written only after the last query,
        # so a long run that is interrupted (instance restart, storage blip) would lose
        # everything.  Finished records are rewritten to <results-dir>/partial_results_<lang>.jsonl
        # every --checkpoint-secs seconds (0 disables).  This is a copy for recovery only:
        # it takes no part in scoring and the final result file is unchanged.
        checkpoint_secs = float(getattr(args, "checkpoint_secs", 60.0) or 0.0)
        done_records: List[Dict[str, Any]] = []
        _ckpt = {"path": None, "t": time.perf_counter()}

        def _write_checkpoint(force: bool = False) -> None:
            if checkpoint_secs <= 0 or not done_records:
                return
            now = time.perf_counter()
            if not force and now - _ckpt["t"] < checkpoint_secs:
                return
            if _ckpt["path"] is None:
                try:
                    od = code_search_eval_results_dir(
                        config, getattr(args, "results_dir", None)
                    )
                except Exception as exc:  # never let the checkpoint stop the run
                    print(f"  checkpoint skipped (no results dir): {exc}")
                    return
                od.mkdir(parents=True, exist_ok=True)
                _ckpt["path"] = Path(od) / f"partial_results_{lang}.jsonl"
            tmp = Path(str(_ckpt["path"]) + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                for rec in sorted(done_records, key=lambda r: r["query_idx"]):
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            os.replace(tmp, _ckpt["path"])
            _ckpt["t"] = now

        async def _run_partition(
            part: List[Tuple[int, Dict[str, Any]]],
        ) -> List[Dict[str, Any]]:
            local: List[Dict[str, Any]] = []
            for i, query_item in part:
                res = await analyze_query(
                    query_item,
                    i,
                    config,
                    orchestrator,
                    pl,
                    query_max_length=args.query_max_len,
                    skip_cloud=skip_cloud,
                    search_lock=search_lock,
                )
                local.append(res)
                done_records.append(res)
                _write_checkpoint()
            return local

        with tqdm(total=len(test_queries), desc="Evaluating Code Search") as pbar:
            async def _run_partition_with_progress(
                part: List[Tuple[int, Dict[str, Any]]],
            ) -> List[Dict[str, Any]]:
                out = await _run_partition(part)
                pbar.update(len(out))
                return out

            nested = await asyncio.gather(
                *[_run_partition_with_progress(p) for p in partitions]
            )
        _write_checkpoint(force=True)
        results: List[Dict[str, Any]] = []
        for sub in nested:
            results.extend(sub)
        results.sort(key=lambda r: r["query_idx"])
        # Score the list the pipeline actually returns; stored per query for auditing.
        for _r in results:
            _r["final_rank"] = final_rank_for_metrics(
                _r, skip_cloud=skip_cloud, bi_ce_only=bi_ce_only
            )
            
        # Calculate metrics (Edge@K: is GT in the top K of retrieve_k bi-encoder results?)
        eval_k = int(args.top_k)
        edge_mrr = 0.0
        ce_mrr = 0.0
        ollama_mrr = 0.0
        cloud_mrr = 0.0
        edge_success_at_k = 0
        ce_success_at_k = 0
        ollama_success_at_k = 0
        cloud_success_at_k = 0
        edge_cloud_combined_mrr_sum = 0.0

        for r in results:
            if r["edge_hit"]:
                if r["edge_rank"] >= 0 and r["edge_rank"] < eval_k:
                    edge_success_at_k += 1
                edge_mrr += 1.0 / (r["edge_rank"] + 1)

            if r.get("ce_rank", -1) >= 0:
                if 0 <= r["ce_rank"] < eval_k:
                    ce_success_at_k += 1
                ce_mrr += 1.0 / (r["ce_rank"] + 1)

            if not skip_cloud and not bi_ce_only:
                orank = r.get("ollama_rank", -1)
                if orank >= 0 and orank < eval_k:
                    ollama_success_at_k += 1
                if orank >= 0:
                    ollama_mrr += 1.0 / (orank + 1)

                crank = r.get("cloud_rank", -1)
                if crank >= 0 and crank < eval_k:
                    cloud_success_at_k += 1
                if crank >= 0:
                    cloud_mrr += 1.0 / (crank + 1)

            # Edge–cloud combined MRR: GT rank in the list the pipeline returns
            fr = final_rank_for_metrics(
                r, skip_cloud=skip_cloud, bi_ce_only=bi_ce_only
            )
            if fr == 0:
                edge_cloud_combined_mrr_sum += 1.0
            elif fr > 0:
                edge_cloud_combined_mrr_sum += 1.0 / (fr + 1)

        n = len(results)
        edge_cloud_combined_success_at_k = sum(
            1
            for r in results
            if 0
            <= final_rank_for_metrics(
                r, skip_cloud=skip_cloud, bi_ce_only=bi_ce_only
            )
            < eval_k
        )
        if n > 0:
            edge_mrr /= n
            ce_mrr /= n
            ollama_mrr /= n
            cloud_mrr /= n
        edge_cloud_combined_mrr = (
            edge_cloud_combined_mrr_sum / n if n else 0.0
        )

        def _pct(a: int, d: int) -> str:
            return f"{a / d * 100:.2f}%" if d else "n/a"

        print("\n=== Code Search Evaluation Results ===")
        print(f"Total Queries: {n}")
        print(
            f"Edge Success@{eval_k} (within first {eval_k} of {retrieve_k} bi-encoder): "
            f"{edge_success_at_k}/{n} ({_pct(edge_success_at_k, n)})"
        )
        print(f"Edge MRR (over {retrieve_k}): {edge_mrr:.4f}")
        if not skip_cloud:
            if use_ce:
                print(
                    f"CE Success@{eval_k} (in pool {llm_pool_k}): "
                    f"{ce_success_at_k}/{n} ({_pct(ce_success_at_k, n)})"
                )
                print(f"CE MRR: {ce_mrr:.4f}")
            if not bi_ce_only:
                print(
                    f"Ollama Success@{eval_k}: {ollama_success_at_k}/{n} ({_pct(ollama_success_at_k, n)})"
                )
                print(f"Ollama MRR: {ollama_mrr:.4f}")
            if not bi_ce_only and not bi_ollama_only:
                print(
                    f"Cloud Success@{eval_k}: {cloud_success_at_k}/{n} ({_pct(cloud_success_at_k, n)})"
                )
                print(f"Cloud MRR: {cloud_mrr:.4f}")

        cfr_counter: Counter[str] = Counter(
            str(r.get("cloud_fallback_reason", "none")) for r in results
        )
        ollama_ok_rate = (
            sum(1 for r in results if r.get("ollama_ok")) / n if n else 0.0
        )
        cloud_call_rate = (
            sum(1 for r in results if r.get("cloud_parsed")) / n if n else 0.0
        )
        # Picks that parsed but are not the ground truth.  These *do* lower MRR: the
        # Picks that parsed but are not the ground truth.  These can lower MRR: the picked
        # candidate becomes top-1, and the GT drops one slot whenever it was ranked after
        # the pick (a pick ranked before the GT leaves the GT position unchanged).
        cloud_wrong_pick_count = sum(
            1 for r in results if r.get("cloud_parsed") and int(r.get("cloud_rank", -1)) > 0
        )
        ollama_wrong_pick_count = sum(
            1 for r in results if r.get("ollama_parsed") and int(r.get("ollama_rank", -1)) > 0
        )
        # Override guard: applied = the pick became top-1; vetoed = usable pick discarded, order kept.
        edge_override_applied_count = sum(1 for r in results if r.get("ollama_override_applied"))
        edge_override_vetoed_count = sum(1 for r in results if r.get("ollama_override_applied") is False)
        cloud_override_applied_count = sum(1 for r in results if r.get("cloud_override_applied"))
        cloud_override_vetoed_count = sum(1 for r in results if r.get("cloud_override_applied") is False)
        # GT absent from the shortlist: these queries still went through every stage.
        gt_absent_count = sum(1 for r in results if not r.get("edge_hit"))
        # Cloud call rate: cloud API was actually invoked (incl. parse errors or API errors, excluding budget block)
        _CLOUD_API_INVOKED = frozenset(
            {
                "cloud_success_after_fallback",
                "cloud_invalid_parse",
                "cloud_api_error",
                "cloud_success_no_edge_rescue",
                "no_edge_rescue_cloud_invalid_parse",
                "no_edge_rescue_cloud_api_error",
                "cloud_success_low_margin",
                "cloud_invalid_parse_low_margin",
                "cloud_api_error_low_margin",
            }
        )
        cloud_invocation_count = sum(
            1
            for r in results
            if str(r.get("cloud_fallback_reason", "")) in _CLOUD_API_INVOKED
        )
        cloud_invocation_rate = cloud_invocation_count / n if n else 0.0
        if not skip_cloud and not bi_ce_only:
            print(f"Ollama OK rate (no cloud needed): {ollama_ok_rate*100:.2f}%")
            if not bi_ollama_only:
                # "parsed" only means a usable index came back; correctness is in the MRR.
                print(f"Cloud parse rate (usable index, not correctness): {cloud_call_rate*100:.2f}%")
            print(f"Cloud wrong picks (parsed but not GT): {cloud_wrong_pick_count}/{n}")
            print(f"Ollama wrong picks (parsed but not GT): {ollama_wrong_pick_count}/{n}")
            print(
                f"Override guard: edge applied {edge_override_applied_count} / vetoed {edge_override_vetoed_count}; "
                f"cloud applied {cloud_override_applied_count} / vetoed {cloud_override_vetoed_count}"
            )
            print(f"GT-absent queries (scored 0, all stages still run): {gt_absent_count}/{n}")
            print("cloud_fallback_reason breakdown:", dict(cfr_counter))

        print("\n--- Edge–cloud combined summary ---")
        print(
            f"Edge Success@{eval_k} (GT in top {eval_k} of {retrieve_k} bi-encoder results): "
            f"{edge_success_at_k}/{n} ({_pct(edge_success_at_k, n)})"
        )
        _final_label = (
            "bi-encoder only"
            if skip_cloud
            else (
                "bi-encoder+CE (--bi-ce-only)"
                if bi_ce_only
                else ("bi-encoder+Ollama (--bi-ollama-only)" if bi_ollama_only else "full pipeline")
            )
        )
        _decision_txt = (
            "CE pool rank"
            if bi_ce_only
            else ("Ollama output rank" if bi_ollama_only else "cloud > Ollama")
        )
        _success_note = (
            "same as CE pool rank"
            if bi_ce_only
            else (
                "same as Ollama rank (no cloud)"
                if bi_ollama_only
                else "final rank matches MRR: cloud > Ollama > edge"
            )
        )
        print(
            f"Edge–cloud combined MRR (final decision: {_decision_txt}; "
            f"{_final_label}, denominator = total queries n): "
            f"{edge_cloud_combined_mrr:.4f}"
        )
        print(
            f"Edge–cloud combined Success@{eval_k} ({_success_note}; "
            f"0<=rank<{eval_k} counts as success; retrieve_k={retrieve_k}): "
            f"{edge_cloud_combined_success_at_k}/{n} "
            f"({_pct(edge_cloud_combined_success_at_k, n)})"
        )
        if skip_cloud:
            print("Cloud API invocation rate: 0/{} (0.00%) [--skip-cloud]".format(n))
        elif bi_ce_only:
            print("Cloud API invocation rate: 0/{} (0.00%) [--bi-ce-only]".format(n))
        elif bi_ollama_only:
            print("Cloud API invocation rate: 0/{} (0.00%) [--bi-ollama-only]".format(n))
        else:
            print(
                f"Cloud API invocation rate: {cloud_invocation_count}/{n} "
                f"({cloud_invocation_rate*100:.2f}%)"
            )

        leak_n = int(getattr(args, "leakage_debug_samples", 0) or 0)
        if leak_n > 0:
            await _print_leakage_debug_samples_on_edge_rr0(
                orchestrator,
                test_queries,
                results,
                max_samples=leak_n,
                retrieve_k=retrieve_k,
                query_max_len=int(args.query_max_len),
            )

        # Save results
        metrics_out: Dict[str, Any] = {
            "language": lang,
            "embed_model": embed_model_tag,
            "pretrained_base_only": bool(
                getattr(args, "pretrained_base_only", False)
            ),
            "strip_python_code_docstrings_index": strip_py_idx,
            "total_queries": n,
            "retrieve_k": retrieve_k,
            "eval_top_k": eval_k,
            "llm_pool_k": llm_pool_k,
            "bi_ce_only": bi_ce_only,
            "bi_ollama_only": bi_ollama_only,
            "skip_ollama": skip_ollama,
            "edge_score_mode": bool(getattr(args, "edge_score_mode", False)),
            "edge_stay_margin": getattr(args, "edge_stay_margin", None),
            "edge_stay_require_agree": bool(getattr(args, "edge_stay_require_agree", False)),
            "cloud_score_mode": bool(getattr(args, "cloud_score_mode", False)),
            "retriever_margin_stay": getattr(args, "retriever_margin_stay", None),
            "no_bi_encoder": no_bi_encoder,
            "edge_success_at_k": edge_success_at_k,
            "edge_mrr": edge_mrr,
            "edge_cloud_combined_mrr": edge_cloud_combined_mrr,
            "edge_cloud_combined_success_at_k": edge_cloud_combined_success_at_k,
            "ollama_ok_rate": ollama_ok_rate,
            "cloud_call_rate": cloud_call_rate,
            "cloud_wrong_pick_count": cloud_wrong_pick_count,
            "ollama_wrong_pick_count": ollama_wrong_pick_count,
            "edge_override_applied_count": edge_override_applied_count,
            "edge_override_vetoed_count": edge_override_vetoed_count,
            "cloud_override_applied_count": cloud_override_applied_count,
            "cloud_override_vetoed_count": cloud_override_vetoed_count,
            "gt_absent_query_count": gt_absent_count,
            "cloud_invocation_count": cloud_invocation_count,
            "cloud_invocation_rate": cloud_invocation_rate,
            "cloud_fallback_breakdown": dict(cfr_counter),
        }
        # cloud cost estimate from budget_controller
        try:
            _bs = await orchestrator.get_budget_status()
            metrics_out["cloud_estimated_cost_cny_total"] = round(_bs.used_budget, 6)
            metrics_out["cloud_estimated_cost_cny_per_query"] = (
                round(_bs.used_budget / n, 6) if n else 0.0
            )
        except Exception:
            pass

        # latency aggregates
        latency_metrics = _aggregate_latency_metrics(results)
        metrics_out.update(latency_metrics)
        print("\n--- Latency (ms) ---")
        for stage_key, label in [
            ("bi_encoder_latency", "Bi-encoder"),
            ("ollama_latency", "Ollama/SLM"),
            ("cloud_latency", "Cloud"),
            ("e2e_latency", "End-to-end"),
        ]:
            s = latency_metrics.get(stage_key, {})
            print(
                f"{label}: n={s.get('count', 0)}, "
                f"mean={s.get('mean_ms', 0):.1f}, "
                f"P50={s.get('p50_ms', 0):.1f}, "
                f"P95={s.get('p95_ms', 0):.1f}"
            )

        if eval_k == 1:
            metrics_out["success_at_1"] = edge_success_at_k
            if not skip_cloud and not bi_ce_only:
                metrics_out["ollama_success_at_1"] = ollama_success_at_k
        if not skip_cloud:
            metrics_out.update(
                {
                    "ce_success_at_k": ce_success_at_k,
                    "ce_mrr": ce_mrr,
                    "ollama_success_at_k": ollama_success_at_k,
                    "ollama_mrr": ollama_mrr,
                    "cloud_success_at_k": cloud_success_at_k,
                    "cloud_mrr": cloud_mrr,
                }
            )
        out_dir = code_search_eval_results_dir(
            config, getattr(args, "results_dir", None)
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        results_path = _next_results_code_search_path(out_dir, lang)
        metrics_out["results_path"] = str(results_path.resolve())
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump({"metrics": metrics_out, "details": results}, f, indent=2)
        print(f"\n结果已写入: {results_path.resolve()}")
            
    finally:
        await orchestrator.shutdown()

def _load_config_with_env(config_path: str = "config/settings.yaml") -> dict:
    """Same as main.load_config: load YAML and expand ${ENV} placeholders in cloud.*.api_key."""
    import os

    import yaml
    from dotenv import load_dotenv

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    load_dotenv()
    cloud = config.get("cloud")
    if isinstance(cloud, dict):
        for provider in cloud:
            prov = cloud[provider]
            if not isinstance(prov, dict):
                continue
            api_key = prov.get("api_key", "")
            if isinstance(api_key, str) and api_key.startswith("${") and api_key.endswith("}"):
                env_var = api_key[2:-1]
                prov["api_key"] = os.getenv(env_var, "")
    return config


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Code Search (non-Java, GraphCodeBERT clean paths)"
    )
    parser.add_argument(
        "--language",
        type=str,
        required=True,
        choices=sorted(NON_JAVA_LANG_IDS),
        help="Language subfolder: CodeSearchNet_clean_Dataset/<language>/",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=0,
        help="Number of test queries to eval; <=0 means full test.jsonl (default 0 = all)",
    )
    parser.add_argument(
        "--index-size",
        type=int,
        default=0,
        help="Max index pool size; <=0 means all (default: full codebase.jsonl, else full test.jsonl if missing)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="K for Success@K: bi-encoder retrieve_k, Ollama/cloud pool, and all Success metrics (default 10, matches config code_search)",
    )
    parser.add_argument(
        "--llm-pool-k",
        type=int,
        default=None,
        help="Ollama/cloud candidate pool cap (actual pool = min(this, retrieve_k), retrieve_k = --top-k)",
    )
    parser.add_argument(
        "--allow-pool-k-mismatch",
        action="store_true",
        help="Let the LLM see fewer candidates than --top-k (small-pool ablation only; "
        "such runs are not comparable with full-pool runs)",
    )
    parser.add_argument(
        "--bi-ollama-only",
        action="store_true",
        dest="bi_ollama_only",
        help="Bi-encoder + Ollama only: no CE, no cloud (not even after Ollama failure); "
        "mutually exclusive with --skip-cloud / --bi-ce-only / --use-ce; "
        "sets llm_pool_k = --top-k so the Ollama pool matches bi-encoder Top-K",
    )
    parser.add_argument(
        "--bi-ce-only",
        action="store_true",
        dest="bi_ce_only",
        help="Bi-encoder + CE only: final metrics use CE pool rank, no Ollama/cloud; "
        "mutually exclusive with --skip-cloud; sets llm_pool_k = --top-k to align CE with bi-encoder Top-K (--use-ce optional)",
    )
    parser.add_argument(
        "--use-ce",
        action="store_true",
        help="Rerank bi-encoder Top-K with Cross-Encoder before Ollama/cloud (for bi-encoder only use --skip-cloud, not this)",
    )
    parser.add_argument(
        "--no-ce",
        action="store_true",
        help="(Reserved placeholder; CE off by default unless --use-ce)",
    )
    parser.add_argument(
        "--ce-model",
        type=str,
        default=None,
        help="Override Cross-Encoder model name from config",
    )
    parser.add_argument(
        "--edge-score-mode",
        action="store_true",
        dest="edge_score_mode",
        help="Edge SLM scores every candidate 1-10 and the shortlist is reranked by score, highest "
        "first (ties keep the retrieval order); scores and the top-1/top-2 margin are logged per query",
    )
    parser.add_argument(
        "--edge-stay-margin",
        type=float,
        default=None,
        dest="edge_stay_margin",
        help="Edge-first routing on top of --edge-score-mode: the edge keeps the query (no cloud "
        "call) when its top-1 minus top-2 score margin is at least this value; every other query "
        "goes to the cloud. Default: off (legacy routing)",
    )
    parser.add_argument(
        "--edge-stay-require-agree",
        action="store_true",
        dest="edge_stay_require_agree",
        help="With --edge-stay-margin: also require the edge top-1 to be the retriever top-1",
    )
    parser.add_argument(
        "--cloud-score-mode",
        action="store_true",
        dest="cloud_score_mode",
        help="The cloud LLM scores every candidate 1-10 and the shortlist is reranked by "
        "cloud score, highest first (ties keep the retrieval order); the legacy pick-one "
        "cloud prompt is replaced by the same listwise scoring prompt as --edge-score-mode",
    )
    parser.add_argument(
        "--retriever-margin-stay",
        type=float,
        default=None,
        dest="retriever_margin_stay",
        help="Retrieval-confidence short-circuit: when the retriever top-1 minus top-K "
        "similarity margin is at least this value, the query never reaches the edge SLM or "
        "the cloud (the retrieval list is returned unchanged)",
    )
    parser.add_argument(
        "--checkpoint-secs",
        type=float,
        default=60.0,
        help="Rewrite finished per-query records to partial_results_<lang>.jsonl every N seconds "
        "(recovery copy only; 0 disables)",
    )
    parser.add_argument("--encode-len", type=int, default=512, help="Code embedding max length")
    parser.add_argument("--query-max-len", type=int, default=512, help="Query encoding max length")
    parser.add_argument(
        "--skip-cloud",
        action="store_true",
        help="Bi-encoder retrieval only, no cloud rerank",
    )
    parser.add_argument(
        "--force-cloud",
        action="store_true",
        help=(
            "After edge_hit and Ollama, always call cloud rerank (higher cloud share; "
            "vs default 'skip cloud when Ollama succeeds'; for cost/ablation studies"
        ),
    )
    parser.add_argument(
        "--cloud-rescue-k",
        type=int,
        default=None,
        help=(
            "On no_edge_hit: bi-encoder similarity top-K pool, cloud reranks on that set "
            "(default K from config code_search.cloud_rescue_k, else 50)"
        ),
    )
    parser.add_argument(
        "--no-cloud-rescue",
        action="store_true",
        help="On no_edge_hit, skip bi-encoder pool + cloud rescue (record failure only; for ablation)",
    )
    parser.add_argument(
        "--no-cloud-rescue-refine",
        action="store_true",
        help=(
            "no_edge_hit rescue: skip cloud query refinement; use original query for bi-encoder top-K, "
            "cloud only picks in pool (saves one cloud call; refine on by default, see config code_search.cloud_rescue_refine)"
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of parallel partitions: samples split evenly, partitions run concurrently, "
        "in-order within partition (asyncio in one loop; avoids threads vs shared Orchestrator)",
    )
    parser.add_argument(
        "--leakage-debug-samples",
        type=int,
        default=0,
        help=(
            "After eval, re-run bi-encoder for the first N queries with edge_rank==0, print nl_query and top-1 code; "
            "self-check docstring overlap and code-indexing vs query. Default 0 disables."
        ),
    )
    parser.add_argument(
        "--pretrained-base-only",
        action="store_true",
        help=(
            "Load only HuggingFace base for bi-encoder (clone_detection.unixcoder.fallback_pretrained, "
            "default microsoft/unixcoder-base), no local CSN fine-tune; compare to fine-tuned weights."
        ),
    )
    parser.add_argument(
        "--skip-ollama",
        action="store_true",
        help="Ablation: skip the Ollama stage; go to cloud routing directly after CE shortlist",
    )
    parser.add_argument(
        "--no-bi-encoder",
        action="store_true",
        help="Ablation: replace the bi-encoder shortlist with a random pool (no edge retrieval)",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help=(
            "评测 JSON 输出目录（默认：/root/autodl-fs/code_search_eval，"
            "或 config code_search_eval.results_output）"
        ),
    )
    parser.add_argument(
        "--score-margin-threshold",
        type=float,
        default=None,
        help="Cloud if shortlist top1-topK score margin is below this (default: config)",
    )
    parser.add_argument(
        "--override-max-promote-rank",
        type=int,
        default=None,
        help="GT-free override guard: an edge/cloud pick becomes top-1 only if its index in the pool "
             "is <= this value (0 = never replace the incumbent); a deeper pick is discarded and the order "
             "is kept. Default: no limit (legacy behaviour).",
    )
    parser.add_argument(
        "--edge-override-low-margin-only",
        action="store_true",
        help="GT-free override guard: the edge SLM pick replaces the incumbent only when the retrieval "
             "score margin is below --score-margin-threshold; otherwise the order is kept.",
    )
    parser.add_argument(
        "--cloud-override-low-margin-only",
        action="store_true",
        help="GT-free override guard: same rule for the cloud pick.",
    )
    parser.add_argument(
        "--ollama-model",
        type=str,
        default=None,
        help="Edge SLM name in Ollama (default: config ollama.model_name). "
             "settings.yaml is not modified; the name is recorded in the launch command.",
    )
    parser.add_argument(
        "--oracle-routing",
        action="store_true",
        help="Allow GT-miss cloud rescue (oracle upper bound; off for main runs)",
    )
    args = parser.parse_args()

    config = _load_config_with_env("config/settings.yaml")
    _edge_model = getattr(args, "ollama_model", None)
    if _edge_model:
        # Edge SLM named on the command line; config/settings.yaml is left untouched.
        config.setdefault("ollama", {})["model_name"] = str(_edge_model)
    asyncio.run(run_evaluation(args, config))

if __name__ == "__main__":
    main()
