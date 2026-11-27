"""Ground-truth (GT) integrity helpers for the CodeSearchNet evaluation scripts.

Rule enforced here and audited by ``scripts/check_gt_leak.py``:

* On the deployable evaluation path the ground truth may be read *only* to score
  the final ranked list. It must never decide which stages run.
* Every reported rank is the GT position in the list the pipeline actually
  returns: the candidate an LLM picks is moved to the top and everything else
  shifts down by one. A wrong pick therefore *can* lower MRR.

The functions in this module are pure (no I/O, no models), so they are unit-tested
without a GPU.
"""

from __future__ import annotations

import ast
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# 1. Scoring
# ---------------------------------------------------------------------------
def gt_rank_after_pick(gt_rank_in_pool: int, best_idx: Optional[int], pool_len: int) -> int:
    """0-based GT position in the final list after ``best_idx`` is moved to the top.

    Final list = [pool[best_idx]] + the other candidates in their original order.
    Every candidate that was ranked *after* the pick moves one slot down; candidates
    ranked before it keep their position.

    * GT not in the pool, or no valid pick  -> the order is unchanged (``-1`` = GT absent,
      reciprocal rank 0).  The pipeline still ran; this function only scores it.
    * pick == GT                             -> ``0``
    * pick ranked *after* the GT             -> GT is pushed down by exactly one slot
    * pick ranked *before* the GT            -> GT keeps its position (the top-1 is
      still wrong, which costs Recall@1 and reciprocal rank 1)
    """
    if gt_rank_in_pool is None or gt_rank_in_pool < 0 or gt_rank_in_pool >= pool_len:
        return -1
    if best_idx is None or not (0 <= best_idx < pool_len):
        return int(gt_rank_in_pool)
    if int(best_idx) == int(gt_rank_in_pool):
        return 0
    if best_idx > gt_rank_in_pool:
        return int(gt_rank_in_pool) + 1
    return int(gt_rank_in_pool)


def gt_rank_under_score_sort(scores, gt_rank_in_pool, pool_len):
    """GT rank (0-based) in the listwise rerank the edge returns in score mode.

    The shortlist is sorted by score, highest first, ties keeping the retrieval
    order.  ``gt_rank_in_pool`` is the GT's position in the shortlist (-1 if absent).
    """
    if scores is None or len(scores) != int(pool_len):
        raise ValueError("scores must cover the whole shortlist")
    if gt_rank_in_pool is None or not (0 <= int(gt_rank_in_pool) < int(pool_len)):
        return -1
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return order.index(int(gt_rank_in_pool))


def final_rank_for_metrics(r: Dict[str, Any], *, skip_cloud: bool, bi_ce_only: bool = False) -> int:
    """GT rank in the list the pipeline actually returns (0-based, ``-1`` = not returned).

    Order of authority matches deployment: if the cloud stage was invoked and
    returned a usable pick, that pick is the final top-1; otherwise the edge
    (local) SLM pick; otherwise the retriever order is returned unchanged.
    """
    if skip_cloud:
        return int(r.get("edge_rank", -1)) if r.get("edge_hit") else -1
    if bi_ce_only:
        return int(r.get("ce_rank", -1))
    if r.get("cloud_parsed") and int(r.get("cloud_rank", -1)) >= 0:
        return int(r["cloud_rank"])
    if r.get("ollama_parsed") and int(r.get("ollama_rank", -1)) >= 0:
        return int(r["ollama_rank"])
    return int(r.get("ce_rank", -1))


# ---------------------------------------------------------------------------
# 2. Run-configuration guards
# ---------------------------------------------------------------------------
def check_pool_k(retrieve_k: int, llm_pool_k: int, *, allow_mismatch: bool = False) -> None:
    """Refuse an LLM pool smaller than the retrieved shortlist unless explicitly allowed.

    A reranker that only sees ``llm_pool_k`` of the ``retrieve_k`` retrieved
    candidates is a different system (different prompt, different cost) and must
    not be compared against one that sees all of them.
    """
    if allow_mismatch or int(llm_pool_k) == int(retrieve_k):
        return
    raise ValueError(
        f"llm_pool_k ({llm_pool_k}) != retrieve_k ({retrieve_k}): the LLM would see only part "
        "of the shortlist. Pass --llm-pool-k equal to --top-k, or --allow-pool-k-mismatch "
        "for a deliberately smaller-pool ablation."
    )


def retrieval_only_reason(edge_rank: int) -> str:
    """Reason label for retrieval-only runs.  Labels the record only; no stage depends on it."""
    return "no_edge_hit" if edge_rank < 0 else "skip_cloud"


# ---------------------------------------------------------------------------
# 3. Static audit: GT must not drive control flow or reach non-scoring code
# ---------------------------------------------------------------------------
# Names that *are* the ground truth.
GT_NAMES = frozenset({"ground_truth_url", "gt_in_pool", "gt_rank_in_pool", "_ground_truth_index"})
# Variables derived from the ground truth.
RANK_NAMES = frozenset({"edge_hit", "edge_rank", "ce_rank", "ollama_rank", "cloud_rank"})
# Functions allowed to branch on GT-derived values: the GT scorer itself, plus the
# oracle rescue path, which is reachable only behind an explicit non-deployable flag
# (--oracle-routing).
GT_CONDITION_ALLOWED = frozenset({"_ground_truth_index", "_no_edge_cloud_rescue"})
# Calls that may receive the ground truth (scoring helpers and the oracle rescue path).
GT_CALL_TARGETS = frozenset(
    {"_ground_truth_index", "gt_rank_after_pick", "_no_edge_cloud_rescue", "build_random_corpus_pool"}
)
# A condition on a GT-derived value may carry this marker *only* if it sits inside an
# ``if`` whose guard mentions ``oracle_routing``.  Anything else is still a finding.
DECLARED_MARKER = "gt-audit: allow oracle-only"
ORACLE_GUARD = "oracle_routing"


def _callee_name(func: ast.AST) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _derived_names(fn: ast.AST) -> set:
    """GT names, rank names, and simple aliases of them assigned inside ``fn``."""
    derived = set(GT_NAMES) | set(RANK_NAMES)
    changed = True
    while changed:
        changed = False
        for node in ast.walk(fn):
            if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
                continue
            used = {n.id for n in ast.walk(node.value) if isinstance(n, ast.Name)}
            if not (used & derived):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name) and t.id not in derived:
                    derived.add(t.id)
                    changed = True
    return derived


def _condition_tests(fn: ast.AST):
    """Yield ``(node, test)`` for every conditional expression inside ``fn``."""
    for node in ast.walk(fn):
        if isinstance(node, (ast.If, ast.While, ast.IfExp)):
            yield node, node.test
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for gen in node.generators:
                for cond in gen.ifs:
                    yield node, cond
        elif isinstance(node, ast.Assert):
            yield node, node.test


def audit_source(src: str, filename: str = "<eval>", declared: Optional[List[str]] = None) -> List[str]:
    """Return a list of GT-leak findings for one evaluation script (empty = clean).

    A finding is any place where a GT-derived value

    * is used in a condition (``if`` / ``while`` / ternary / comprehension filter /
      ``assert``) inside a function that is not on ``GT_CONDITION_ALLOWED``, or
    * is passed as a direct argument to a call that is not on ``GT_CALL_TARGETS``.

    ``declared`` (optional list) receives the oracle-only branches that carry
    ``DECLARED_MARKER`` and sit under an ``oracle_routing`` guard.
    """
    tree = ast.parse(src, filename)
    lines = src.splitlines()
    findings: List[str] = []
    _declared: List[str] = []

    def report(node: ast.AST, msg: str) -> None:
        findings.append(f"{filename}:{getattr(node, 'lineno', '?')}: {msg}")

    def has_marker(node: ast.AST) -> bool:
        ln = getattr(node, "lineno", 0)
        return any(DECLARED_MARKER in lines[i] for i in (ln - 1, ln - 2) if 0 <= i < len(lines))

    def under_oracle_guard(node: ast.AST) -> bool:
        """True if some enclosing ``if`` of ``node`` has ``oracle_routing`` in its guard."""
        for outer in ast.walk(tree):
            if not isinstance(outer, ast.If):
                continue
            if outer is node or outer.test is node:
                continue
            if not (outer.lineno <= getattr(node, "lineno", -1) <= outer.end_lineno):
                continue
            seg = ast.get_source_segment(src, outer.test) or ""
            if ORACLE_GUARD in seg:
                return True
        return False

    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if fn.name in GT_CONDITION_ALLOWED:
            continue
        derived = _derived_names(fn)
        for node, test in _condition_tests(fn):
            hit = sorted({n.id for n in ast.walk(test) if isinstance(n, ast.Name)} & derived)
            if not hit:
                continue
            if has_marker(node) and under_oracle_guard(node):
                _declared.append(f"{filename}:{getattr(node, 'lineno', '?')}: oracle-only branch ({', '.join(hit)})")
                continue
            if has_marker(node):
                report(node, f"`{DECLARED_MARKER}` marker used outside an {ORACLE_GUARD} guard in `{fn.name}`")
                continue
            report(node, f"GT-derived {hit} used as a condition in `{fn.name}`")
        for node in ast.walk(fn):
            if not isinstance(node, ast.Call):
                continue
            if _callee_name(node.func) in GT_CALL_TARGETS:
                continue
            args = list(node.args) + [kw.value for kw in node.keywords]
            hit = sorted({a.id for a in args if isinstance(a, ast.Name)} & set(GT_NAMES))
            if hit:
                report(node, f"ground truth {hit} passed to `{_callee_name(node.func)}` in `{fn.name}`")
    if declared is not None:
        declared.extend(_declared)
    return findings


def audit_file(path, declared=None) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return audit_source(f.read(), str(path), declared)

# ---------------------------------------------------------------------------
# 3. GT-free override guard (the reranker may not rewrite the head of the list at will)
# ---------------------------------------------------------------------------
def override_allowed(
    pick_idx: Optional[int],
    *,
    pool_len: Optional[int] = None,
    max_promote_rank: Optional[int] = None,
    low_margin_only: bool = False,
    low_margin: bool = True,
) -> Tuple[bool, int, str]:
    """Decide whether an LLM pick may replace the incumbent top-1.  Returns ``(applied, pick_idx, reason)``.

    A pick that is *vetoed* leaves the candidate order exactly as the retriever /
    cross-encoder produced it.  The guard is deliberately weak: it can only say
    "no".  It never chooses a candidate and never reads the ground truth; its
    inputs are what a deployed system has at decision time:

    * ``pick_idx``           the index the LLM picked in the current pool order;
    * ``max_promote_rank``   depth cap ``m``: a pick from index ``> m`` is discarded
                             (``m = 0`` -> the incumbent is never replaced);
    * ``low_margin_only``    replace the incumbent only when the retriever itself is
                             unsure (``low_margin`` = its top-1/top-K score margin is
                             below the configured threshold);
    * ``low_margin``         that margin flag, computed without GT.

    Defaults reproduce the legacy behaviour (every valid pick is applied).
    """
    if pick_idx is None or int(pick_idx) < 0 or (pool_len is not None and int(pick_idx) >= int(pool_len)):
        return False, -1, "no_pick"
    if max_promote_rank is not None:
        m = int(max_promote_rank)
        if m < 0:
            raise ValueError(f"max_promote_rank must be >= 0, got {m}")
        if int(pick_idx) > m:
            return False, int(pick_idx), "promote_depth"
    if low_margin_only and not low_margin:
        return False, int(pick_idx), "high_margin"
    return True, int(pick_idx), "applied"


def override_rank(
    gt_rank_in_pool: int,
    pick_idx: Optional[int],
    pool_len: int,
    *,
    max_promote_rank: Optional[int] = None,
    low_margin_only: bool = False,
    low_margin: bool = True,
) -> Tuple[int, bool, str]:
    """``gt_rank_after_pick`` behind the GT-free guard.

    Returns ``(rank_after, applied, reason)``.  The guard decision is made
    from ``pick_idx`` alone (see ``override_allowed``); the ground truth is read
    only afterwards, to score the list the pipeline actually returns.  When the
    pick is vetoed the list is unchanged and so is the GT position.
    """
    applied, pick, reason = override_allowed(
        pick_idx,
        pool_len=pool_len,
        max_promote_rank=max_promote_rank,
        low_margin_only=low_margin_only,
        low_margin=low_margin,
    )
    rank = gt_rank_after_pick(gt_rank_in_pool, pick if applied else None, pool_len)
    return rank, applied, reason
