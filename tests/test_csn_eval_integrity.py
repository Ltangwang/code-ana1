"""Ground-truth integrity tests for the CodeSearchNet evaluation scripts.

No models, no GPU, no network: the real ``analyze_query`` is driven by fake
retriever / edge-SLM / cloud objects, so the whole file runs on a CPU-only
machine in about a second.

What is checked (for both ``evaluate_code_search.py`` and the non-Java variant):

* a wrong LLM pick *lowers* the score (GT drops one slot) instead of being ignored;
* a query whose GT is not retrieved still goes through the same stages as any other
  query, including the always-cloud baseline;
* a cloud pick that parses but is wrong is scored as wrong, and unusable cloud
  output is still charged;
* the oracle rescue runs only under ``--oracle-routing``;
* the static GT-leak audit is clean and really catches the old patterns.
"""

import asyncio
import importlib
import importlib.util
import random
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPO_SCRIPTS = ROOT / "scripts"
REPO_SHARED = ROOT / "shared"
EVAL_SCRIPTS = ["evaluate_code_search.py", "evaluate_code_search_non_java.py"]


def _load_integrity():
    """Load scripts/csn_eval_integrity.py by path (works without a ``scripts`` package)."""
    if "csn_eval_integrity" in sys.modules:
        return sys.modules["csn_eval_integrity"]
    spec = importlib.util.spec_from_file_location(
        "csn_eval_integrity", REPO_SCRIPTS / "csn_eval_integrity.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["csn_eval_integrity"] = mod
    spec.loader.exec_module(mod)
    return mod


ig = _load_integrity()

_REAL_FILES = {
    "scripts/csn_eval_integrity.py": REPO_SCRIPTS / "csn_eval_integrity.py",
    "shared/code_search_lang_profiles.py": REPO_SHARED / "code_search_lang_profiles.py",
}
_ANY = (
    "def _any(*args, **kwargs):\n"
    "    return None\n\n\n"
    "def __getattr__(name):\n"
    "    return _any\n"
)
_STUBS = {
    "scripts/__init__.py": "",
    "core/__init__.py": "",
    "core/orchestrator.py": (
        "class Orchestrator:\n"
        "    def __init__(self, config=None):\n"
        "        self.config = config\n"
        "\n"
        "    async def initialize(self):\n"
        "        return None\n"
    ),
    "shared/__init__.py": "",
    "shared/autodl_env.py": "def apply_autodl_data_disk_env():\n    return None\n",
    "shared/csn_paths.py": _ANY,
    "shared/csn_data.py": _ANY,
    "shared/prompts.py": (
        "def estimate_cost(prompt, expected_response_tokens, model='fake-cloud-model'):\n"
        "    return 0.001 + 0.0001 * (1 + len(prompt) // 1000) + 0.00001 * expected_response_tokens\n"
    ),
    "scripts/csn_data.py": _ANY,
    "scripts/csn_retriever.py": "class CSNRetriever:\n    pass\n",
    "scripts/csn_ce_rerank.py": _ANY,
    "tqdm.py": (
        "class tqdm:\n"
        "    def __init__(self, *args, **kwargs):\n"
        "        pass\n"
        "    def __enter__(self):\n"
        "        return self\n"
        "    def __exit__(self, *exc):\n"
        "        return False\n"
        "    def update(self, n=1):\n"
        "        pass\n"
    ),
}


@pytest.fixture
def load_eval(tmp_path, monkeypatch):
    """Build a throw-away repo tree with stubs and import one evaluation script from it."""

    def _load(script_name):
        tree = tmp_path / script_name.replace(".", "_")
        # the script under test is copied next to the real integrity module
        real_files = dict(
            _REAL_FILES, **{"scripts/" + script_name: REPO_SCRIPTS / script_name}
        )
        for rel, src in real_files.items():
            dst = tree / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        for rel, text in _STUBS.items():
            dst = tree / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(text, encoding="utf-8")
        before = set(sys.modules)
        monkeypatch.syspath_prepend(str(tree))
        try:
            mod = importlib.import_module(f"scripts.{script_name[:-3]}")
        finally:
            for name in set(sys.modules) - before:
                if name.split(".")[0] in {"scripts", "shared", "core", "tqdm"}:
                    del sys.modules[name]
        return mod

    return _load


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------
class FakeRetriever:
    def __init__(self, urls, sims=None):
        self.urls = list(urls)
        self.calls = []
        self._sims = list(sims) if sims is not None else None

    def search(self, orch, query, top_k=10, max_length=512):
        self.calls.append(top_k)

        def _sim(i):
            if self._sims is not None and i < len(self._sims):
                return self._sims[i]
            return 0.50

        return [
            {"url": u, "code": f"def f{i}(...):\n    return {i}\n", "similarity": _sim(i)}
            for i, u in enumerate(self.urls[:top_k])
        ]


class FakeLocalInference:
    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    async def generate_text(self, prompt, system=None, max_tokens=None, timeout_sec=None):
        self.calls += 1
        return self.reply


class FakeCloudClient:
    model = "fake-cloud-model"

    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    async def _call_api(self, prompt, system_prompt=None, max_tokens=1024, json_response_format=False):
        self.calls += 1
        return {"content": self.reply, "tokens": 100}


class FakeBudget:
    def __init__(self, afford=True):
        self.afford = afford
        self.spent = 0.0
        self.records = []

    async def can_afford(self, cost):
        return self.afford

    async def record_expense(self, cost, provider, model, tokens_used=0, operation_type="", details=None):
        self.spent += cost
        self.records.append(operation_type)


class FakeCloudFactory:
    default_provider = "fake-provider"

    def __init__(self, client):
        self._client = client

    def get_client(self):
        return self._client


class FakeOrchestrator:
    def __init__(self, urls, slm_reply, cloud_reply, sims=None):
        self.csn_retriever = FakeRetriever(urls, sims)
        self.local_inference = FakeLocalInference(slm_reply)
        self._cloud = FakeCloudClient(cloud_reply)
        self.cloud_factory = FakeCloudFactory(self._cloud)
        self.budget_controller = FakeBudget()

    @property
    def cloud(self):
        return self._cloud


def _urls(gt_pos=None, n=60):
    """Candidate URLs; the GT sits at ``gt_pos`` (None = absent from the corpus)."""
    gt = "https://repo/gt"
    others = [f"https://repo/other{i}" for i in range(n) if i != gt_pos]
    if gt_pos is None:
        return others
    return others[:gt_pos] + [gt] + others[gt_pos:]


def _pick(idx, escalate=False):
    return '{"best_candidate_index": %d, "needs_escalation": %s}' % (idx, "true" if escalate else "false")


def _pl(mod, **over):
    pl = {
        "retrieve_k": 10,
        "llm_pool_k": 10,
        "use_ce": False,
        "ce_model": None,
        "ce_max_code_chars": 2000,
        "ce_batch_size": 16,
        "ollama_deep_max_tokens": 256,
        "ollama_deep_timeout": 60,
        "score_margin_threshold": -1.0,
        "oracle_routing": False,
        "enable_cloud_rescue": True,
        "cloud_rescue_k": 50,
        "cloud_rescue_refine": False,
        "force_cloud": False,
    }
    if hasattr(mod, "LANGUAGE_PROFILES"):  # the non-Java variant is parameterised by language
        pl["lang_profile"] = mod.LANGUAGE_PROFILES[next(iter(mod.LANGUAGE_PROFILES))]
    pl.update(over)
    return pl


def _run(mod, orch, pl, query="find it", gt="https://repo/gt", **kw):
    return asyncio.run(
        mod.analyze_query({"nl_query": query, "url": gt}, 0, {}, orch, pl, **kw)
    )


def _final(mod_or_ig, r, **kw):
    fn = mod_or_ig.final_rank_for_metrics
    return fn(r, skip_cloud=kw.get("skip_cloud", False), bi_ce_only=kw.get("bi_ce_only", False))


# ---------------------------------------------------------------------------
# 1. pure scoring functions
# ---------------------------------------------------------------------------
def test_wrong_pick_after_gt_pushes_gt_down_one_slot():
    # GT at 2, pick 7 (ranked after GT): the pick becomes top-1 and everything after it,
    # GT included, moves down by one -> 3
    assert ig.gt_rank_after_pick(2, 7, 10) == 3
    assert ig.gt_rank_after_pick(0, 3, 10) == 1


def test_wrong_pick_before_gt_keeps_gt_position():
    # GT at 2, pick 0 (ranked before GT): the pick leaves the list above GT and comes
    # back on top, so the candidates above GT shrink by one and GT stays at 2.
    assert ig.gt_rank_after_pick(2, 0, 10) == 2
    assert ig.gt_rank_after_pick(5, 1, 10) == 5


def test_right_pick_is_rank_zero():
    assert ig.gt_rank_after_pick(2, 2, 10) == 0
    assert ig.gt_rank_after_pick(0, 0, 10) == 0
    assert ig.gt_rank_after_pick(9, 9, 10) == 0


def test_gt_absent_scores_zero_regardless_of_pick():
    for pick in (None, 0, 5, 9, 42, -1):
        assert ig.gt_rank_after_pick(-1, pick, 10) == -1


def test_invalid_pick_leaves_order_unchanged():
    assert ig.gt_rank_after_pick(4, None, 10) == 4
    assert ig.gt_rank_after_pick(4, 10, 10) == 4
    assert ig.gt_rank_after_pick(4, -1, 10) == 4


def test_rank_matches_explicit_final_list_on_random_permutations():
    rng = random.Random(7)
    for _ in range(500):
        n = rng.randint(2, 12)
        order = list(range(n))
        rng.shuffle(order)  # order[i] = item at position i before reranking
        gt_item = order[rng.randrange(n)]
        pick = rng.randrange(n)
        final = [order[pick]] + [order[i] for i in range(n) if i != pick]
        expected = final.index(gt_item)
        assert ig.gt_rank_after_pick(order.index(gt_item), pick, n) == expected


def test_final_rank_follows_cloud_then_slm_then_retriever():
    base = {"edge_hit": True, "edge_rank": 3, "ce_rank": 3, "ollama_rank": -1, "cloud_rank": -1}
    assert ig.final_rank_for_metrics(dict(base), skip_cloud=False) == 3
    slm = dict(base, ollama_parsed=True, ollama_rank=4)
    assert ig.final_rank_for_metrics(slm, skip_cloud=False) == 4
    cloud = dict(slm, cloud_parsed=True, cloud_rank=0)
    assert ig.final_rank_for_metrics(cloud, skip_cloud=False) == 0
    # cloud invoked but unusable -> the SLM pick stands
    unusable = dict(slm, cloud_parsed=False, cloud_rank=-1, cloud_fallback_reason="cloud_invalid_parse")
    assert ig.final_rank_for_metrics(unusable, skip_cloud=False) == 4
    # the old misleading key names must have no effect
    legacy = dict(base, ollama_verified=True, ollama_rank=0)
    assert ig.final_rank_for_metrics(legacy, skip_cloud=False) == 3


def test_final_rank_retrieval_only_and_ce_only():
    assert ig.final_rank_for_metrics({"edge_hit": True, "edge_rank": 1}, skip_cloud=True) == 1
    assert ig.final_rank_for_metrics({"edge_hit": False, "edge_rank": -1}, skip_cloud=True) == -1
    assert ig.final_rank_for_metrics({"edge_hit": False, "ce_rank": -1}, skip_cloud=False, bi_ce_only=True) == -1
    assert ig.final_rank_for_metrics({"edge_hit": True, "ce_rank": 2}, skip_cloud=False, bi_ce_only=True) == 2


def test_pool_k_must_match_top_k():
    ig.check_pool_k(10, 10)  # ok
    ig.check_pool_k(10, 3, allow_mismatch=True)  # explicit ablation
    with pytest.raises(ValueError):
        ig.check_pool_k(10, 3)  # the configuration that produced the invalid Java baseline


# ---------------------------------------------------------------------------
# 2. end-to-end through the real analyze_query with fakes (both scripts)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("script", EVAL_SCRIPTS)
def test_slm_wrong_pick_is_scored_as_wrong(load_eval, script):
    mod = load_eval(script)
    # GT at 0, SLM picks 3 (ranked after GT): GT drops from 0 to 1
    orch = FakeOrchestrator(_urls(gt_pos=0), _pick(3), _pick(3))
    r = _run(mod, orch, _pl(mod))
    assert r["ollama_pick_idx"] == 3 and r["ollama_parsed"] and r["ollama_ok"]
    assert r["ollama_rank"] == 1, "a wrong pick after GT must push GT from 0 to 1, not leave it at 0"
    assert _final(ig, r) == 1
    assert orch.cloud.calls == 0
    assert "ollama_verified" not in r and "cloud_verified" not in r


@pytest.mark.parametrize("script", EVAL_SCRIPTS)
def test_slm_pick_position_decides_whether_gt_moves(load_eval, script):
    mod = load_eval(script)
    # right pick: GT at 4
    r = _run(mod, FakeOrchestrator(_urls(gt_pos=4), _pick(4), _pick(4)), _pl(mod))
    assert r["ollama_rank"] == 0 and _final(ig, r) == 0
    # wrong pick ranked after GT (GT at 2, pick 7): GT moves to 3
    r = _run(mod, FakeOrchestrator(_urls(gt_pos=2), _pick(7), _pick(7)), _pl(mod))
    assert r["ollama_rank"] == 3 and _final(ig, r) == 3
    # wrong pick ranked before GT (GT at 2, pick 0): GT stays at 2 (top-1 is still wrong)
    r = _run(mod, FakeOrchestrator(_urls(gt_pos=2), _pick(0), _pick(0)), _pl(mod))
    assert r["ollama_rank"] == 2 and _final(ig, r) == 2


@pytest.mark.parametrize("script", EVAL_SCRIPTS)
def test_gt_absent_query_still_runs_slm_and_can_trigger_cloud(load_eval, script):
    mod = load_eval(script)
    orch = FakeOrchestrator(_urls(gt_pos=None), _pick(0), _pick(0))
    r = _run(mod, orch, _pl(mod))
    assert r["edge_hit"] is False and r["edge_rank"] == -1
    assert orch.local_inference.calls == 1, "GT absent must not skip the edge stage"
    assert r["ollama_rank"] == -1 and _final(ig, r) == -1
    assert "bi_score_margin" in r, "routing signals must be logged for GT-absent queries too"


@pytest.mark.parametrize("script", EVAL_SCRIPTS)
def test_always_cloud_calls_cloud_for_every_query(load_eval, script):
    mod = load_eval(script)
    orch = FakeOrchestrator(_urls(gt_pos=None), "", _pick(0))
    r = _run(mod, orch, _pl(mod, skip_ollama=True))
    assert orch.cloud.calls == 1, "always-cloud must not stop at GT-absent queries"
    assert orch.local_inference.calls == 0
    assert r["cloud_parsed"] is True and r["cloud_pick_idx"] == 0
    assert r["cloud_fallback_reason"] == "cloud_success_after_fallback"
    assert r["cloud_rank"] == -1 and _final(ig, r) == -1
    assert orch.budget_controller.spent > 0


@pytest.mark.parametrize("script", EVAL_SCRIPTS)
def test_cloud_wrong_pick_can_lower_the_score(load_eval, script):
    mod = load_eval(script)
    # SLM is right (GT at 0) but the shortlist margin is low, so the cloud is asked and picks 1.
    orch = FakeOrchestrator(_urls(gt_pos=0), _pick(0), _pick(1))
    r = _run(mod, orch, _pl(mod, score_margin_threshold=0.1))
    assert orch.cloud.calls == 1 and r["cloud_parsed"] is True
    assert r["cloud_fallback_reason"] == "cloud_success_low_margin"
    assert r["ollama_rank"] == 0
    assert r["cloud_rank"] == 1, "cloud picked a wrong candidate: GT must drop to rank 1"
    assert _final(ig, r) == 1


@pytest.mark.parametrize("script", EVAL_SCRIPTS)
def test_cloud_unusable_output_keeps_slm_order_and_is_charged(load_eval, script):
    mod = load_eval(script)
    orch = FakeOrchestrator(_urls(gt_pos=0), _pick(0), "I think the second one looks best.")
    r = _run(mod, orch, _pl(mod, score_margin_threshold=0.1))
    assert orch.cloud.calls == 1
    assert r["cloud_parsed"] is False and r["cloud_pick_idx"] is None
    assert r["cloud_fallback_reason"] == "cloud_invalid_parse_low_margin"
    # the unusable call is charged exactly once, like a usable one would have been
    assert orch.budget_controller.records == ["code_search_rerank_low_margin"] and (
        orch.budget_controller.spent > 0
    ), "tokens were consumed by the unusable call; it must be charged"
    assert _final(ig, r) == 0


@pytest.mark.parametrize("script", EVAL_SCRIPTS)
def test_slm_parse_failure_goes_to_cloud(load_eval, script):
    mod = load_eval(script)
    orch = FakeOrchestrator(_urls(gt_pos=3), "no json here", _pick(3))
    r = _run(mod, orch, _pl(mod))
    assert orch.local_inference.calls == 1 and orch.cloud.calls == 1
    assert r["ollama_parsed"] is False and r["cloud_parsed"] is True
    assert r["cloud_rank"] == 0 and _final(ig, r) == 0


@pytest.mark.parametrize("script", EVAL_SCRIPTS)
def test_slm_escalation_goes_to_cloud(load_eval, script):
    mod = load_eval(script)
    orch = FakeOrchestrator(_urls(gt_pos=1), _pick(0, escalate=True), _pick(1))
    r = _run(mod, orch, _pl(mod))
    assert orch.cloud.calls == 1 and r["ollama_ok"] is False
    assert r["cloud_rank"] == 0 and _final(ig, r) == 0


@pytest.mark.parametrize("script", EVAL_SCRIPTS)
def test_oracle_rescue_only_under_oracle_routing(load_eval, script):
    mod = load_eval(script)
    # GT absent from top-10 but present in the wider rescue pool (position 40).
    urls = _urls(gt_pos=40)
    # deployable run: no rescue, SLM runs, no cloud (high margin, valid pick)
    orch = FakeOrchestrator(urls, _pick(0), _pick(40))
    r = _run(mod, orch, _pl(mod))
    assert orch.cloud.calls == 0 and orch.local_inference.calls == 1 and r["edge_hit"] is False
    # oracle run: rescue happens (refine + rerank calls), SLM is not used
    orch = FakeOrchestrator(urls, _pick(0), _pick(40))
    r = _run(mod, orch, _pl(mod, oracle_routing=True, cloud_rescue_refine=True))
    assert orch.cloud.calls == 2 and orch.local_inference.calls == 0
    assert r["cloud_parsed"] is True and r["cloud_rank"] == 0
    # oracle run, wrong rescue pick ranked after GT (GT at 40, pick 45) -> rank 41
    orch = FakeOrchestrator(urls, _pick(0), _pick(45))
    r = _run(mod, orch, _pl(mod, oracle_routing=True, cloud_rescue_refine=False))
    assert orch.cloud.calls == 1 and r["cloud_rank"] == 41
    # oracle run when GT was retrieved: normal path, no rescue call
    orch = FakeOrchestrator(_urls(gt_pos=0), _pick(0), _pick(0))
    r = _run(mod, orch, _pl(mod, oracle_routing=True))
    assert orch.cloud.calls == 0 and r["edge_hit"] is True


@pytest.mark.parametrize("script", EVAL_SCRIPTS)
def test_retrieval_only_scores_without_branching_on_gt(load_eval, script):
    mod = load_eval(script)
    r = _run(mod, FakeOrchestrator(_urls(gt_pos=1), "", ""), _pl(mod), skip_cloud=True)
    assert r["edge_hit"] is True and r["edge_rank"] == 1 and r["cloud_fallback_reason"] == "skip_cloud"
    r = _run(mod, FakeOrchestrator(_urls(gt_pos=None), "", ""), _pl(mod), skip_cloud=True)
    assert r["edge_hit"] is False and r["cloud_fallback_reason"] == "no_edge_hit"


@pytest.mark.parametrize("script", EVAL_SCRIPTS)
def test_ablation_records_edge_hit_truthfully(load_eval, script):
    mod = load_eval(script)
    r = _run(mod, FakeOrchestrator(_urls(gt_pos=None), _pick(0), _pick(0)), _pl(mod, bi_ollama_only=True))
    assert r["edge_hit"] is False, "records must not hard-code edge_hit=True"
    assert r["ollama_pick_idx"] == 0 and r["ollama_rank"] == -1


@pytest.mark.parametrize("script", EVAL_SCRIPTS)
def test_run_refuses_to_start_if_the_script_leaks_gt(load_eval, script, monkeypatch, capsys):
    mod = load_eval(script)
    monkeypatch.setattr(mod, "_audit_gt_integrity", lambda path: ["somewhere: GT used as a condition"])
    assert asyncio.run(mod.run_evaluation(SimpleNamespace(), {})) is None
    assert "integrity audit failed" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 3. the static audit itself
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("script", EVAL_SCRIPTS)
def test_static_audit_is_clean_for_shipped_scripts(script):
    declared = []
    assert ig.audit_file(REPO_SCRIPTS / script, declared) == []
    assert len(declared) == 1 and "oracle-only" in declared[0]


def test_static_audit_catches_the_old_patterns():
    old_early_return = (
        "def analyze_query(edge_hit):\n"
        "    if not edge_hit:\n"
        "        return empty(idx)\n"
        "    return run()\n"
    )
    assert any("edge_hit" in f for f in ig.audit_source(old_early_return))

    old_scorer = (
        "def _llm_stage_rank(pool, best_idx, ground_truth_url, gt_rank_in_pool):\n"
        "    if best_idx == gt_rank_in_pool:\n"
        "        return 0\n"
        "    return int(gt_rank_in_pool)\n"
    )
    assert len(ig.audit_source(old_scorer)) >= 1

    gt_passed_around = (
        "def f(ground_truth_url, pool):\n"
        "    return build_prompt(pool, ground_truth_url)\n"
    )
    assert any("build_prompt" in f for f in ig.audit_source(gt_passed_around))

    aliased = (
        "def f(edge_hit):\n"
        "    hit = edge_hit\n"
        "    if hit:\n"
        "        return 1\n"
        "    return 0\n"
    )
    assert any("hit" in f for f in ig.audit_source(aliased))


def test_declared_marker_is_only_valid_under_an_oracle_guard():
    marker = ig.DECLARED_MARKER
    guarded = (
        "def f(edge_hit, oracle_routing):\n"
        "    if oracle_routing:\n"
        "        if edge_hit:  # " + marker + "\n"
        "            return 1\n"
        "    return 0\n"
    )
    declared = []
    assert ig.audit_source(guarded, "guarded.py", declared) == [] and len(declared) == 1

    unguarded = (
        "def f(edge_hit):\n"
        "    if edge_hit:  # " + marker + "\n"
        "        return 1\n"
        "    return 0\n"
    )
    findings = ig.audit_source(unguarded, "unguarded.py")
    assert len(findings) == 1 and "outside an" in findings[0]

# ---------------------------------------------------------------------------
# Override guard: a GT-free veto in front of "the pick becomes top-1"
# ---------------------------------------------------------------------------
# the test module never imports the ``scripts`` package on purpose (see _load_integrity):
# importing it here would make the stub tree below resolve to the real repo.
override_allowed, override_rank = ig.override_allowed, ig.override_rank


def _ref_rank(g, pick, n):
    """gt_rank_after_pick re-stated independently, as the list operation it is."""
    order = list(range(n))
    if pick is not None:
        order.remove(pick)
        order.insert(0, pick)
    return order.index(g) if g in order else -1


def test_guard_defaults_reproduce_legacy_pick_semantics():
    # No policy -> every valid pick is applied, identical to gt_rank_after_pick.
    for n in (1, 3, 10):
        for g in range(n):
            for pick in range(n):
                assert override_rank(g, pick, n) == (_ref_rank(g, pick, n), True, "applied")


def test_guard_decision_does_not_depend_on_ground_truth():
    # Same pick, same policy: applied/reason identical for every possible GT position.
    for pick in range(10):
        for m in (None, 0, 1, 3, 9):
            outs = {override_rank(g, pick, 10, max_promote_rank=m)[1:] for g in range(10)}
            assert len(outs) == 1, (pick, m, outs)


def test_depth_cap_vetoes_deep_picks_and_keeps_the_list_unchanged():
    # pick 7, cap 3 -> vetoed: GT keeps its slot even though 7 > GT would have cost one slot.
    assert override_rank(0, 7, 10, max_promote_rank=3) == (0, False, "promote_depth")
    assert override_rank(4, 7, 10, max_promote_rank=3) == (4, False, "promote_depth")
    # picks within the cap behave like legacy
    # pick 3 is within the cap, so it is applied -- and being a wrong pick ranked after
    # the GT (at 0) it costs exactly one slot.
    assert override_rank(0, 3, 10, max_promote_rank=3) == (1, True, "applied")
    assert override_rank(3, 3, 10, max_promote_rank=3) == (0, True, "applied")
    assert override_rank(0, 1, 10, max_promote_rank=3) == (1, True, "applied")
    assert override_rank(5, 2, 10, max_promote_rank=3) == (5, True, "applied")
    # cap 0: the incumbent top-1 is never replaced
    for g in range(10):
        assert override_rank(g, 0, 10, max_promote_rank=0)[0] == g
        assert override_rank(g, 5, 10, max_promote_rank=0) == (g, False, "promote_depth")


def test_depth_cap_matches_list_operation_for_all_cases():
    for m in (0, 1, 2, 3, 9, None):
        for g in range(10):
            for pick in range(10):
                applied = m is None or pick <= m
                exp = _ref_rank(g, pick if applied else None, 10)
                assert override_rank(g, pick, 10, max_promote_rank=m) == (
                    exp, applied, "applied" if applied else "promote_depth")


def test_low_margin_only_vetoes_when_retriever_is_confident():
    assert override_rank(0, 4, 10, low_margin_only=True, low_margin=False) == (0, False, "high_margin")
    assert override_rank(0, 4, 10, low_margin_only=True, low_margin=True) == (1, True, "applied")
    # flag off -> legacy, regardless of margin
    assert override_rank(0, 4, 10, low_margin_only=False, low_margin=False) == (1, True, "applied")
    # both guards: the depth veto is reported first
    assert override_rank(0, 9, 10, max_promote_rank=3, low_margin_only=True, low_margin=False) == (
        0, False, "promote_depth")


def test_guard_edge_cases():
    # no usable pick -> list unchanged, never "applied"
    assert override_rank(3, None, 10) == (3, False, "no_pick")
    assert override_rank(3, -1, 10) == (3, False, "no_pick")
    # GT absent -> -1 whatever happens (scored 0; the pipeline still ran)
    assert override_rank(-1, 2, 10)[0] == -1
    assert override_rank(-1, 9, 10, max_promote_rank=3)[0] == -1
    with pytest.raises(ValueError):
        override_rank(0, 1, 10, max_promote_rank=-1)
    # pick out of range is not a usable pick: list unchanged, never "applied"
    assert override_rank(0, 10, 10) == (0, False, "no_pick")
    assert override_allowed(10, pool_len=10) == (False, -1, "no_pick")
# ---------------------------------------------------------------------------
# 3. edge-first routing on top of --edge-score-mode (non-Java variant only)
# ---------------------------------------------------------------------------
_SCORE = lambda *s: '{"scores": [%s]}' % ", ".join(str(x) for x in s)


def test_edge_stay_rule_skips_cloud_when_confident(load_eval):
    mod = load_eval("evaluate_code_search_non_java.py")
    base = {"edge_score_mode": True, "edge_stay_margin": 1}

    # GT at 3, edge gives candidate 3 a 10 and everything else a 2 -> confident, cloud never called
    orch = FakeOrchestrator(_urls(gt_pos=3), _SCORE(2, 2, 2, 10, 2, 2, 2, 2, 2, 2), _pick(0))
    r = _run(mod, orch, _pl(mod, **base))
    assert orch.cloud.calls == 0, "a confident edge must not call the cloud"
    assert r["edge_confident"] is True and r["cloud_parsed"] is False
    assert r["cloud_fallback_reason"] == "edge_confident_stay_local"
    assert r["ollama_pick_idx"] == 3 and _final(ig, r) == 0

    # same scores but the GT sits at 0: the routing decision must not change
    orch = FakeOrchestrator(_urls(gt_pos=0), _SCORE(2, 2, 2, 10, 2, 2, 2, 2, 2, 2), _pick(0))
    r = _run(mod, orch, _pl(mod, **base))
    assert orch.cloud.calls == 0 and r["edge_confident"] is True
    assert _final(ig, r) == 1, "the wrong confident pick pushes the GT from 0 to 1"

    # GT absent from the shortlist: still decided from the scores only
    orch = FakeOrchestrator(_urls(gt_pos=None), _SCORE(10, 2, 2, 2, 2, 2, 2, 2, 2, 2), _pick(0))
    r = _run(mod, orch, _pl(mod, **base))
    assert orch.cloud.calls == 0 and r["edge_confident"] is True and _final(ig, r) == -1


def test_edge_stay_rule_asks_cloud_when_not_confident(load_eval):
    mod = load_eval("evaluate_code_search_non_java.py")
    base = {"edge_score_mode": True, "edge_stay_margin": 1}
    urls = _urls(gt_pos=5)

    # top-1 and top-2 tied (margin 0): not confident -> cloud decides
    orch = FakeOrchestrator(urls, _SCORE(8, 8, 2, 2, 2, 2, 2, 2, 2, 2), _pick(5))
    r = _run(mod, orch, _pl(mod, **base))
    assert orch.cloud.calls == 1 and r["edge_confident"] is False
    assert r["cloud_parsed"] is True and _final(ig, r) == 0, "the cloud pick (5 = GT) is the final top-1"

    # margin below the threshold (10 vs 8 = 2 with a threshold of 3): still not confident,
    # and the cloud right pick (5 = GT) is final although the edge was confident about another one
    orch = FakeOrchestrator(urls, _SCORE(10, 8, 2, 2, 2, 2, 2, 2, 2, 2), _pick(5))
    r = _run(mod, orch, _pl(mod, **dict(base, edge_stay_margin=3)))
    assert orch.cloud.calls == 1 and r["edge_confident"] is False
    assert r["cloud_pick_idx"] == 5 and _final(ig, r) == 0

    # unusable scores: the cloud is asked, the decision is recorded as not confident
    orch = FakeOrchestrator(urls, '{"scores": [9, 9]}', _pick(5))
    r = _run(mod, orch, _pl(mod, **base))
    assert orch.cloud.calls == 1 and r["edge_confident"] is False and _final(ig, r) == 0


def test_edge_stay_require_agree_sends_overrides_to_cloud(load_eval):
    mod = load_eval("evaluate_code_search_non_java.py")
    base = {"edge_score_mode": True, "edge_stay_margin": 1, "edge_stay_require_agree": True}

    # the edge's top-1 is the retriever's top-1: stays local
    orch = FakeOrchestrator(_urls(gt_pos=2), _SCORE(10, 2, 2, 2, 2, 2, 2, 2, 2, 2), _pick(2))
    r = _run(mod, orch, _pl(mod, **base))
    assert orch.cloud.calls == 0 and r["edge_confident"] is True

    # the edge confidently overrules the retriever (picks candidate 2 from rank 2): goes to the cloud,
    # and the cloud's pick is final even though the edge was confident about a different candidate
    orch = FakeOrchestrator(_urls(gt_pos=2), _SCORE(2, 2, 10, 2, 2, 2, 2, 2, 2, 2), _pick(0))
    r = _run(mod, orch, _pl(mod, **base))
    assert orch.cloud.calls == 1 and r["edge_confident"] is False
    assert r["cloud_pick_idx"] == 0 and _final(ig, r) == 2, "the wrong cloud pick leaves the GT at 2"

    # without the agreement requirement the same confident override stays local
    orch = FakeOrchestrator(_urls(gt_pos=2), _SCORE(2, 2, 10, 2, 2, 2, 2, 2, 2, 2), _pick(0))
    r = _run(mod, orch, _pl(mod, edge_score_mode=True, edge_stay_margin=1))
    assert orch.cloud.calls == 0 and r["edge_confident"] is True and _final(ig, r) == 0


def test_edge_stay_rule_off_keeps_the_legacy_routing(load_eval):
    mod = load_eval("evaluate_code_search_non_java.py")
    # legacy (rule off): a usable pick keeps the query local and the decision field is absent-but-None
    orch = FakeOrchestrator(_urls(gt_pos=0), _pick(0), _pick(0))
    r = _run(mod, orch, _pl(mod))
    assert orch.cloud.calls == 0 and r["edge_confident"] is None
    # legacy low-margin trigger still works when the rule is off
    orch = FakeOrchestrator(_urls(gt_pos=0), _pick(0), _pick(0))
    r = _run(mod, orch, _pl(mod, score_margin_threshold=10.0))
    assert orch.cloud.calls == 1
# ---------------------------------------------------------------------------
# 4. score mode is a listwise rerank: the list is sorted by score
# ---------------------------------------------------------------------------
def test_gt_rank_under_score_sort_moves_every_candidate():
    s = [2, 10, 8, 2, 2, 2, 2, 2, 2, 2]
    assert ig.gt_rank_under_score_sort(s, 1, 10) == 0, "the 10 comes first"
    assert ig.gt_rank_under_score_sort(s, 2, 10) == 1, "the 8 comes second"
    assert ig.gt_rank_under_score_sort(s, 0, 10) == 2, "a 2 that was retrieval top-1 drops behind both"
    assert ig.gt_rank_under_score_sort(s, 9, 10) == 9
    assert ig.gt_rank_under_score_sort(s, -1, 10) == -1, "GT outside the shortlist stays absent"
    # ties keep the retrieval order
    assert [ig.gt_rank_under_score_sort([5] * 10, i, 10) for i in range(10)] == list(range(10))
    assert ig.gt_rank_under_score_sort([8, 8, 2, 8], 3, 4) == 2
    with pytest.raises(ValueError):
        ig.gt_rank_under_score_sort([8, 8], 0, 10)


def test_score_mode_returns_the_score_sorted_list(load_eval):
    mod = load_eval("evaluate_code_search_non_java.py")
    scores = _SCORE(2, 10, 8, 2, 2, 2, 2, 2, 2, 2)
    # GT at retrieval rank 0 (score 2): two candidates now rank above it
    r = _run(mod, FakeOrchestrator(_urls(gt_pos=0), scores, _pick(0)), _pl(mod, edge_score_mode=True))
    assert r["ollama_rank"] == 2 and _final(ig, r) == 2
    # GT at retrieval rank 2 (score 8): one candidate ranks above it
    r = _run(mod, FakeOrchestrator(_urls(gt_pos=2), scores, _pick(0)), _pl(mod, edge_score_mode=True))
    assert r["ollama_rank"] == 1 and _final(ig, r) == 1
    # GT at retrieval rank 1 (score 10): top of the list
    r = _run(mod, FakeOrchestrator(_urls(gt_pos=1), scores, _pick(0)), _pl(mod, edge_score_mode=True))
    assert r["ollama_rank"] == 0 and _final(ig, r) == 0
    # GT absent from the shortlist
    r = _run(mod, FakeOrchestrator(_urls(gt_pos=None), scores, _pick(0)), _pl(mod, edge_score_mode=True))
    assert r["ollama_rank"] == -1 and _final(ig, r) == -1


# ---------------------------------------------------------------------------
# 5. cloud score mode (listwise cloud rerank) and retriever-margin short-circuit
# ---------------------------------------------------------------------------
def test_cloud_score_mode_reranks_by_score(load_eval):
    mod = load_eval("evaluate_code_search_non_java.py")
    base = {"edge_score_mode": True, "edge_stay_margin": 3, "cloud_score_mode": True}
    urls = _urls(gt_pos=2)
    # edge not confident (8 vs 8): goes to the cloud; the cloud score-sorted list has the
    # GT (retrieval rank 2, cloud score 10) on top and the 8 second
    orch = FakeOrchestrator(urls, _SCORE(8, 8, 2, 2, 2, 2, 2, 2, 2, 2), _SCORE(2, 8, 10, 2, 2, 2, 2, 2, 2, 2))
    r = _run(mod, orch, _pl(mod, **base))
    assert orch.cloud.calls == 1 and r["cloud_parsed"] is True
    assert r["cloud_pick_idx"] == 2 and r["cloud_scores"] == [2, 8, 10, 2, 2, 2, 2, 2, 2, 2]
    assert _final(ig, r) == 0
    # the cloud scores demote the GT: two candidates (10, 8) now rank above it
    orch = FakeOrchestrator(urls, _SCORE(8, 8, 2, 2, 2, 2, 2, 2, 2, 2), _SCORE(10, 8, 2, 2, 2, 2, 2, 2, 2, 2))
    r = _run(mod, orch, _pl(mod, **base))
    assert _final(ig, r) == 2
    # unusable cloud scores: parsed False, the retriever order stands
    orch = FakeOrchestrator(urls, _SCORE(8, 8, 2, 2, 2, 2, 2, 2, 2, 2), '{"scores": [9, 9]}')
    r = _run(mod, orch, _pl(mod, **base))
    assert orch.cloud.calls == 1 and r["cloud_parsed"] is False and _final(ig, r) == 2


def test_retriever_margin_stay_short_circuits(load_eval):
    mod = load_eval("evaluate_code_search_non_java.py")
    base = {"edge_score_mode": True, "edge_stay_margin": 1, "retriever_margin_stay": 0.1}
    sims = [0.6] + [0.3] * 9  # top-1 clearly dominates: margin 0.3
    # GT at 0: kept at 0, neither the edge SLM nor the cloud is invoked
    orch = FakeOrchestrator(_urls(gt_pos=0), _SCORE(2, 10, 2, 2, 2, 2, 2, 2, 2, 2), _pick(5), sims=sims)
    r = _run(mod, orch, _pl(mod, **base))
    assert orch.cloud.calls == 0 and orch.local_inference.calls == 0
    assert r["cloud_fallback_reason"] == "retriever_confident_stay"
    assert r.get("retriever_confident") is True and _final(ig, r) == 0
    # GT deeper in the list: the path is identical (no GT read), list unchanged at 2
    orch = FakeOrchestrator(_urls(gt_pos=2), _SCORE(2, 10, 2, 2, 2, 2, 2, 2, 2, 2), _pick(5), sims=sims)
    r = _run(mod, orch, _pl(mod, **base))
    assert orch.cloud.calls == 0 and orch.local_inference.calls == 0 and _final(ig, r) == 2
    # GT absent: same path, no oracle
    orch = FakeOrchestrator(_urls(gt_pos=None), _SCORE(2, 10, 2, 2, 2, 2, 2, 2, 2, 2), _pick(5), sims=sims)
    r = _run(mod, orch, _pl(mod, **base))
    assert _final(ig, r) == -1
    # flat similarities (margin 0 < 0.1): the normal edge-first routing runs
    orch = FakeOrchestrator(_urls(gt_pos=2), _SCORE(2, 2, 10, 2, 2, 2, 2, 2, 2, 2), _pick(2), sims=[0.5] * 10)
    r = _run(mod, orch, _pl(mod, **base))
    assert orch.local_inference.calls == 1 and _final(ig, r) == 0

