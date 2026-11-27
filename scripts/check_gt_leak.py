"""Audit the CodeSearchNet evaluation scripts for ground-truth (GT) leaks.  Exit 1 on any finding.

A finding is a place where the ground truth (or a value derived from it) decides which
stages run, or is passed to code other than the scorer and the oracle rescue path.
Run:  python scripts/check_gt_leak.py [path/to/eval_script.py ...]
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from scripts.csn_eval_integrity import audit_file  # noqa: E402

DEFAULT_TARGETS = [
    _ROOT / "scripts" / "evaluate_code_search.py",
    _ROOT / "scripts" / "evaluate_code_search_non_java.py",
]


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    targets = [Path(p) for p in argv] or DEFAULT_TARGETS
    bad = 0
    for target in targets:
        declared = []
        findings = audit_file(target, declared)
        status = "CLEAN" if not findings else "GT LEAK"
        print(f"{target}: {status} ({len(findings)} finding(s), {len(declared)} declared oracle branch(es))")
        for d in declared:
            print("  declared :", d)
        for f in findings:
            print("  FINDING  :", f)
        bad += len(findings)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
