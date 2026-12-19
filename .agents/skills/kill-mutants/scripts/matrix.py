"""Analyze a complete kill matrix, without executing target code.

Exit codes: 0 complete, 2 incomplete (unclassified rows), 3 tool or input error.
"""
import argparse
import json
from pathlib import Path
import sys


def fail(message):
    print(json.dumps(dict(status="ERROR", error=message)))
    sys.exit(3)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        fail(message)


def analyze(matrix, budget):
    """Strict dynamic subsumption and max-min Jaccard selection on observed kills."""
    groups = {}
    for name, kills in sorted(matrix.items()):
        if kills:
            groups.setdefault(frozenset(kills), []).append(name)
    reps = {names[0]: kills for kills, names in groups.items()}
    edges = {a: sorted(b for b in reps if reps[a] < reps[b]) for a in reps}
    roots = sorted(a for a in reps if not any(k < reps[a] for k in reps.values()))
    chosen = []

    def distance(a):
        return min((1 - len(reps[a] & reps[b]) / len(reps[a] | reps[b]) for b in chosen), default=1)

    while len(chosen) < min(budget, len(reps)):
        available = set(roots).difference(chosen) or set(reps).difference(chosen)
        chosen.append(min(available, key=lambda a: (-distance(a), len(reps[a]), a)))
    n = len(matrix)
    live = sorted(a for a in matrix if not matrix[a])
    return dict(killed=n - len(live), survived=live, score_pct=100 * (n - len(live)) / n if n else None,
                same_kill_sets=list(groups.values()), strictly_subsumes=edges,
                minimal_representatives=roots, diversity_selection=chosen)


def unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("Duplicate key: " + k)
        result[k] = v
    return result


def text(value):
    return isinstance(value, str) and bool(value.strip())


def load(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    except (OSError, ValueError) as exc:
        fail(f"cannot read {path}: {exc}")


def validate(data):
    """Return (test ids, killed/survived matrix, excluded rows, incomplete rows) or exit 3."""
    if not isinstance(data, dict):
        fail("expected a JSON object")
    if data.get("baseline_ok") is not True:
        fail("baseline_ok must be true: score mutants only against a green baseline")
    ids = data.get("tests", data.get("baseline"))
    if not isinstance(ids, list) or not ids or not all(text(i) for i in ids) or len(ids) != len(set(ids)):
        fail("tests must be a nonempty list of unique test IDs")
    rows = data.get("rows")
    if not isinstance(rows, dict) or not rows:
        fail("rows must be a nonempty object")
    matrix, excluded, incomplete = {}, {}, {}
    for name, row in rows.items():
        if not isinstance(row, dict) or not text(row.get("status")):
            fail("row needs a status: " + name)
        status = row["status"]
        if status in ("equivalent", "duplicate") and text(row.get("evidence")):
            excluded[name] = row
        elif status in ("killed", "survived"):
            k = row.get("kills")
            if (not isinstance(k, list) or not all(isinstance(t, str) for t in k) or len(k) != len(set(k))
                    or not set(k) <= set(ids) or bool(k) != (status == "killed")):
                fail("inconsistent row: " + name)
            matrix[name] = k
        else:
            incomplete[name] = status
    return ids, matrix, excluded, incomplete


def main():
    p = Parser(description=__doc__)
    p.add_argument("matrix", type=Path)
    p.add_argument("--budget", type=int, default=7)
    args = p.parse_args()
    if args.budget < 1:
        fail("budget must be positive")
    _, matrix, excluded, incomplete = validate(load(args.matrix))
    report = analyze(matrix, args.budget)
    complete = bool(matrix) and not incomplete
    print(json.dumps(dict(report, complete=complete, excluded=excluded, incomplete=incomplete), indent=2))
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
