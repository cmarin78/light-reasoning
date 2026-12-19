"""Check fault-injection observations exported by your tests. It does not inject faults itself.

Exit codes: 0 PASS, 1 FAIL, 2 BLOCKED (missing or invalid evidence), 3 tool or input error.
"""
import argparse
import json
from pathlib import Path
import sys


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key: " + key)
        result[key] = value
    return result


def fail(message):
    print(json.dumps(dict(status="ERROR", error=message)))
    sys.exit(3)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        fail(message)


def text(value):
    return isinstance(value, str) and bool(value.strip())


def main():
    p = Parser(description=__doc__)
    p.add_argument("observations", type=Path)
    a = p.parse_args()
    try:
        data = json.loads(a.observations.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    except (OSError, ValueError) as exc:
        fail(f"cannot read {a.observations}: {exc}")
    if not isinstance(data, dict):
        fail("expected a JSON object")
    plan, rows = data.get("plan"), data.get("observations")
    if not isinstance(plan, list) or not plan or not all(text(k) for k in plan) or len(set(plan)) != len(plan):
        fail("plan must be a nonempty list of unique fault IDs")
    if not isinstance(rows, list):
        fail("observations must be a list")
    seen, failures, gaps = set(), [], []
    if data.get("baseline_ok") is not True:
        gaps.append("baseline")
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not text(row.get("id")):
            fail(f"observation {i} needs a text id")
        k = row["id"]
        if k not in plan or k in seen or row.get("injected") is not True:
            gaps.append(k)
        seen.add(k)
        if not all(type(row.get(x)) is int and row[x] > 0 for x in ("attempts", "limit")) or not all(
                type(row.get(x)) is bool for x in ("state_ok", "recovered")) or not all(
                text(row.get(x)) for x in ("expected", "actual")):
            gaps.append(k)
        elif (row["actual"] != row["expected"] or not row["state_ok"] or not row["recovered"]
              or row["attempts"] > row["limit"]):
            failures.append(k)
    gaps.extend(sorted(set(plan) - seen))
    status = "BLOCKED" if gaps else "FAIL" if failures else "PASS"
    print(json.dumps(dict(status=status, failures=failures, incomplete=list(dict.fromkeys(gaps)),
                          planned=len(plan))))
    return {"PASS": 0, "FAIL": 1, "BLOCKED": 2}[status]


if __name__ == "__main__":
    sys.exit(main())
