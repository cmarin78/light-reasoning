"""Compare trusted local Python sources without executing them.

Exit codes: 0 compared, 2 the candidate is not valid Python, 3 tool or input error.
Line numbers, comments and blank lines are ignored, so a mutant that only moves
code is still reported as an equivalence candidate.
"""
import argparse
import json
import sys
import tokenize
import types

IGNORED = {"co_filename", "co_firstlineno", "co_lnotab", "co_linetable", "co_positions",
           "co_lines", "co_lineno"}


def fail(message):
    print(json.dumps(dict(status="ERROR", error=message)))
    sys.exit(3)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        fail(message)


def read(path):
    with tokenize.open(path) as f:
        return f.read()


def fingerprint(code):
    """A code object's behavior-relevant fields, recursively, without line information."""
    fields = []
    for name in sorted(dir(code)):
        if not name.startswith("co_") or name in IGNORED:
            continue
        value = getattr(code, name)
        if callable(value):
            continue
        if name == "co_consts":
            value = tuple(fingerprint(c) if isinstance(c, types.CodeType) else (type(c).__name__, repr(c))
                          for c in value)
        fields.append((name, value))
    return tuple(fields)


def compiled(text):
    return fingerprint(compile(text, "subject.py", "exec", dont_inherit=True, optimize=0))


def main():
    p = Parser(description=__doc__)
    p.add_argument("original")
    p.add_argument("candidate")
    a = p.parse_args()
    try:
        source, candidate = read(a.original), read(a.candidate)
    except (OSError, SyntaxError, UnicodeDecodeError) as exc:
        fail(f"cannot read sources: {exc}")
    try:
        original = compiled(source)
    except SyntaxError as exc:
        fail(f"original is not valid Python: {exc}")
    try:
        code = compiled(candidate)
    except SyntaxError:
        status = "invalid"
    else:
        status = "noop" if source == candidate else "compiler_identical" if original == code else "needs_tests"
    print(json.dumps(dict(status=status, python=sys.version.split()[0])))
    return 2 if status == "invalid" else 0


if __name__ == "__main__":
    sys.exit(main())
