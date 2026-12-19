# Contributing

Thanks for considering a contribution. Synap is a local-first cognitive
engine: every change must keep the stack runnable on a developer machine
with no cloud services.

## Setup

Requirements: Python 3.11+, git, and a machine that can run the models you
intend to test with (the test suite itself runs offline).

```bash
git clone https://github.com/cmarin78/light-reasoning.git
cd light-reasoning
python3 -m venv .venv
. .venv/bin/activate
pip install -e . pytest mypy pytest-cov
```

Model files are not part of the repository; they live under `models/` and
`data/`, which are git-ignored. Most tests do not need them.

## Quality gates

Every change must keep these green:

```bash
pytest tests --ignore=tests/stress
mypy
ael check --strict </dev/null
```

- `pytest` with coverage (`--cov=src --cov-fail-under=73`) mirrors CI.
- Tests marked `load_sensitive` assert wall-clock budgets; they are deselected
  by default and run with `pytest -m load_sensitive`.
- `tests/stress/` holds standalone benchmark scripts, not pytest tests.
- Pure extracted logic can get a MutantQA adapter under
  `tests/mutation/adapters/` (see the `kill-mutants` skill).

## How to make a change

1. Open an issue first for anything larger than a fix, describing the problem
   and the intended behavior.
2. Work in a branch, one reviewable slice per commit: the behavior, its tests
   and its docs together.
3. Prefer fixing the cause over a special case: no hardcoded machine, user,
   locale or entity assumptions (see `odd/tasks/hardcode-purge.md`).
4. Keep the public import surface stable; re-export moved names.
5. Update both documentation channels: `odd/tasks/` (AI-readable plan and
   evidence) and `docs/development/` (human-readable status).
6. Use Conventional Commits (`fix(storage): ...`, `feat(gateway): ...`).

## Pull requests

- Describe the problem, the observed behavior and the verification commands
  with their results.
- Link the issue.
- A maintainer reviews for evidence, not just intent: include the commands
  you ran and what they printed.

## Code of conduct

Be direct and technical, but assume good faith. Harassment, discrimination
or dismissive behavior is not welcome and can be reported to the maintainers
privately.
