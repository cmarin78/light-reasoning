# Stack testing and delivery batch

Objective: deepen verification of the modularization branch
`feature/ael-mutantqa-adoption` and close its delivery, in order.
Runner: `.venv/bin/python -m pytest tests --ignore=tests/stress` plus
`mypy --strict`, `ael check --strict`.

## Specs

- **S1** Every executed check reports its observed result, including
  failures, skips and environment-dependent blockers.
- **S2** No behavior change is introduced by this batch; adapters and
  scripts are added, code is only fixed if a check exposes a defect.
- **S3** Anything that needs a live model/server is either run when an
  endpoint answers or marked blocked with the exact missing prerequisite.

## Tasks

- [x] **T1 Mutation testing of the extracted pure logic**
  - [x] T1.1 Confirmed the hunt.py contract (`--search anneal --budget 300`).
  - [x] T1.2 `tests/mutation/adapters/workspace_prefilter.py` for
    `_prefilter_candidates`.
  - [x] T1.3 23 mutants: 21 killed (9 by hand-written tests, 12 by searched
    inputs), 2 proven equivalent (`m011`/`m012`, a uniform score offset
    cannot change the ordering). Exit 0.
  - [x] T1.4 `tests/mutation/adapters/goal_domain_profile.py` for
    `detect_domain_profile`: 3/3 killed. The verification logic is a mixin
    method and hunt.py only mutates top-level functions, so it stays covered
    by `tests/test_goal_orchestrator.py` instead.
  - [x] T1.5 Committed with this document.
- [ ] **T2 Stress battery**
  - [ ] T2.1 Inventory `tests/stress/` scripts: offline vs live-server.
  - [ ] T2.2 Run the offline ones with bounded parameters.
  - [ ] T2.3 Record results and the exact blockers of live ones.
- [ ] **T3 Quality evaluations**
  - [ ] T3.1 Inspect `tests/quality/` prerequisites.
  - [ ] T3.2 Run them if a model endpoint answers, otherwise mark blocked.
- [ ] **T4 Delivery**
  - [ ] T4.1 Final full suite, mypy and ael on a clean tree.
  - [ ] T4.2 Push the branch.
  - [ ] T4.3 Open the pull request with the batch summary.
  - [ ] T4.4 Report the PR URL.

## Log

- **L1** User request, verbatim: "prepara una serie de tareas y subtareas para
  los 4 puntos y ve ejecutandolas en orden"
