"""MutantQA adapter for ``gateway.frames._openai_calls`` (pure function).

Run from the repository root:

    PYTHONPATH=src python .agents/skills/kill-mutants/scripts/hunt.py \
        tests/mutation/adapters/openai_calls.py --search anneal --budget 300
"""

import json
from typing import Any, Callable, Sequence

SUBJECT = "../../../src/gateway/frames.py"
FUNCTION = "_openai_calls"

Result = Sequence[Any]

TESTS: dict[str, Callable[[Callable[..., Result]], bool]] = {
    "mapping_arguments_are_copied": lambda f: f([{"name": "a", "arguments": {"x": 1}}])[0].arguments
    == {"x": 1},
    "json_string_arguments_are_parsed": lambda f: f([{"name": "b", "arguments": '{"y": 2}'}])[0].arguments
    == {"y": 2},
    "invalid_json_keeps_the_input": lambda f: f([{"name": "c", "arguments": "not json"}])[0].arguments
    == {"input": "not json"},
    "blank_string_becomes_empty": lambda f: f([{"name": "e", "arguments": "   "}])[0].arguments == {},
    "non_mapping_entries_are_skipped": lambda f: len(f(["x", {"arguments": {}}, {"name": "  "}])) == 0,
    "name_is_stripped": lambda f: f([{"name": "  git_tool  "}])[0].name == "git_tool",
    "non_string_keys_are_coerced": lambda f: f([{"name": "d", "arguments": {1: "v"}}])[0].arguments
    == {"1": "v"},
    "raw_keeps_the_original_call": lambda f: json.loads(f([{"name": "a", "arguments": {"x": 1}}])[0].raw)
    == {"name": "a", "arguments": {"x": 1}},
}

_NAMES = ["a", "  b  ", "", "git_tool", "web_search"]
_ARGUMENTS: list[Any] = [
    {"x": 1},
    '{"y": 2}',
    "not json",
    "   ",
    "",
    None,
    {1: "v"},
    [1, 2],
]


def generate(rng: Any) -> list[Any]:
    raw = [
        {"name": rng.choice(_NAMES), "arguments": rng.choice(_ARGUMENTS)}
        for _ in range(rng.randrange(0, 4))
    ]
    if rng.random() < 0.3:
        raw.append(rng.choice(["not a mapping", 42]))
    return [raw]


def mutate(case: Sequence[Any], rng: Any) -> list[Any]:
    raw = list(case[0])
    choice = rng.random()
    if choice < 0.4 and raw:
        index = rng.randrange(len(raw))
        entry = raw[index] if isinstance(raw[index], dict) else {}
        raw[index] = {**entry, "arguments": rng.choice(_ARGUMENTS)}
    elif choice < 0.7:
        raw.append({"name": rng.choice(_NAMES), "arguments": rng.choice(_ARGUMENTS)})
    else:
        raw.append(rng.choice(["not a mapping", 42]))
    return [raw]
