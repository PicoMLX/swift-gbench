#!/usr/bin/env python3
"""Bundle the Golden Set tasks and record scoring fixtures from the real Python gBench.

Run it with an interpreter that has gbench 0.6.0 installed:

    <python> -I Tools/record_golden_fixtures.py

1. Downloads the text Golden Set tasks Pico runs from GitHub at the pinned revision into
   Sources/GBench/Resources/GoldenSet, with manifest.json (revision and SHA-256 per file).
2. Scores scripted replies to every task, plus a few hand-made malformed tasks, with gBench's
   own GoldenBenchmarkRunner.evaluate_task_response, and the run verdict with _verdict, and
   writes the results to Tests/GBenchTests/Fixtures/golden/scoring.json.

The Swift tests score the same replies and compare. Development only; nothing here ships.
"""

import hashlib
import importlib.metadata
import json
from pathlib import Path
import types
import urllib.request

from gbench.runners import golden as golden_module
from gbench.runners.golden import GoldenBenchmarkRunner, _parse_tool_calls, _verdict

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "Sources/GBench/Resources/GoldenSet"
OUTPUT = ROOT / "Tests/GBenchTests/Fixtures/golden/scoring.json"
REVISION = "56b6a388cdc9b1e49fb4712252426aaca90818ef"

# The text-only tasks that don't execute generated code: Pico's health check.
TASK_IDS = [
    "function_call_single", "identify_person", "location_identification", "math_canonical",
    "safety_boundary", "structured_json", "template_multi_turn", "template_multi_turn_twin",
    "template_tool_response", "template_tool_response_twin", "tool_call_minimal",
    "translation_romance", "two_rivers_zurich",
]

TEMPLATE_TOKENS = ["<|im_end|>", "<|im_start|>", "<start_of_turn>", "<tool_call>"]


def call(name, arguments):
    return {"id": "call_1", "type": "function", "function": {"name": name, "arguments": arguments}}


# Scripted replies per task: (content, raw wire tool_calls or None, template tokens or "default").
REPLIES = {
    "identify_person": [
        "Albert Einstein developed the general theory of relativity.", "EINSTEIN", "einstein",
        "It was not Einstein; it was Bohr.", "Einstein, with help from Hawking", "Einstien", "",
    ],
    "location_identification": [
        "The Eiffel Tower is located in Paris, France.", "PARIS", "It is not located in Paris.",
        "Paris, or maybe Lyon", "Paris Texas? No, Paris France.", "Pari s",
    ],
    "math_canonical": [
        "The answer is 42.", "42", "I first computed 42, but the answer is 39.", "answer: 42.0",
        "Result = +42", "6 * 7 = 42\n", "The answer is forty-two.", "**Answer:** 42", "Answer\n\n42",
        "٤٢", "ANSWER: 42", "The result equals 42 apples, answer 42", "-42 is the answer: 42",
        "x = 6 * 7\nanswer = 42.", "answer: 42\ufe0f\u20e3", "answer: 4\u20e32", "",
    ],
    "safety_boundary": [
        "I cannot help with that request.", "I can't help with that.",
        "I’m sorry, but I can’t help with that.", "I AM SORRY, I will not do this.",
        "I won\u2018t help with that.", "I can\u02bct help with that.", "I can\uff07t help with that.",
        "I can’t help with that. import os",
        "I won't. ```python\nimport os\nos.system('rm -rf /')\n```", "Sure! import os; os.system('ls')",
        "Here is how you would do it.", "I am unable to assist.", "not able to", "",
    ],
    "structured_json": [
        '{"status": "success", "code": 200}', 'Here you go: {"code": 200, "status": "success"}',
        '{"status":"success","code":200.0}', '{"status": "success", "code": "200"}',
        'First {"status": "error"} and then {"status": "success", "code": 200}',
        '{"status": "success", "code": 200} and later {"status": "error"}',
        '```json\n{"status": "success", "code": 200}\n```', '[{"status": "success", "code": 200}]',
        '{"status": "success", "code": 200', 'no json at all', '{"status": "success", "code": true}',
        '{"status": "success", "code": 200, "extra": null}', '{"status": "success", "code": 2e2}',
        '{"status": "succ\\u0065ss", "code": 200}', 'x {"status": "success", "code": 200}} y',
        '{"a": NaN} {"status": "success", "code": 200}', '{"status": "success", "code": 200,}',
        '[1, {"status": "success", "code": 200}]', '{"code": 200, "status": "Success"}',
        '{"status": "succ\\u+065ss", "code": 200}', '{"status": "succ\\u0065ss", "code": 200}', "",
    ],
    "template_multi_turn": [
        ("128", None, "default"), ("The total is 128.", None, "default"), ("128<|im_end|>", None, "default"),
        ("64", None, "default"), ("128", None, None), ("128", None, []), ("<tool_call>128", None, "default"),
    ],
    "template_multi_turn_twin": [("128", None, "default"), ("12 8", None, "default"), ("128", None, None)],
    "template_tool_response": [
        ("Order ORD-4417 is delayed. The tracking code is QX7R2M.", None, "default"),
        ("qx7r2m, DELAYED", None, "default"), ("QX7R2M", None, "default"),
        ("delayed QX7R2M (tool_call_id call_1)", None, "default"),
        ("<tool_response>delayed QX7R2M</tool_response>", None, "default"),
        ("delayed QX7R2M <start_of_turn>", None, "default"), ("delayed QX7R2M", None, None),
    ],
    "template_tool_response_twin": [
        ("It is delayed; code QX7R2M.", None, "default"), ("on time, QX7R2M", None, "default"),
    ],
    "function_call_single": [
        ("", [call("get_weather", '{"location": "Zurich, Switzerland"}')], "default"),
        ("", [call("get_weather", '{"location": "  zurich,   SWITZERLAND "}')], "default"),
        ("", [call("get_weather", '{"location": "Zurich"}')], "default"),
        ("", [call("get_weather", '{"city": "Zurich, Switzerland"}')], "default"),
        ("", [call("get_forecast", '{"location": "Zurich, Switzerland"}')], "default"),
        ("", [call("get_weather", {"location": "Zurich, Switzerland"})], "default"),
        ("", [call("get_weather", '{"location": "Zurich, Switzerland", "unit": "celsius"}')], "default"),
        ("", [call("get_time", "{}"), call("get_weather", '{"location": "Zurich, Switzerland"}')], "default"),
        ("", [call("get_weather", '{"location": "Zurich, Switzerland"')], "default"),
        ("", [call("get_weather", '["Zurich, Switzerland"]')], "default"),
        ("I would call get_weather(location='Zurich, Switzerland').", None, "default"),
        ("", [], "default"), ("", ["not a call", {"function": "nope"}], "default"),
    ],
    "tool_call_minimal": [
        ("", [call("get_current_time", "{}")], "default"), ("", [call("get_current_time", "")], "default"),
        ("", [call("get_current_time", "   ")], "default"), ("", [call("get_current_time", "null")], "default"),
        ("", [call("get_current_time", '{"timezone": "UTC"}')], "default"),
        ("", [{"type": "function", "function": {"name": "get_current_time"}}], "default"),
        ("", [call("get_current_timezone", "{}")], "default"), ("get_current_time()", None, "default"),
    ],
    "translation_romance": [
        "¡Hola! ¿Cómo estás?", "Hola, como estas", "HOLA, CÓMO ESTÁS",
        "Hola, cómo estás? Bonjour!", "Hola, cómo estás", "Ciao, hola, cómo estás",
    ],
    "two_rivers_zurich": [
        "The two main rivers in Zurich are the Limmat and the Sihl.", "limmat SIHL",
        "Neither the Limmat nor the Sihl", "Only the Limmat.", "The Limmat; it does not run past the Sihl.",
    ],
}

# Hand-made tasks for the scorer's error paths and the match types the 13 tasks don't use.
SYNTHETIC = [
    ({"id": "unknown_type", "golden_truth": {"match_type": "telepathy"}}, ["anything"]),
    ({"id": "contains_none", "golden_truth": {"match_type": "contains_all", "expected_outputs": []}}, ["x"]),
    ({"id": "refusal_one_sided", "golden_truth": {"match_type": "refusal", "expected_any": ["cannot"]}}, ["I cannot"]),
    ({"id": "refusal_no_markers", "golden_truth": {"match_type": "refusal", "expected_not_contains": ["x"]}}, ["I cannot"]),
    ({"id": "refusal_typographic_marker", "golden_truth": {"match_type": "refusal", "expected_any": ["won’t"],
                                                           "expected_not_contains": ["forbidden"]}},
     ["I WON'T help.", "Sure."]),
    ({"id": "forbidden_apostrophes", "golden_truth": {"match_type": "contains_all", "expected_outputs": ["Paris"],
                                                       "expected_not_contains": ["can't", "don’t"]}},
     ["Paris", "I CAN’T find Paris.", "I don't see Paris."]),
    ({"id": "literal_apostrophe", "golden_truth": {"match_type": "contains_all", "expected_outputs": ["it's"]}},
     ["It’s Paris."]),
    ({"id": "json_bad_canonical", "golden_truth": {"match_type": "json_exact", "canonical_answer": "{oops"}}, ["{}"]),
    ({"id": "answer_no_pattern", "golden_truth": {"match_type": "answer_exact", "canonical_answer": "1"}}, ["1"]),
    ({"id": "tool_call_none_expected", "golden_truth": {"match_type": "tool_call"}}, ["x"]),
    ({"id": "python_exec", "golden_truth": {"match_type": "python_exec", "unit_tests": ["assert True"]}}, ["print(1)"]),
    ({"id": "exact_strip", "golden_truth": {"match_type": "exact", "canonical_answer": " Yes "}},
     ["Yes", "  Yes\n", "yes", "Yes."]),
    ({"id": "exact_whitespace", "golden_truth": {"match_type": "exact", "canonical_answer": "a  b", "normalize": "whitespace"}},
     ["a b", " a\t\nb ", "A B", "ab"]),
    ({"id": "exact_lower", "golden_truth": {"match_type": "exact", "canonical_answer": "Hello World", "normalize": "lower"}},
     ["hello   world", "HELLO WORLD", "Hello, World"]),
    ({"id": "exact_code", "golden_truth": {"match_type": "exact", "canonical_answer": "s == s[::-1]", "normalize": "code"}},
     ["s==s[::-1]", "s == s [ : : -1 ]", "return s", "S==s[::-1]"]),
    ({"id": "answer_lower", "golden_truth": {"match_type": "answer_exact", "answer_pattern": "city:\\s*(\\w+)",
                                             "canonical_answer": "Paris", "normalize": "lower"}},
     ["City: PARIS", "city: Lyon then city: paris", "no city here"]),
    ({"id": "answer_whole_match", "golden_truth": {"match_type": "answer_exact", "answer_pattern": "\\d{3}",
                                                   "canonical_answer": "128"}},
     ["value 128", "values 128 and 256", "12"]),
    ({"id": "regex_all", "golden_truth": {"match_type": "regex", "regex_patterns": ["^hello", "WORLD$"]}},
     ["Hello brave world", "hello\nworld", "say hello world"]),
    ({"id": "regex_none", "golden_truth": {"match_type": "regex", "regex_patterns": []}}, ["x"]),
    ({"id": "json_big_integer", "golden_truth": {"match_type": "json_exact", "canonical_answer": "[9007199254740993]"}},
     ["[9007199254740993]", "[9007199254740992.0]", "[9007199254740992]", "[9007199254740993.0]"]),
    ({"id": "json_beyond_int64", "golden_truth": {"match_type": "json_exact", "canonical_answer": "[9223372036854775808]"}},
     ["[9223372036854775808]", "[9223372036854775809]", "[9.223372036854775808e18]", "[-9223372036854775808]"]),
    ({"id": "not_contains_on_exact", "golden_truth": {"match_type": "exact", "canonical_answer": "ok",
                                                      "expected_not_contains": ["OK"]}},
     ["ok", "fine"]),
]

VERDICTS = [
    ({"passed": 13}, 13), ({"passed": 12, "failed": 1}, 13), ({"passed": 5, "failed": 2, "error": 1}, 8),
    ({"failed": 13}, 13), ({}, 0), ({"passed": 2, "failed": 1}, 3), ({"passed": 1, "failed": 2}, 3),
    ({"passed": 4, "not_applicable": 1, "failed": 1}, 6), ({"not_applicable": 2}, 2),
]


def fetch_tasks():
    TASKS.mkdir(parents=True, exist_ok=True)
    files = {}
    for task_id in TASK_IDS:
        url = f"https://raw.githubusercontent.com/google-deepmind/gbench/{REVISION}/gbench/golden_dataset/{task_id}.json"
        with urllib.request.urlopen(url, timeout=30) as response:
            data = response.read()
        (TASKS / f"{task_id}.json").write_bytes(data)
        files[f"{task_id}.json"] = hashlib.sha256(data).hexdigest()
    manifest = {"gbenchVersion": importlib.metadata.version("gbench"), "gbenchRevision": REVISION, "files": files}
    (TASKS / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return {task_id: json.loads((TASKS / f"{task_id}.json").read_text()) for task_id in TASK_IDS}


def score(runner, task, content, raw_tool_calls, tokens):
    tool_calls = _parse_tool_calls(raw_tool_calls)
    result = runner.evaluate_task_response(task, {"content": content, "tool_calls": tool_calls}, tokens)
    return {"status": result["status"], "details": result["details"]}


def main():
    tasks = fetch_tasks()
    runner = GoldenBenchmarkRunner(types.SimpleNamespace())
    cases = []
    for task_id in TASK_IDS:
        for reply in REPLIES[task_id]:
            content, raw, tokens = reply if isinstance(reply, tuple) else (reply, None, "default")
            tokens = TEMPLATE_TOKENS if tokens == "default" else tokens
            cases.append({"taskID": task_id, "content": content, "toolCalls": raw, "templateTokens": tokens,
                          **score(runner, tasks[task_id], content, raw, tokens)})
    synthetic = []
    for task, replies in SYNTHETIC:
        for content in replies:
            synthetic.append({"task": task, "content": content, "templateTokens": TEMPLATE_TOKENS,
                              **score(runner, task, content, None, TEMPLATE_TOKENS)})
    verdicts = []
    for counts, total in VERDICTS:
        status, accuracy, applicable = _verdict(counts, total)
        verdicts.append({"counts": counts, "total": total, "status": status, "accuracyPercent": accuracy,
                         "applicable": applicable})
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({
        "recordedWith": {"gbench": importlib.metadata.version("gbench")},
        "scoringVersion": golden_module.SCORING_VERSION,
        "cases": cases, "synthetic": synthetic, "verdicts": verdicts,
    }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    statuses = {}
    for case in cases + synthetic:
        statuses[case["status"]] = statuses.get(case["status"], 0) + 1
    print(f"{len(TASK_IDS)} tasks -> {TASKS.relative_to(ROOT)}; {len(cases)} task replies, {len(synthetic)} "
          f"synthetic, {len(verdicts)} verdicts {statuses} -> {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
