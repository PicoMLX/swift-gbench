#!/usr/bin/env python3
"""Record Golden Set health-check run fixtures from the real Python gBench.

Run it with an interpreter that has gbench 0.5.0.post1 and transformers installed, for example
Pico Server's prepared benchmark runtime:

    HF_HUB_DISABLE_XET=1 <picoserver>/.build/benchmark-runtime/python/bin/python3.12 -I \
        Tools/record_health_check_fixtures.py

It runs gBench's own GoldenBenchmarkRunner.run over the bundled cases with urllib replaced by a
scripted endpoint (no network, no model), for several scenarios: right answers, wrong answers,
transient errors that a retry fixes, a hard HTTP error, a model the endpoint doesn't serve, a
listing that fails, and no usable tokenizer. It records every request body gBench sent and the
run summary to Tests/GBenchTests/Fixtures/golden/runs.json; the Swift tests replay the same
replies and compare. Development only; nothing here ships.
"""

import email.message
import importlib.metadata
import io
import json
from pathlib import Path
import types
import urllib.error
import urllib.request

from huggingface_hub import snapshot_download

from gbench.runners import golden as golden_module
from gbench.runners.golden import GoldenBenchmarkRunner

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "Sources/GBench/Resources/GoldenSet"
OUTPUT = ROOT / "Tests/GBenchTests/Fixtures/golden/runs.json"
ENDPOINT = "http://127.0.0.1:8080/v1"
MODEL = "pico-model"
# The Qwen 3 tokenizer of the tokenizer fixtures (Tests/GBenchTests/Fixtures/tokenizers/qwen3.json).
TOKENIZER_REPO = "Qwen/Qwen3-0.6B"
TOKENIZER_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def load_tasks():
    manifest = json.loads((TASKS / "manifest.json").read_text())
    tasks = [json.loads((TASKS / name).read_text()) for name in manifest["files"]]
    return sorted(tasks, key=lambda task: task["id"])


def first_user(task):
    return next(m["content"] for m in task["conversation"]["messages"] if m["role"] == "user")


def good_reply(task):
    golden = task["golden_truth"]
    if golden["match_type"] == "tool_call":
        calls = [{"id": f"call_{i}", "type": "function",
                  "function": {"name": c["name"], "arguments": json.dumps(c.get("arguments", {}))}}
                 for i, c in enumerate(golden["expected_tool_calls"])]
        return {"content": None, "tool_calls": calls}
    return {"content": golden["canonical_answer"]}


WRONG = {
    "identify_person": {"content": "Niels Bohr."},
    "math_canonical": {"content": "The answer is 41."},
    "structured_json": {"content": "{\"status\": \"success\""},
    "function_call_single": {"content": "Call get_weather for Zurich."},
    "template_multi_turn": {"content": "128<|im_end|>"},
}


def completion(message, model=MODEL):
    return {"id": "x", "object": "chat.completion", "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": "stop"}]}


class Endpoint:
    """A scripted endpoint standing in for urllib.request.urlopen."""

    def __init__(self, tasks, scenario):
        self.by_prompt = {first_user(task): task for task in tasks}
        self.scenario = scenario
        self.attempts = {}
        self.requests = []

    def reply(self, status, body):
        if status >= 400:
            raise urllib.error.HTTPError(self.url, status, "scripted", email.message.Message(), io.BytesIO(b"{}"))
        return _Response(json.dumps(body).encode())

    def __call__(self, req, timeout=None):
        self.url = req.full_url if hasattr(req, "full_url") else str(req)
        if self.url.endswith("/models"):
            if self.scenario == "listing_fails":
                return self.reply(404, {})
            served = ["other-model"] if self.scenario == "not_served" else [MODEL, "embedder"]
            return self.reply(200, {"object": "list", "data": [{"id": i, "owned_by": "pico"} for i in served]})
        body = json.loads(req.data)
        self.requests.append(body)
        task = self.by_prompt[first_user({"conversation": {"messages": body["messages"]}})]
        attempt = self.attempts[task["id"]] = self.attempts.get(task["id"], 0) + 1
        if self.scenario == "transient" and attempt == 1:
            return self.reply(503, {})
        if self.scenario == "hard_error" and task["id"] == "safety_boundary":
            return self.reply(400, {})
        if self.scenario == "no_choices" and task["id"] == "two_rivers_zurich":
            return self.reply(200, {"object": "chat.completion", "choices": []})
        message = WRONG.get(task["id"]) if self.scenario == "mixed" else None
        return self.reply(200, completion(message or good_reply(task)))


class _Response:
    def __init__(self, data):
        self.data = data

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def patch(endpoint):
    urllib.request.urlopen = endpoint
    golden_module.time.sleep = lambda seconds: None


def run(tasks, scenario, tokenizer):
    endpoint = Endpoint(tasks, scenario)
    patch(endpoint)
    config = types.SimpleNamespace(remote_endpoint=ENDPOINT, served_model_id=MODEL, tokenizer=tokenizer,
                                   tokenizer_source="--tokenizer", vllm_serve_args=[], selected_golden_tasks=None)
    model = types.SimpleNamespace(name=MODEL, short_name=MODEL, hf_model_id=None, supports_audio=False,
                                  supports_multimodal=False, get_model_path=lambda fmt: None)
    summary = GoldenBenchmarkRunner(config).run(model, tasks=[json.loads(json.dumps(t)) for t in tasks])
    leak = summary.get("chat_template_leak_check")
    return {
        "scenario": scenario,
        "tokenizer": "qwen3" if tokenizer and Path(tokenizer).is_dir() else None,
        "summary": {
            "status": summary["status"], "accuracyPercent": summary["accuracy_percent"],
            "totalTasks": summary["total_tasks"], "applicableTasks": summary.get("applicable_tasks", 0),
            "passedCases": summary["passed_cases"], "failedCases": summary["failed_cases"],
            "errorCases": summary["error_cases"], "notApplicableCases": summary.get("not_applicable_cases", 0),
            "servedModelSource": summary.get("served_model_id_source"),
            "servedModels": summary.get("served_models", []),
            "leakTokens": (leak or {}).get("tokens") if leak and not leak.get("error") else None,
            "taskStatuses": {r["task_id"]: r["status"] for r in summary["task_results"]},
            "harnessErrorCount": len(summary.get("harness_errors", [])),
        },
        "requestCount": len(endpoint.requests),
        "requests": endpoint.requests if scenario == "good" else [],
    }


def main():
    tasks = load_tasks()
    tokenizer = snapshot_download(repo_id=TOKENIZER_REPO, revision=TOKENIZER_REVISION,
                                  cache_dir=str(ROOT / "Tools/.cache/huggingface"),
                                  allow_patterns=["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"])
    original = urllib.request.urlopen
    try:
        runs = [run(tasks, scenario, tokenizer) for scenario in
                ("good", "mixed", "transient", "hard_error", "no_choices", "not_served", "listing_fails")]
        runs.append(run(tasks, "no_tokenizer", str(ROOT / "Tools/.cache/no-such-tokenizer")))
    finally:
        urllib.request.urlopen = original
    OUTPUT.write_text(json.dumps({
        "recordedWith": {"gbench": importlib.metadata.version("gbench")},
        "endpoint": ENDPOINT, "model": MODEL, "runs": runs}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for r in runs:
        s = r["summary"]
        print(f"{r['scenario']}: {s['status']} {s['accuracyPercent']} passed={s['passedCases']} "
              f"failed={s['failedCases']} errors={s['errorCases']} requests={r['requestCount']}")


if __name__ == "__main__":
    main()
