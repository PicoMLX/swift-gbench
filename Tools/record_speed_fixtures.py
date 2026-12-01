#!/usr/bin/env python3
"""Record serving-speed aggregation fixtures from the real Python gBench.

Run it with an interpreter that has gbench 0.5.0.post1 installed, for example Pico Server's
prepared benchmark runtime:

    <picoserver>/.build/benchmark-runtime/python/bin/python3.12 -I Tools/record_speed_fixtures.py

It builds synthetic measured iterations, in the shape gBench's remote streaming client returns
them, and passes them to gBench's own `_aggregate_serving_results`. It writes the inputs and
gBench's pooled row to Tests/GBenchTests/Fixtures/speed/aggregation.json; the Swift tests pool
the same inputs and compare. Development only; nothing here ships.
"""

import importlib.metadata
import json
from pathlib import Path
import random
import types

import numpy as np

from gbench.runners.serving import ServingBenchmarkRunner

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "Tests/GBenchTests/Fixtures/speed/aggregation.json"
OUTPUT_LENGTH = 256


def request(rng, usage="full", chunks=None, prompt=530):
    """One completed request: TTFT, inter-chunk gaps, end-to-end time and token counts."""
    chunks = chunks if chunks is not None else OUTPUT_LENGTH
    ttft = rng.uniform(60.0, 420.0)
    gaps = [rng.uniform(6.0, 32.0) for _ in range(max(0, chunks - 1))]
    e2el = ttft + sum(gaps) + rng.uniform(0.2, 4.0)
    usage_tokens = {"full": OUTPUT_LENGTH, "short": rng.randint(120, OUTPUT_LENGTH - 1),
                    "one": 1, "none": None}[usage]
    return {
        "ttftMs": ttft, "interTokenLatenciesMs": gaps, "e2elMs": e2el,
        "outputTokens": usage_tokens if usage_tokens is not None else chunks,
        "usageTokens": usage_tokens, "promptTokens": prompt if usage_tokens is not None else None,
    }


def iteration(requests, empty=0, failed=0, reasons=None, duration=None, rng=None):
    duration = duration if duration is not None else (sum(r["e2elMs"] for r in requests) / 1000.0 + 0.05)
    return {"requests": requests, "empty": empty, "failed": failed, "errorReasons": reasons or {},
            "durationSeconds": duration}


def as_gbench(it):
    """The dict gBench's remote client returns for one iteration (only the keys the
    aggregator reads)."""
    reqs = it["requests"]
    total_tokens = sum(r["outputTokens"] for r in reqs)
    prompts = [r["promptTokens"] for r in reqs if r["promptTokens"] is not None]
    dur = it["durationSeconds"]
    return {
        "raw_ttfts_ms": [r["ttftMs"] for r in reqs],
        "raw_itl_blocks_ms": [r["interTokenLatenciesMs"] for r in reqs],
        "raw_e2els_ms": [r["e2elMs"] for r in reqs],
        "output_lens": [r["outputTokens"] for r in reqs],
        "output_lens_usage": [r["usageTokens"] for r in reqs],
        "completed": len(reqs), "empty": it["empty"], "failed": it["failed"],
        "error_reasons": it["errorReasons"], "total": len(reqs) + it["empty"] + it["failed"],
        "duration": dur,
        "request_throughput": len(reqs) / dur if dur > 0 else 0.0,
        "output_throughput": total_tokens / dur if dur > 0 else 0.0,
        "input_length_actual": int(np.median(prompts)) if prompts else None,
    }


def scenarios():
    rng = random.Random(83)
    yield "per_token", [iteration([request(rng) for _ in range(12)])]
    yield "no_usage", [iteration([request(rng, "none", chunks=rng.randint(40, 256)) for _ in range(12)])]
    yield "mixed", [iteration(
        [request(rng) for _ in range(5)] + [request(rng, "short") for _ in range(3)]
        + [request(rng, "none", chunks=90) for _ in range(2)],
        empty=1, failed=1, reasons={"http_500": 1})]
    yield "short_replies", [iteration(
        [request(rng, "one", chunks=1), request(rng, "none", chunks=1), request(rng, "one", chunks=3)]
        + [request(rng) for _ in range(4)])]
    yield "two_iterations", [iteration([request(rng) for _ in range(12)]),
                             iteration([request(rng, "short") for _ in range(10)], empty=2)]
    yield "even_count", [iteration([request(rng) for _ in range(6)], failed=2,
                                   reasons={"timeout": 1, "http_503": 1})]
    yield "all_empty", [iteration([], empty=12, duration=1.5)]
    yield "no_success", [iteration([], failed=12, reasons={"ClientConnectorError": 12}, duration=0.4)]


def runner(n_iterations):
    self = ServingBenchmarkRunner.__new__(ServingBenchmarkRunner)
    self.config = types.SimpleNamespace(
        min_acceptable_cv_percent=10.0, dataset="random", input_lengths=[512],
        output_lengths=[OUTPUT_LENGTH], num_iterations=n_iterations, remote_endpoint="http://127.0.0.1:1/v1")
    self._stamp_server = lambda *args, **kwargs: None
    self._stamp_campaign = lambda *args, **kwargs: None
    self._get_output_path = lambda *args, **kwargs: OUTPUT.parent / ".scratch-row.json"
    return self


def latency(agg, name):
    if f"median_{name}_ms" not in agg:
        return None
    return {"count": agg[f"{name}_n"], "mean": agg[f"mean_{name}_ms"], "p50": agg[f"median_{name}_ms"],
            "p99": agg[f"p99_{name}_ms"]}


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    cases = []
    for name, iterations in scenarios():
        agg = runner(len(iterations))._aggregate_serving_results(
            [as_gbench(it) for it in iterations], types.SimpleNamespace(short_name="m", name="m"),
            types.SimpleNamespace(value="remote"), 1, multimodal=False)
        if agg.get("failed"):
            expected = {"error": agg["error"]}
        else:
            observed = agg.get("ignore_eos_observed")
            expected = {
                "completedRequests": agg["completed_requests"], "emptyRequests": agg["empty_requests"],
                "failedRequests": agg["failed_requests"], "errorReasons": agg["error_reasons"],
                "ttft": latency(agg, "ttft"), "tpot": latency(agg, "tpot"), "e2el": latency(agg, "e2el"),
                "tpotKind": agg["tpot_kind"], "outputTokenThroughput": agg["output_token_throughput"],
                "fullLengthReplies": None if observed is None else {"count": observed["n"], "of": observed["of"]},
                "inputLengthActual": agg.get("input_length_actual"),
                "outputLengthRealized": agg.get("output_length_realized"),
            }
        cases.append({"name": name, "iterations": iterations, "expected": expected})
    (OUTPUT.parent / ".scratch-row.json").unlink(missing_ok=True)
    OUTPUT.write_text(json.dumps({
        "recordedWith": {name: importlib.metadata.version(name) for name in ("gbench", "numpy")},
        "outputLength": OUTPUT_LENGTH, "cases": cases}, indent=1) + "\n")
    print(f"{len(cases)} cases -> {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
