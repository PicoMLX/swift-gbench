# Porting notes

The port follows gBench 0.6.0, revision
[`56b6a38`](https://github.com/google-deepmind/gbench/tree/56b6a388cdc9b1e49fb4712252426aaca90818ef),
and transformers 5.15.1 for tokenizer behaviour. The parity tests compare Swift with Python
using the recorded fixtures in `Tests/GBenchTests/Fixtures`.

The table tracks the last revision ported for each component. Parts marked `d3e4283` are
unchanged in the paths this port uses. Re-recording the fixtures with 0.6.0 reproduced
the same serving prompts, token IDs and speed metrics as 0.5.0.post1.

## Ported files

| Upstream | Swift | Synced to |
| --- | --- | --- |
| `gbench/runners/golden.py`: `chat_template_tokens` | `ChatTemplateTokens.swift` | `d3e4283` |
| `gbench/runners/golden.py`: `_chat_template_texts` | `BenchmarkTokenizer.swift` (`chatTemplates`) | `d3e4283` |
| `gbench/runners/perf_payload.py`: `PayloadFactory.nonce`, `PayloadFactory.filler_prompt` | `SpeedPrompt.swift` | `d3e4283` |
| `gbench/runners/serving.py`: `PASSAGE`, `_text_prompt_parts` | `SpeedPrompt.swift` | `d3e4283` |
| `gbench/runners/serving.py`: the remote text path of `_run_text_serving_benchmark`, `_run_benchmark_async`, `_extra_body`, `no_think_fields`, `NOTHINK_SYSTEM` | `SpeedTest.swift` | `d3e4283` |
| `gbench/runners/serving.py`: `_extract_raw_samples`, `_aggregate_serving_results` (the fields listed in `SpeedResult`) | `SpeedResult.swift` | `d3e4283` |
| `gbench/analysis/perf_method.py`: `per_token_tpot_ms` | `SpeedResult.swift` | `d3e4283` |
| `gbench/analysis/statistics.py`: `summarize_latency_metric` (mean, p50, p99) | `SpeedResult.swift`, `Statistics.swift` | `d3e4283` |
| `gbench/utils/endpoint.py`: `normalize_endpoint`, `list_served_models`; `endpoint_auth_headers` | `Endpoint.swift` | `d3e4283` |
| `gbench/runners/golden.py`: `evaluate_task_response`, the `_match_*` scorers, `_fold_markers`, `_normalize`, `_extract_answer`, `_extract_json_value`, `_parse_tool_calls`, `_argument_equal`, `_tool_call_matches`, `_verdict` | `GoldenScoring.swift` | `56b6a38`, `SCORING_VERSION` 5 |
| `gbench/runners/golden.py`: `run`, `_query_remote_endpoint`, `_format_messages` (text), `_request_json`, `_resolve_model_id`, `_template_leak_tokens`; `gbench/core/config.py`: `match_served_model` (with `--served-model-id`) | `HealthCheck.swift` | `d3e4283` |
| Python `json.loads`, `JSONDecoder.raw_decode` and `==` on decoded values | `JSONValue.swift` | Python 3.12 |
| `gbench/golden_dataset/*.json`: the 13 text cases that don't execute code | `Resources/GoldenSet` (unmodified) | `56b6a38` |
| transformers `AutoTokenizer`: `all_special_tokens`, `get_added_vocab`, chat template loading | `BenchmarkTokenizer.swift` | 5.15.1 |
| transformers tokenizer class defaults and model-type mapping | `TokenizerClassDefaults.swift` (generated) | 5.15.1 |

## Deliberate differences

- **Nonce code and passage rotation.** Upstream hashes the nonce code with BLAKE2b and draws
  the rotation from numpy's PCG64 generator. The port uses SHA-256 for both. Every run draws a
  fresh random salt, so prompts never repeat in either implementation, and the prompt's shape
  is unchanged. The parity tests feed Python's nonce and rotation into the Swift builder and
  require the same text and token IDs.
- **Tokenizer metadata.** swift-transformers 1.4 keeps special tokens, added tokens and the
  tokenizer config internal. `BenchmarkTokenizer` reads them from the tokenizer folder's files
  instead, following transformers 5.15.1, including the per-class default special tokens
  (for example `GemmaTokenizer`'s `<mask>`). Tokenizers that need remote code are not
  supported.
- **Speed requests run one at a time.** Upstream gathers them under a semaphore of the batch
  size, which is 1 for Pico's profile; the port has no concurrency setting.
- **Speed result fields.** The port reports what a speed report needs: request counts and
  failure reasons, mean/p50/p99 of TTFT, TPOT and end-to-end latency, `tpot_kind`, output
  throughput, `ignore_eos_observed`, and the realized input and output lengths. Not ported:
  bootstrap confidence intervals, tail-validity flags, p95 and p99.9, ITL summaries, CV and
  repeatability checks, `/metrics` cache counters, in-flight and event-loop diagnostics.
- **Failure reasons** for transport errors name the Swift error type (`URLError`) where
  upstream names the aiohttp exception. `http_<status>` and `timeout` are the same.
- **Streaming errors.** An explicit SSE error marks the request as failed and excludes any
  partial output from the latency and throughput samples. The runner records `stream_error`
  without storing the server's error text.
- **JSON response limits.** The model listing and non-streamed completions accept up to 1 MiB
  of response data. The Golden Set parser accepts up to 128 nested objects and arrays, including
  in model replies and serialized tool arguments. Limits and malformed completion envelopes
  are harness errors. Null message content is valid for tool calls.
- **`python_exec` cases** are an error: the port never runs generated code. Pico never ran them.
- **Scoring details** (the human-readable `details` text) are written by the port; statuses
  and the run verdict are what the parity tests pin.
- **Regular expressions** in cases run on `NSRegularExpression` (ICU) with Python's flags. The
  bundled cases' patterns behave the same in both; a future case with Python-only syntax would
  need a look. The `code` normalization's `\w` follows ICU, which also counts combining marks.
- **JSON object keys** compare with Swift's string equality (canonical equivalence), values
  with Python's `==` (code points). A lone `\uD800`-style surrogate, which Python keeps,
  becomes U+FFFD.
- **Both profiles always name their model** (gBench's `--served-model-id`, as Pico passes it):
  the endpoint must list it, or the run is a harness error; an unreadable listing falls back
  to the given ID. Upstream's candidate matching for runs without that flag isn't ported.
- **The leak check takes a loaded tokenizer.** Upstream loads it by repository or folder name;
  here the caller passes `BenchmarkTokenizer`, or nil, which makes the leak-checking cases
  harness errors as upstream's failed load does. Harness error messages are the port's own.
- **Cases with media** are harness errors; the bundled cases have none.
- **Not ported:** `random_token_prompt` and `decode_to_target_len` (only used against a local
  vLLM server), multimodal payloads, and `template_literal_delimiters` (only used when gBench
  launches the server with its own `--chat-template`).

## Kept as upstream does it

- Scoring version 5 treats U+2018, U+2019, U+02BC and U+FF07 as ASCII apostrophes in
  refusal and forbidden markers and the text checked against them. Other matching rules
  keep their original punctuation semantics. See [gBench #13](https://github.com/google-deepmind/gbench/pull/13).
- Stream lines split on `\n` only, as aiohttp splits them, not on every Unicode line separator.
- numpy's percentile interpolation, including its two-sided formula; `int(np.median)` truncation.

- Serving prompts are not always exactly the planned length. When eight budget corrections
  don't settle, upstream sends the last attempt: some Llama 3 and Qwen 3 prompts are 511 or 513
  tokens instead of 512. The port reproduces this, and the fixtures include such prompts.
