# swift-gbench

An unofficial Swift port of the parts of Google DeepMind's
[gBench](https://github.com/google-deepmind/gbench) that Pico AI Server runs: the text-only
Golden Set health check and the single-stream serving-speed measurement. It is not affiliated
with or endorsed by Google, and its results are labelled as coming from this port.

Version 0.1.2 follows gBench 0.6.0 (revision `56b6a38`). Every ported file names the upstream
file it follows, and [PORTING.md](PORTING.md) lists each one with its last synced revision and
every deliberate difference.

## Status

| Part | State |
| --- | --- |
| Tokenizer loading, chat-template leak tokens, serving prompts | Ported, with parity tests |
| Serving-speed runner (streaming client, metrics, statistics) | Ported, with parity tests |
| Golden Set tasks and scorers | Ported, with parity tests |
| Golden Set health-check runner | Ported, with parity tests |

## Usage

```swift
import GBench

let tokenizer = try await BenchmarkTokenizer.load(folder: tokenizerFolder)

// Golden Set health check: 13 text cases, scored like gBench.
let health = try await HealthCheck(endpoint: URL(string: "http://127.0.0.1:8080/v1")!, apiKey: key,
                                   modelID: "my-model", tasks: GoldenTask.bundled(), tokenizer: tokenizer).run()
print(health.status, health.accuracyPercent ?? 0)

// Serving speed: 2 warmup requests, then 12 measured, 512 tokens in and 256 out.
let speed = try await SpeedTest(endpoint: URL(string: "http://127.0.0.1:8080/v1")!, apiKey: key,
                                modelID: "my-model", tokenizer: tokenizer).run()
print(speed.ttft.p50, speed.tpot?.p50 ?? 0)
```

## Requirements

Swift 6.2 tools, macOS 15 or iOS 18. The only dependency is `Tokenizers` from
[swift-transformers](https://github.com/huggingface/swift-transformers).

## Tests

```bash
swift test
```

The parity tests compare this package with what the real Python gBench computed for three
tokenizers (Qwen 3, Llama 3.2, Gemma 3). The first run downloads those tokenizers from
huggingface.co at pinned revisions, checks each file's SHA-256 and keeps them in
`.build/tokenizer-cache` (or `GBENCH_TOKENIZER_CACHE`).

## Updating the fixtures

The checked-in fixtures come from Python. To record them again, use an interpreter with
gbench 0.6.0, transformers 5.15.1, tokenizers 0.22.2 and numpy 1.26.4 installed.

```bash
HF_HUB_DISABLE_XET=1 <python> -I Tools/record_fixtures.py
```

```bash
<python> -I Tools/export_tokenizer_defaults.py
```

```bash
<python> -I Tools/record_speed_fixtures.py
```

```bash
<python> -I Tools/record_golden_fixtures.py
```

```bash
HF_HUB_DISABLE_XET=1 <python> -I Tools/record_health_check_fixtures.py
```

`record_golden_fixtures.py` also downloads the Golden Set tasks into
`Sources/GBench/Resources/GoldenSet`. Run it before recording the health checks.
`export_tokenizer_defaults.py` regenerates `Sources/GBench/TokenizerClassDefaults.swift` from transformers.

## License

Apache-2.0, like gBench. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
