#!/usr/bin/env python3
"""Record tokenizer parity fixtures from the real Python gBench.

Run it with an interpreter that has gbench 0.5.0.post1 and transformers installed, for
example PicoServer's prepared benchmark runtime:

    HF_HUB_DISABLE_XET=1 <picoserver>/.build/benchmark-runtime/python/bin/python3.12 -I \
        Tools/record_fixtures.py

For each tokenizer it downloads the tokenizer files at a pinned revision, loads them with
transformers' AutoTokenizer exactly as gBench does, and writes
Tests/GBenchTests/Fixtures/tokenizers/<slug>.json with what gBench computes:

* the special tokens, added tokens and chat-template tokens of the Golden Set leak check;
* the serving prompts of a run (2 warmup and 12 measured requests, 512 input and 256 output
  tokens), with the nonce and rotation each one used and its token IDs;
* encode/decode round trips of a few strings.

The Swift tests rebuild the same values from the same files and compare. This tool is for
development only; nothing here ships.
"""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import types

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from gbench.runners.golden import chat_template_tokens
from gbench.runners.perf_payload import PayloadFactory
from gbench.runners.serving import ServingBenchmarkRunner

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "Tests/GBenchTests/Fixtures/tokenizers"

# Three model families Pico serves. Qwen's original repository stands in for a tokenizer
# override (a repository other than the model's own); the other two are MLX conversions.
TOKENIZERS = [
    {"slug": "qwen3", "repo": "Qwen/Qwen3-0.6B"},
    {"slug": "llama3", "repo": "mlx-community/Llama-3.2-1B-Instruct-4bit"},
    {"slug": "gemma3", "repo": "mlx-community/gemma-3-1b-it-4bit"},
]

# The tokenizer files Pico's adapter downloads, plus transformers' template folder.
ALLOW_PATTERNS = [
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
    "vocab.json", "vocab.txt", "merges.txt", "tokenizer.model", "spiece.model",
    "chat_template.jinja", "additional_chat_templates/*.jinja",
]

# Pico's speed profile: GBENCH_PERF_SEED=42, --input-lengths 512 --output-lengths 256,
# 12 measured prompts after a warmup of min(2, 12) requests.
SEED = 42
SALT = "0123456789abcdef"
PLANNED_LENGTH = 512
OUTPUT_LENGTH = 256
REQUESTS = [("serving_warmup", 2), ("serving", 12)]

ROUNDTRIPS = [
    "Hello, world! It's 3.14 -- naive cafe.",
    "naïve café — “quoted” ✓ 你好 \U0001F600",
    "  leading and trailing spaces  ",
    "line one\nline two\n\n\ttabbed",
]


def snapshot(repo: str, cache: Path) -> Path:
    return Path(snapshot_download(repo_id=repo, cache_dir=str(cache), allow_patterns=ALLOW_PATTERNS))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(spec: dict, cache: Path) -> dict:
    folder = snapshot(spec["repo"], cache)
    revision = folder.name  # snapshots/<commit sha>
    files = sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())
    tokenizer = AutoTokenizer.from_pretrained(str(folder), local_files_only=True, trust_remote_code=False)

    def ids(text: str) -> list:
        return list(tokenizer(text, add_special_tokens=False).input_ids)

    leak = chat_template_tokens(tokenizer)

    passage = ServingBenchmarkRunner.PASSAGE
    _, directive = ServingBenchmarkRunner._text_prompt_parts(types.SimpleNamespace(PASSAGE=passage), OUTPUT_LENGTH)
    word_count = len(passage.split())
    factory = PayloadFactory(seed=SEED, salt=SALT)
    factory.new_call()
    prompts = []
    for phase, count in REQUESTS:
        for index in range(count):
            # filler_prompt draws its rotation from this generator (one fresh draw per request).
            rotation = int(factory.rng("rot", phase, 0, 0, index).integers(0, max(1, word_count)))
            text, mismatch = factory.filler_prompt(tokenizer, PLANNED_LENGTH, passage, phase, 0, 0, index,
                                                   suffix=directive)
            prompts.append({
                "phase": phase, "rep": 0, "point": 0, "index": index,
                "nonce": factory.nonce(phase, 0, 0, index), "rotation": rotation,
                "text": text, "mismatch": mismatch, "ids": ids(text),
            })

    roundtrips = []
    for text in ROUNDTRIPS + [passage, directive]:
        encoded = ids(text)
        roundtrips.append({"text": text, "ids": encoded, "decoded": tokenizer.decode(encoded)})

    return {
        "slug": spec["slug"],
        "repo": spec["repo"],
        "revision": revision,
        "files": [{"path": path, "sha256": sha256(folder / path)} for path in files],
        "recordedWith": {name: importlib.metadata.version(name) for name in ("gbench", "transformers", "tokenizers")},
        "tokenizerClass": type(tokenizer).__name__,
        "specialTokens": list(tokenizer.all_special_tokens),
        "addedTokens": list(tokenizer.get_added_vocab().keys()),
        "leakCheck": {
            "tokens": leak["tokens"],
            "excluded": leak["excluded"],
            "chatTemplateFound": leak["chat_template_found"],
        },
        "plannedLength": PLANNED_LENGTH,
        "outputLength": OUTPUT_LENGTH,
        "directive": directive,
        "prompts": prompts,
        "roundtrips": roundtrips,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=ROOT / "Tools/.cache/huggingface")
    parser.add_argument("slugs", nargs="*", help="record only these tokenizers")
    args = parser.parse_args()
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for spec in TOKENIZERS:
        if args.slugs and spec["slug"] not in args.slugs:
            continue
        fixture = record(spec, args.cache)
        path = FIXTURES / (spec["slug"] + ".json")
        path.write_text(json.dumps(fixture, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{spec['slug']}: {spec['repo']}@{fixture['revision'][:8]}, {len(fixture['prompts'])} prompts, "
              f"{len(fixture['leakCheck']['tokens'])} leak tokens -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
