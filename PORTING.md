# Porting notes

The port follows gBench 0.5.0.post1, revision
[`d3e4283`](https://github.com/google-deepmind/gbench/tree/d3e4283162d6c34353fa933284135d2a7ef3b9fe),
and transformers 5.15.1 for tokenizer behaviour (the versions Pico Server's Python runtime
pinned). Python is the reference: the fixtures in `Tests/GBenchTests/Fixtures` are recorded from
it, and the parity tests must pass before a change lands.

## Ported files

| Upstream | Swift | Synced to |
| --- | --- | --- |
| `gbench/runners/golden.py`: `chat_template_tokens` | `ChatTemplateTokens.swift` | `d3e4283` |
| `gbench/runners/golden.py`: `_chat_template_texts` | `BenchmarkTokenizer.swift` (`chatTemplates`) | `d3e4283` |
| `gbench/runners/perf_payload.py`: `PayloadFactory.nonce`, `PayloadFactory.filler_prompt` | `SpeedPrompt.swift` | `d3e4283` |
| `gbench/runners/serving.py`: `PASSAGE`, `_text_prompt_parts` | `SpeedPrompt.swift` | `d3e4283` |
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
- **Not ported:** `random_token_prompt` and `decode_to_target_len` (only used against a local
  vLLM server), multimodal payloads, and `template_literal_delimiters` (only used when gBench
  launches the server with its own `--chat-template`).

## Kept as upstream does it

- Serving prompts are not always exactly the planned length. When eight budget corrections
  don't settle, upstream sends the last attempt: some Llama 3 and Qwen 3 prompts are 511 or 513
  tokens instead of 512. The port reproduces this, and the fixtures include such prompts.
