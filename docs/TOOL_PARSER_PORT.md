# DeepSeek V4.1 tool parser port for vLLM PRs #75792 and #73873

This port targets the parser package in `dsv41-flash-exl3-sm121:e23-1214`
(vLLM `0.1.dev20904+g179dd0fa9`, FlashInfer `0.6.18`). The original
2026-12-19 checks ran in disposable CPU-only containers. They establish
parser behavior independently of model generation.

## Upstream sources and pins

| Change | URL | Base commit | Head commit | License |
| --- | --- | --- | --- | --- |
| PR #75792, pass `ToolCallSlot` to arg conversion so parallel calls use their own schema | https://github.com/vllm-project/vllm/pull/75792 | `1d65a268ae975eaa583ec3c38eeb482ffff75247` | `5ca00bf9cf53239bb95a3568bef2c8badf017df7` | Apache-2.0 |
| PR #73873, guard orphan genuine-token DSML tool markup in DeepSeek-V4.1 | https://github.com/vllm-project/vllm/pull/73873 | `324d14dd3d6292bfeffeb6e955b38fc1a4cc5389` | `5cce60f84f11e296cc4c435eddca97a7338c63e7` | Apache-2.0 |
| Issue #73872, orphan DSML closers leak into content with `finish_reason=stop` | https://github.com/vllm-project/vllm/issues/73872 | n/a | n/a | n/a |

Ritish017 authored PR #75792. RedHeartSecretMan's PR #73873 includes
[the orphan guard](https://github.com/vllm-project/vllm/commit/f33849b180ae86df42d4ac764048617108253cdc)
and [the legacy parser compatibility change](https://github.com/vllm-project/vllm/commit/5cce60f84f11e296cc4c435eddca97a7338c63e7).
Both PRs and issue #73872 were open when this port was written.

The original recipe code is MIT. The vLLM portions of
[`parser_toolcalls.py`](../docker/patch/parser_toolcalls.py) and its
[regression tests](../tests/test_parser_toolcalls.py) retain their
[Apache-2.0 license](../LICENSES/Apache-2.0.txt).
[NOTICE](../NOTICE) section 2 and the [recipe credits](../README.md#licenses-and-credits)
record the upstream revisions.

## What the installed image was missing

* `vllm/parser/deepseek_v4.py:245-252` in the image defines `_convert_args`
  and resolves the tool name with
  `next((s.name for s in self._tool_slots if s.args == raw_args), None)`.
  When two parallel calls have identical raw argument text, the second call
  resolves to the first slot's tool and is unwrapped with the wrong schema.
  `vllm/parser/deepseek_v32.py:128-133` has the same lookup.
* `vllm/parser/deepseek_v41.py:17-58` in the image has only the canonical
  `<｜DSML｜ calls>` and `</｜DSML｜ calls>` terminals. It has no wrapper
  variants, no `orphan_guard_token`, no absorb/error terminal sets, and no
  `TOOL_BETWEEN` absorb transitions.
* `vllm/parser/engine/streaming_parser_engine.py:397-469` in the image has no
  genuine-token orphan check. A `transition is None` terminal is emitted as
  content, so genuine `｜DSML｜` (token 128825) closers and headless parameters
  leak into content with `finish_reason=stop`.
* `vllm/parser/engine/parser_engine.py` has no `_convert_slot_args`. The
  converter is called directly at lines 961, 997, and 1049.
* `vllm/parser/abstract_parser.py:603-629` and `:808-823` in the image do not
  pass content token IDs into `extract_tool_calls`, and the `ParserEngine`
  has no `find_reasoning_end`.
* `vllm/exceptions.py` in the image has no `RetryableRequestError` (upstream
  adds it as a `GenerationError` subclass with HTTP 503).

## What was ported

The recipe's `docker/patch/sitecustomize.py` registers one `_on_import`
hook per target vLLM module. These hooks apply `parser_toolcalls.py` in
memory without rewriting installed parser files. The parser patch has
no environment setting of its own.

### PR #75792

`ParserEngine._convert_slot_args(slot, raw_args, partial)` selects the
schema from the active slot. The patch calls this method in
`_compute_arg_delta`, `_flush_arg_converter` and `_build_extracted_result`.
`DeepSeekV4Parser` and `DeepSeekV32Parser` override it.
`DeepSeekV41Parser` inherits the V4 override.

### PR #73873 and issue #73872

- The patch adds `RetryableRequestError(GenerationError)` to
  `vllm.exceptions` with `status_code = 503`.
- `ParserEngineConfig` gets class defaults for `orphan_guard_token`,
  `absorb_reasoning_terminals` and `orphan_tool_error_terminals`.
  DeepSeek V4.1 uses the `｜DSML｜` token as the guard.
- `StreamingParserEngine` tracks token windows and bulk offsets.
  `_is_genuine_orphan_terminal` distinguishes structural tokens from
  ordinary BPE quotations. Configured state transitions take precedence.
  For otherwise unmatched structural tokens, the parser absorbs
  `PARAM_CLOSE`, `INVOKE_END` and `TOOL_END` in `REASONING` and after
  a prior tool in `TOOL_PREAMBLE`. With tools enabled and
  `tool_choice != "none"`, the remaining orphan closers and
  `PARAM_START` raise a retryable 503 in `CONTENT`, `TOOL_PREAMBLE`
  and `TOOL_BETWEEN`.
- `terminals_from_literals` accepts tuples of spellings, including
  spaced and unspaced `tool_calls` and `tool_call` wrappers.
- In `TOOL_BETWEEN` the V4 parser absorbs `INVOKE_END` and
  `PARAM_CLOSE`. The port also adds four prerequisite transitions
  present in the base of PR #73873.

  | State | Terminal | Next state |
  |---|---|---|
  | `CONTENT` | `INVOKE_PREFIX` | `TOOL_NAME` |
  | `TOOL_ARGS` | `TOOL_END` | `TOOL_BETWEEN` |
  | `TOOL_BETWEEN` | `TOOL_END` | `TOOL_BETWEEN` |
  | `TOOL_BETWEEN` | `TOOL_START` | `TOOL_PREAMBLE` |

- For non-streaming requests, `ParserEngine.find_reasoning_end` and
  `ParserEngineReasoningAdapter.find_reasoning_end` use a `ReasoningEnd`
  tuple. `ParserEngine.extract_tool_calls_from_content` and
  `DelegatingParser`'s `parse`, `extract_tool_calls` and
  `_extract_tool_calls` carry `content_token_ids`.
  `ParserEngineToolAdapter.extract_tool_calls` accepts `model_output_token_ids`.
- The second commit adds the same argument to
  `K2HorizonToolParser.extract_tool_calls` and
  `MiniCPM5XMLToolParser.extract_tool_calls`. Both accept and ignore it
  for compatibility. The image's MiniCPM5XML parser does not use
  `engine_based_streaming`.

## Test commands inside the image

Run each block from the recipe root with the e23 image available locally.
Each command holds the shared lab lock. No GPU access is needed.
When vLLM is absent on the host, the test module reports a skip. Only an
in-image run exercises the parser in this recipe.

### Stock parser with the runtime hooks disabled

The unpatched control is expected to fail the regression cases.

```bash
flock /tmp/inference-hillclimb.lock docker run --rm --runtime runc --network none \
  -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -e VLLM_TARGET_DEVICE=cpu \
  -e DSV41_SKIP_SITECUSTOMIZE=1 \
  -v "$PWD/docker/patch:/opt/dsv41-patch:ro" \
  -v "$PWD/docker/patch/sitecustomize.py:/usr/lib/python3.12/sitecustomize.py:ro" \
  -v "$PWD/tests/test_parser_toolcalls.py:/tests/test_parser_toolcalls.py:ro" \
  --entrypoint /bin/bash dsv41-flash-exl3-sm121:e23-1214 \
  -lc 'cd /tests && python3 -m pytest -q -p no:cacheprovider test_parser_toolcalls.py --tb=no'
```

### Parser with the recipe hooks enabled

```bash
flock /tmp/inference-hillclimb.lock docker run --rm --runtime runc --network none \
  -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -e VLLM_TARGET_DEVICE=cpu \
  -v "$PWD/docker/patch:/opt/dsv41-patch:ro" \
  -v "$PWD/docker/patch/sitecustomize.py:/usr/lib/python3.12/sitecustomize.py:ro" \
  -v "$PWD/tests/test_parser_toolcalls.py:/tests/test_parser_toolcalls.py:ro" \
  --entrypoint /bin/bash dsv41-flash-exl3-sm121:e23-1214 \
  -lc 'cd /tests && python3 -m pytest -q -p no:cacheprovider test_parser_toolcalls.py --tb=short'
```

### Check hook engagement directly

```bash
flock /tmp/inference-hillclimb.lock docker run --rm --runtime runc --network none \
  -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= -e VLLM_TARGET_DEVICE=cpu \
  -v "$PWD/docker/patch:/opt/dsv41-patch:ro" \
  -v "$PWD/docker/patch/sitecustomize.py:/usr/lib/python3.12/sitecustomize.py:ro" \
  --entrypoint /bin/bash dsv41-flash-exl3-sm121:e23-1214 \
  -lc 'python3 -c "import vllm.parser.deepseek_v41 as m; c=m.deepseek_v41_config(); print(getattr(c, \"orphan_guard_token\", None)); print(c.terminals[\"TOOL_START\"][:2])"'
```

The direct probe logged `dsv41-patch ok parser_toolcalls_*: armed` for
exceptions, lexer, config, streaming, engine, abstract, v4, and v41 as each
module was imported, and printed guard `｜DSML｜` with the canonical plus
`<｜DSML｜ tool_calls>` terminal spellings. The pytest run also imports the
adapters and V3.2 parser, exercising the adapters and v32 hooks.

The original host-side checks also passed 13 sitecustomize tests,
three e23 patch tests, four site gate tests and the patch compile check.
At the time, the environment audit flagged `DSV41_ASYNC_SCHEDULING` and
`DSV41_VL_MODEL_LOCK`. The [recipe operations tests](../tests/test_recipe_ops.py)
now account for the argv scheduling option and the container-internal lock.

## Original in-image results on 2026-12-19

| Group | Tests | Before (stock parser) | After (patch mounted) |
| --- | --- | --- | --- |
| #75792 identical raw args (V4.1 stream + engine, V3.2 engine) | 3 | fail | pass |
| #73873 genuine-token orphan DSML (4 raw shapes x 3 chunk sizes, stream + parse) | 12 | fail (markup leaks, no 503) | pass |
| #73873 drifted wrapper variants (4 wrapper pairs x 3 chunk sizes) | 12 | fail (closers/opener leak) | pass |
| #73873 stray closers in reasoning and after a valid call | 1 | fail | pass |
| Retryable error maps to HTTP 503 | 1 | fail (class missing) | pass |
| Legacy engine-based parser accepts `model_output_token_ids` | 1 | fail | pass |
| #73873 plain BPE DSML prose stays verbatim | 3 | pass | pass |
| #73873 orphan DSML ignored with tools disabled / `tool_choice="none"` | 1 | pass | pass |
| Valid parallel calls across thinking/special-token/chunk combinations | 12 | pass | pass |
| **Total** | **46** | **30 failed, 16 passed** | **46 passed** |

The plain BPE prose and valid-call cases are positive controls and pass both
before and after. The after run raises `RetryableRequestError` with
`status_code == 503` from both streaming and non-streaming parse paths. The
503 mapping test confirms `create_error_response` returns `error.code == 503`.

## Known gaps and behavior changes

1. **Post-call text is discarded.** After `</｜DSML｜ calls>`, the
   parser stays in `TOOL_BETWEEN`. This absorbs redundant closing
   tokens after a valid call and avoids a false 503. It also drops
   trailing text that the stock parser returned as content. A genuine
   `INVOKE_PREFIX` in `CONTENT` now starts a tool call.
2. **Coverage is specific to the two regressions.** The full upstream
   `tests/parser/engine/test_deepseek_v41.py` requires APIs absent from
   this image, including `set_prompt_token_ids`, `arg_value_extender`,
   `ToolCallBodyCollection` and newer reasoning helpers.
3. **MinimaxM3 is absent.** This image predates
   `vllm/parser/minimax_m3.py`, so that part of PR #75792 has no target.
4. **Legacy parser coverage is limited.** The suite checks the
   `K2HorizonToolParser` signature. The port also wraps
   `MiniCPM5XMLToolParser`. The upstream behavior tests for these
   adapters require a newer vLLM tree.
5. **This suite tests the parser in process.** It verifies HTTP 503
   mapping through `create_error_response`. Testing transport behavior
   requires a separate live server check.

## Attribution

Copyright contributors to the vLLM project. The regression suite adapts
[parallel-call tests from PR #75792](https://github.com/vllm-project/vllm/blob/5ca00bf9cf53239bb95a3568bef2c8badf017df7/tests/parser/engine/test_deepseek_v41.py)
and [DSML tests from PR #73873](https://github.com/vllm-project/vllm/blob/5cce60f84f11e296cc4c435eddca97a7338c63e7/tests/parser/engine/test_deepseek_v41.py).
The tokenizer, event replay and output collection helpers adapt
[`tests/parser/engine/replay_harness.py`](https://github.com/vllm-project/vllm/blob/5cce60f84f11e296cc4c435eddca97a7338c63e7/tests/parser/engine/replay_harness.py).
The two PR heads share this exact file, Git blob
`c283bbcaf4ae304c0e48f6fc129ad0741abbb27f`.
