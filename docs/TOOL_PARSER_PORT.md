# DeepSeek V4.1 tool parser port: vLLM PR #75792 and PR #73873

CPU-only port of two upstream vLLM parser changes onto the parser package in
`dsv41-flash-exl3-sm121:e23-1214` (vLLM `0.1.dev20904+g179dd0fa9`,
FlashInfer `0.6.18`). No GPU model server, `./run.sh`, `./stop.sh`, or running
container was touched.

## Upstream sources and pins

| Change | URL | Base commit | Head commit | License |
| --- | --- | --- | --- | --- |
| PR #75792, pass `ToolCallSlot` to arg conversion so parallel calls use their own schema | https://github.com/vllm-project/vllm/pull/75792 | `1d65a268ae975eaa583ec3c38eeb482ffff75247` | `5ca00bf9cf53239bb95a3568bef2c8badf017df7` | Apache-2.0 |
| PR #73873, guard orphan genuine-token DSML tool markup in DeepSeek-V4.1 | https://github.com/vllm-project/vllm/pull/73873 | `324d14dd3d6292bfeffeb6e955b38fc1a4cc5389` | `5cce60f84f11e296cc4c435eddca97a7338c63e7` | Apache-2.0 |
| Issue #73872, orphan DSML closers leak into content with `finish_reason=stop` | https://github.com/vllm-project/vllm/issues/73872 | n/a | n/a | n/a |

PR #75792 has one commit (`5ca00bf9cf53239bb95a3568bef2c8badf017df7`, author
Ritish017). PR #73873 has two commits:
`f33849b180ae86df42d4ac764048617108253cdc` (main fix, author
RedHeartSecretMan) and `5cce60f84f11e296cc4c435eddca97a7338c63e7` (legacy
engine-based parsers accept `model_output_token_ids`). Both PRs and issue
#73872 were still open on 2026-12-19 when this port was written.

The recipe repository is MIT licensed. The adapted parser code comes from
vLLM under Apache-2.0 and keeps attribution in
`docker/patch/parser_toolcalls.py`. Both ports are recorded in `NOTICE` item 3
(`vLLM base container and upstream vLLM backports`) and the
`Licenses and credits` section of `README.md`.

## What the installed image was missing

The installed image predates both fixes:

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
* `vllm/parser/engine/parser_engine.py` has no `_convert_slot_args`; the
  converter is called directly at lines 961, 997, and 1049.
* `vllm/parser/abstract_parser.py:603-629` and `:808-823` in the image do not
  pass content token IDs into `extract_tool_calls`, and the `ParserEngine`
  has no `find_reasoning_end`.
* `vllm/exceptions.py` in the image has no `RetryableRequestError` (upstream
  adds it as a `GenerationError` subclass with HTTP 503).

## What was ported

Runtime patch module: `docker/patch/parser_toolcalls.py`, wired from
`docker/patch/sitecustomize.py` with one `_on_import` hook per target vLLM
module. No installed file is rewritten on disk. The module is always on and
reads no environment variable, so `FORWARD_ENVS` in `run.sh` does not change.

PR #75792:

* `ParserEngine._convert_slot_args(slot, raw_args, partial)` and slot-aware
  calls in `_compute_arg_delta`, `_flush_arg_converter`, and
  `_build_extracted_result`.
* `_convert_slot_args` overrides for `DeepSeekV4Parser` (inherited by
  `DeepSeekV41Parser`), `DeepSeekV32Parser`, and the `MinimaxM3` equivalent
  is not applicable because the installed image has no `minimax_m3.py`.

PR #73873 / issue #73872:

* `RetryableRequestError(GenerationError)` injected into `vllm.exceptions`
  with `status_code = 503`, matching upstream `vllm/exceptions.py:143-148`.
* `ParserEngineConfig` orphan attributes (`orphan_guard_token`,
  `absorb_reasoning_terminals`, `orphan_tool_error_terminals`) added as
  class defaults and set on the DeepSeek V4.1 config.
* `StreamingParserEngine` genuine-token guard: token window / bulk token
  offset tracking, `_is_genuine_orphan_terminal`, REASONING absorb of
  `PARAM_CLOSE`/`INVOKE_END`/`TOOL_END`, retryable 503 for genuine orphans in
  CONTENT/TOOL_PREAMBLE/TOOL_BETWEEN, and `orphan_tool_errors_enabled`
  driven by tools and `tool_choice != "none"`.
* DeepSeek V4.1 wrapper variants: spaced and unspaced `tool_calls` and
  singular `tool_call` openers/closers. `terminals_from_literals` is extended
  to accept tuple spellings because the installed lexer only accepted strings.
* DeepSeek V4.1 config sets `orphan_guard_token="｜DSML｜"`,
  `absorb_reasoning_terminals={"PARAM_CLOSE","INVOKE_END","TOOL_END"}` and
  `orphan_tool_error_terminals={"PARAM_START","PARAM_CLOSE","INVOKE_END","TOOL_END"}`.
* `TOOL_BETWEEN` absorb transitions for `INVOKE_END` and `PARAM_CLOSE` in the
  V4 config, plus the four prerequisite V4 transitions that already existed
  at PR #73873's base (`324d14dd3d`) but are missing from the older image
  parser: `(CONTENT, INVOKE_PREFIX) -> TOOL_NAME`,
  `(TOOL_ARGS, TOOL_END) -> TOOL_BETWEEN`,
  `(TOOL_BETWEEN, TOOL_END) -> TOOL_BETWEEN`, and
  `(TOOL_BETWEEN, TOOL_START) -> TOOL_PREAMBLE`.
* Non-streaming token-id plumbing: `ParserEngine.find_reasoning_end` and a
  `ReasoningEnd` tuple, `ParserEngine.extract_tool_calls_from_content(...,
  content_token_ids)`, `ParserEngineToolAdapter.extract_tool_calls(...,
  model_output_token_ids)`, `ParserEngineReasoningAdapter.find_reasoning_end`,
  and `DelegatingParser` `parse` / `extract_tool_calls` /
  `_extract_tool_calls` `content_token_ids` plumbing.
* Second commit compatibility: `K2HorizonToolParser.extract_tool_calls` and
  `MiniCPM5XMLToolParser.extract_tool_calls` accept and ignore
  `model_output_token_ids`. In this image `MiniCPM5XMLToolParser` is not
  `engine_based_streaming`, but accepting the argument matches the upstream
  contract.

## Test commands inside the image

All commands were serialized under `flock /tmp/inference-hillclimb.lock` and
used CPU only. The test file has 46 tests (30 fail before, 16 pass before; 0
fail after).

Before (stock installed parser, sitecustomize bypassed):

```bash
cd /home/sfxnz/projects/ai-lab/recipe-home/workspaces/deepseek-v4.1-flash-1214-exl3-vllm-2x-spark
flock /tmp/inference-hillclimb.lock docker run --rm \
  -e DSV41_SKIP_SITECUSTOMIZE=1 \
  -v "$PWD/docker/patch:/opt/dsv41-patch:ro" \
  -v "$PWD/docker/patch/sitecustomize.py:/usr/lib/python3.12/sitecustomize.py:ro" \
  -v "$PWD/tests/test_parser_toolcalls.py:/tests/test_parser_toolcalls.py:ro" \
  --entrypoint /bin/bash dsv41-flash-exl3-sm121:e23-1214 \
  -lc 'cd /tests && python3 -m pytest -q -p no:cacheprovider test_parser_toolcalls.py --tb=no'
```

After (repo runtime patch mounted and active):

```bash
cd /home/sfxnz/projects/ai-lab/recipe-home/workspaces/deepseek-v4.1-flash-1214-exl3-vllm-2x-spark
flock /tmp/inference-hillclimb.lock docker run --rm \
  -v "$PWD/docker/patch:/opt/dsv41-patch:ro" \
  -v "$PWD/docker/patch/sitecustomize.py:/usr/lib/python3.12/sitecustomize.py:ro" \
  -v "$PWD/tests/test_parser_toolcalls.py:/tests/test_parser_toolcalls.py:ro" \
  --entrypoint /bin/bash dsv41-flash-exl3-sm121:e23-1214 \
  -lc 'cd /tests && python3 -m pytest -q -p no:cacheprovider test_parser_toolcalls.py --tb=short'
```

Hook engagement was also checked directly:

```bash
docker run --rm \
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

Host-side patch tests that were also run:

* `python3 tests/test_sitecustomize_patch.py`: 13 passed.
* `python3 tests/test_e23_1214_patches.py`: 3 passed.
* `python3 tests/test_site_gates.py`: 4 passed.
* `test_recipe_ops.py` `test_patch_sources_compile_without_warnings`: passed.
* Targeted `EnvForwardingTests` `test_every_patch_env_read_is_forwarded` still
  reports two pre-existing missing names (`DSV41_ASYNC_SCHEDULING` in
  `uma_rank_env.py` and `DSV41_VL_MODEL_LOCK` in `g8_stream_feed.py`). The new
  parser patch reads no environment variables and does not add either name.

## Before and after results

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
`status_code == 503` from both streaming and non-streaming parse paths; the
503 mapping test confirms `create_error_response` returns `error.code == 503`.

## Known gaps and behavior changes

1. **Prerequisite V4 transitions change post-tool-text behavior.** The
   installed parser returned to CONTENT after `</｜DSML｜ calls>`, while PR
   #73873's base keeps `TOOL_BETWEEN` open and drops trailing text after a
   tool block. That base behavior is ported because the upstream stray-closer
   test requires it and because without it a valid call followed by redundant
   genuine closers would now raise a false 503. Reviewers should know that
   text after a completed tool block is dropped rather than surfaced as
   content, matching upstream main. A genuine `INVOKE_PREFIX` in CONTENT also
   now starts a tool call, matching upstream main.
2. **Only the two regression areas and their upstream positive controls are
   tested.** The full upstream `tests/parser/engine/test_deepseek_v41.py` at
   PR head cannot run against this image because it uses later parser APIs
   that the image lacks, including `set_prompt_token_ids`,
   `arg_value_extender`, `ToolCallBodyCollection`, and newer reasoning token
   helpers. Those unrelated features were not backported.
3. **No `MinimaxM3` port.** The installed image predates
   `vllm/parser/minimax_m3.py`, so the third PR #75792 parser change has no
   target here.
4. **Legacy adapter contract coverage is signature-level.** The second commit
   of PR #73873 is covered by a signature assertion for `K2HorizonToolParser`
   and by the wrapper installed for `MiniCPM5XMLToolParser`; the full upstream
   K2/MiniCPM5XML behavior tests were not ported because their helper stack
   targets a newer vLLM tree.
5. **No live server test was run.** The parser tests are CPU-only by design.
   The HTTP 503 behavior was verified through the installed
   `create_error_response` handler mapping and the upstream exception
   hierarchy, not with `./run.sh` or a GPU server.

## Attribution

Adapted from vLLM (Apache-2.0, Copyright contributors to the vLLM project):

* https://github.com/vllm-project/vllm/pull/75792 (head `5ca00bf9cf53239bb95a3568bef2c8badf017df7`)
* https://github.com/vllm-project/vllm/pull/73873 (head `5cce60f84f11e296cc4c435eddca97a7338c63e7`, base `324d14dd3d6292bfeffeb6e955b38fc1a4cc5389`)
* https://github.com/vllm-project/vllm/issues/73872

Test helpers in `tests/test_parser_toolcalls.py` are adapted from
`tests/parser/engine/replay_harness.py` in the same upstream tree.
