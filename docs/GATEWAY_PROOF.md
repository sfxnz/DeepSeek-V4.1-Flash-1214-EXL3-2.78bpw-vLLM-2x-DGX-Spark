# Reproduce the 1214 gateway and vision checks

Use Python 3.10 or newer from this checkout on the head node. The runner uses the standard library. Without `--live`, it prints the plan, sends no requests and reports `"ok": null`.

```bash
python3 tests/gateway_proof.py
python3 tests/gateway_proof.py --suite vision
python3 tests/test_gateway_proof.py
```

| Suite | Checks | Chat requests on success | Coverage |
|---|---:|---:|---|
| `gateway` | 71 | 73 | 8 chat and service checks, 32 tool cases, 6 multi-turn flows, 2 streamed tool round trips, 2 stream parity checks, 3 retrieval depths and 18 image cases |
| `vision` | 37 | 33 | 7 chat and service checks, the same 18 image cases, 8 fresh or cached image pairs and 4 pairs with one textured image |

## Live run

Use a freshly started, isolated test server with the 1214 model, gateway, lazy vision on both ranks and prefix caching. Use the [launch instructions](../README.md#quick-start) and check available memory and swap-out on both hosts throughout the run. The gateway suite needs room for a 32,768-token context. Run the gateway suite first if sharing one launch. Do not run another client or benchmark concurrently. The runner does not launch, reconfigure or stop services.

In one terminal, follow the head model container from startup. This records only the vision markers, including those emitted before the command starts. Wait for the causal layout line to reach the log before testing. Keep the follower running during both suites.

```bash
mkdir -p .run-state
umask 077
docker logs --follow "${CONTAINER_NAME:-dsv41-flash-exl3}" 2>&1 |
  grep --line-buffered -oE 'dsv41-patch ok vision_1214: [^[:cntrl:]]+|vision lazy-both encode done in [0-9.]+ ms rank 0 \(stream_blocks=[01], releasing tower\)|vision_full_swa engaged|vision_1214 causal images=[0-9]+ rows=[0-9]+ alignment_pads=[0-9]+' \
  > .run-state/gateway-proof.log
```

In a second terminal in the same checkout, run each command separately. If an outer runner already holds the lab lock, omit the `flock` prefix inside it.

```bash
flock /tmp/inference-hillclimb.lock python3 tests/gateway_proof.py \
  --live --suite gateway --head-log .run-state/gateway-proof.log
flock /tmp/inference-hillclimb.lock python3 tests/gateway_proof.py \
  --live --suite vision --head-log .run-state/gateway-proof.log
```

After testing, stop the log follower with Ctrl+C in the first terminal. Use `./stop.sh` to drain and stop the server when finished. To repeat the gateway suite, begin with a fresh launch and log. Previously cached images can otherwise leave no new encoder evidence.

Generation uses the gateway on `127.0.0.1:8000`. Only metrics and token counts use the engine on `127.0.0.1:8001`. Adjust `--gateway-port`, `--engine-port` or `--model` for a renamed deployment. Neither proxy settings nor HTTP redirects can move traffic off loopback. The test tools return synthetic data and never execute a requested function externally.

## Interpret the report

A live pass requires exit 0, `"complete": true` and `"ok": true`. Exit 1 means a failed or incomplete run. Exit 2 means invalid CLI arguments. The JSON lists each check and includes the failing stage if collection stopped. Missing log markers, a stale log with no new encoder activity, gateway fallback, invalid usage, truncated output and incomplete inventories all prevent a pass.

The retrieval tests use the existing seeded filler at 10%, 50% and 90% depth. They require the code alone after trimming whitespace, a natural stop and a measured prompt length from 31,723 through 32,768 tokens. The random archive header changes per run. The thinking-enabled tool turn is sampled and can vary.

Each fresh cache control inserts a unique PNG metadata chunk while preserving the compressed pixels. Reversing those same two images tests encoder reuse. Fresh requests must cause one rank-zero encoder call and warm ones zero. Both require zero KV prefix hits and exact ordered color words, ignoring capitalization and punctuation. The runner accepts either value of `stream_blocks` and reports which one ran. These checks establish functional behavior on the tested cases. They do not measure speed, validate the prose quality floor or certify every client protocol.

## License

The proof runner and its synthetic fixtures use this repository's [MIT license](../LICENSE). They reuse `quality_eval.py`, `api_eval.py`, `vision_order.py`, `smoke_vision.py` and the repository-authored [tool cases](../tests/quality/README.md). They introduce no third-party code, model or dataset. The serving stack retains its [existing credits](../NOTICE).
