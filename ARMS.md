# Comparing serving configurations on 1214

Use independent launches for each setting. Keep every failed observation.
Separate performance, quality and residency checks. Record the exact model
revision, serving image, tool revisions and changed settings.

The September campaign used a separate model and recipe.
Its historical reference is `https://github.com/sfxnz/DeepSeek-V4.1-Flash-EXL3-vLLM-2x-DGX-Spark` @ `3de9146`.
The later 1017 campaign also used different weights. Neither qualifies 1214.
Use the [current launch instructions](README.md#quick-start) and
[1214 settings](flags.md#1214-launch-defaults).

## Arm loop

1. Check both ranks for active work. Capture the clock policy, other CPU load,
   swap activity, free and available memory, anonymous memory and GPU residency.
   Keep the same hardware and image across the comparison.
2. Wait for outstanding requests to drain. Use `./stop.sh` for this launch
   and confirm that both ranks have stopped before starting the next arm.
3. Boot the same pinned pack and image. Change one setting at a time.
   Use `AUDIT=strict ./run.sh` and check both rank logs. Store only
   non-sensitive setting names and values. Never publish raw arguments,
   environment dumps or host identities.
4. Run the chat and vision smoke checks. Monitor memory on both nodes
   through warmup and the entire test. Drain on pressure. Keep an interrupted
   run in the record and exclude it from performance claims.
5. Use a new public-safe label and empty capture directory for each boot.
   Run measurements serially, then perform the quality checks separately.

   ```bash
   tools/four_numbers.sh --arm control-a
   python3 benches/e2e.py
   ```

   Only sampled prose with thinking enabled and temperature 0.7 through 1.0
   qualifies for decode measurements. Require streamed reasoning evidence,
   verified token usage, natural EOS enabled and successful completions.
   Record the requested temperature and the effective temperature when known.
   For a separate concurrent panel use distinct prompts. Confirm actual overlap.
   Keep greedy, structured and coding tasks for correctness only.

   The capture includes short prose, a sampled essay, longer prose,
   warm-prefix reuse and fresh prefill at two sizes. It records available
   memory after prefill. Layer timings require a separate profiling session.
   Keep the source files identical for the warm corpus. The novel corpus
   has a separate seeded generator.

6. **Promotion and pack changes**

   Use independent, interleaved control and candidate boots. Compare matched
   protocol, endpoint, temperatures, cache state, output budget and workload.
   Report per-boot distributions and the spread among controls. Inspect
   acceptance before attributing a change to the cost of a verification step.
   Preserve warm and fresh prefill, warm-prefix hit counts, end-to-end behavior,
   memory headroom, and paired quality. A missing scan or disabled feature
   invalidates a capture. Matching recorded settings covers only the settings
   retained in the receipt.

   Compare [paired NLL](docs/PROSE_GATE.md) against the released source.
   The allowed increase is 0.002 nats per token. Keep the same-pack
   repeatability controls separate. Run both quick and full quality checks
   for numerical changes. Require exact tool arguments, long-context
   retrieval, vision and multilingual checks. Use [simultaneous context
   tests](README.md#measure-simultaneous-context) for concurrent residency.

   For a new quantization, compare the same items and positions across packs.
   Use passage-level NLL differences with uncertainty, matched benchmark items
   and independent same-pack repeats. Keep the prior baseline and record a
   new same-pack baseline for future kernel checks. Comparing greedy text
   against a different pack cannot establish same-pack repeatability.

7. Drain and stop the current launch before switching settings.
8. Record the outcome, control spread, failed checks and exact rollback.
   Recheck the original configuration before calling a change an improvement.

## Restore the pinned stack

Use the same image, pack revision, source tree and launch settings as the
control. Inspect the launcher with `VALIDATE_ONLY=1 ./run.sh`.
Confirm the served model and both ranks after every restart.
Historic image tags, KV budgets and configuration overrides in older
experiment notes belong to their original models.
