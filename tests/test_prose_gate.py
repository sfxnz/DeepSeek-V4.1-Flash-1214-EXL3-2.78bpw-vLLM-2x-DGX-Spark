#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline tests for the paired prose gate. No GPU, tokenizer or server required."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import prose_gate as q  # noqa: E402


class Tensor(list):
    def tolist(self):
        return list(self)

    def double(self):
        return self


class FakeHarness:
    tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: list(range(1, len(text) + 1)))

    def run(self, rows, *, head_cb):
        for row in rows:
            assert row.domain == "prose" and row.score_start == 17
            assert row.tokens[0] == 0
            head_cb.per_tok[row.id] = Tensor([0.2] * (len(row.tokens) - row.score_start))
        return rows


class FakeServer:
    def __init__(self, url, model):
        self.models = {"data": [{"id": model}]}
        self.model = model

    def post(self, route, body):
        assert route == "/v1/completions"
        assert body == {"prompt": body["prompt"], "max_tokens": 1, "temperature": 0,
                        "prompt_logprobs": 0, "return_token_ids": True}
        ids = body["prompt"].copy()
        # No scores before the gate offset. The decoy must never be scored.
        scores = [None] * 17 + [{str(i): {"logprob": -0.201}, "222": {"logprob": -8}} for i in ids[17:]]
        return {"model": self.model, "choices": [{"prompt_token_ids": ids, "prompt_logprobs": scores}]}


class PairedGate(unittest.TestCase):
    def setUp(self):
        rows = [{"id": "a", "text": "a" * 18}, {"id": "b", "text": "b" * 22}]
        ids = [list(range(19)), list(range(23))]
        patches = [patch.object(q, "corpus", return_value=rows),
                   patch.object(q, "IDS_SHA", q.array_digest(ids)),
                   patch.object(q, "SCORED", 8),
                   patch.object(q.quality_eval, "Client", FakeServer)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        engine = SimpleNamespace(Row=SimpleNamespace, Head=lambda: SimpleNamespace(per_tok={}))
        self.ref = {"rev": q.SOURCE_REVISION, "mode": q.MODE, "start": q.START, "corpus": q.CORPUS_SHA,
                    "image": "sha256:" + "a" * 64, "torch": "fake", "harness": q.harness_hashes(),
                    "pswpout_delta": 0,
                    "per_passage": q.reference_rows(FakeHarness(), engine, Tensor)}
        self.sha = "b" * 64
        self.pins = {"pack_revision": "c" * 40, "image_id": "sha256:" + "d" * 64, "clock_lock_mhz": 2200}
        with contextlib.redirect_stderr(io.StringIO()):
            self.data = q.serve(self.ref, self.sha, "unused", 2, **self.pins)
            self.control = q.serve(self.ref, self.sha, "unused", 2, **self.pins)

    def result(self):
        return q.compare(self.ref, self.sha, self.data)

    def set_nll(self, repeat, rid, value):
        row = self.data["runs"][repeat][rid]
        row["logprobs"] = [-value] * row["n"]
        row["mean_nll"] = -math.fsum(row["logprobs"]) / row["n"]

    def paired(self):
        return q.compare_control(self.ref, self.sha, self.control, self.data)

    def test_repeatability_detects_changes_that_cancel_in_mean(self):
        for i in range(2):
            self.set_nll(i, "a", 0.25)
            self.set_nll(i, "b", 0.25)
        self.assertEqual(self.result()["versus_first_repeat"][0]["changed"], 0)
        self.data["runs"][1]["a"]["logprobs"] = [-0.125, -0.375]
        result = self.result()
        self.assertEqual(result["repeats"][0]["nll"], result["repeats"][1]["nll"])
        self.assertEqual(result["versus_first_repeat"], [
            {"repeat": 2, "positions": 8, "changed": 2,
             "mean_abs_dlogprob": 0.03125, "max_abs_dlogprob": 0.125}])

    def test_control_compares_matching_passes_even_when_the_means_agree(self):
        for data in (self.data, self.control):
            data["runs"][1]["a"].update(logprobs=[-0.125, -0.375], mean_nll=0.25)
        self.assertEqual(self.paired()["repeats"][1]["token_drift"]["changed"], 0)
        self.data["runs"][1]["a"]["logprobs"].reverse()
        repeat = self.paired()["repeats"][1]
        self.assertEqual(repeat["delta_nll"], 0)
        self.assertEqual(repeat["token_drift"], {
            "positions": 8, "changed": 2, "mean_abs_dlogprob": 0.0625, "max_abs_dlogprob": 0.25})

    def test_complete_pair_and_weighted_nll(self):
        result = self.result()
        self.assertTrue(result["pass"])
        self.assertEqual(result["n"], 8)
        self.assertEqual(len(result["repeats"]), 2)
        self.assertAlmostEqual(result["repeats"][0]["delta_nll"], 0.001)
        self.set_nll(0, "a", 0.21)
        self.set_nll(0, "b", 0.20)
        row = self.result()["repeats"][0]
        self.assertAlmostEqual(row["delta_nll"], 0.0025)
        self.assertFalse(self.result()["all_prose_delta_nll_le_0_002"])
        self.assertTrue(self.result()["all_max_abs_delta_ppl_lt_0_05"])
        self.assertFalse(self.result()["pass"])  # PPL cannot excuse an NLL regression.

    def test_worst_passage_can_break_both_gates_despite_small_pooled_ppl(self):
        self.set_nll(1, "a", math.log(math.exp(0.2) + 0.05001))
        result = self.result()
        self.assertFalse(result["pass"])
        self.assertEqual(result["repeats"][1]["worst_abs_id"], "a")
        self.assertLess(result["repeats"][1]["pooled_delta_ppl"], 0.05)

    def test_ppl_is_absolute_and_nll_can_pass_independently(self):
        self.set_nll(1, "a", 0.1)
        result = self.result()
        self.assertFalse(result["all_max_abs_delta_ppl_lt_0_05"])
        self.assertTrue(result["all_prose_delta_nll_le_0_002"])
        self.assertTrue(result["pass"])

    def test_same_gate_must_pass_every_repeat(self):
        for rid in self.data["runs"][0]:
            self.set_nll(0, rid, 0.203)  # PPL only
        self.set_nll(1, "a", 0.1)  # NLL only
        self.assertFalse(self.result()["pass"])

    def test_threshold_directions(self):
        for rid in self.data["runs"][0]:
            self.set_nll(0, rid, 0.202)
        self.assertTrue(self.result()["all_prose_delta_nll_le_0_002"])
        self.set_nll(0, "a", math.log(math.exp(0.2) + 0.05))
        self.assertFalse(self.result()["all_max_abs_delta_ppl_lt_0_05"])

    def test_paired_control_checks_the_worst_repeat_without_rounding(self):
        self.assertTrue(self.paired()["pass"])
        for rid in self.data["runs"][1]:
            self.set_nll(1, rid, 0.203)
        result = self.paired()
        self.assertTrue(result["pass"])
        self.assertFalse(result["candidate_vs_source_pass"])
        for rid in self.data["runs"][1]:
            self.set_nll(1, rid, 0.20300001)
        result = self.paired()
        self.assertFalse(result["pass"])
        self.assertTrue(result["repeats"][0]["pass"])
        self.assertFalse(result["repeats"][1]["pass"])

    def test_paired_control_requires_independent_captures_and_matching_provenance(self):
        with self.assertRaises(ValueError):
            q.compare_control(self.ref, self.sha, self.data, self.data)
        for key, val in (("revision", "a" * 40), ("image", "sha256:" + "e" * 64),
                         ("clock_lock_mhz", 2210), ("endpoint_sha256", "f" * 64),
                         ("protocol", "unverified"), ("pack", "other")):
            pins = self.data["provenance"]
            with self.subTest(key=key), patch.dict(pins, {key: val}), self.assertRaises(ValueError):
                self.paired()
        self.data["requested_repeats"] = 1
        self.data["runs"].pop()
        with self.assertRaises(ValueError):
            self.paired()

    def test_cannot_use_legacy_source_receipts_as_matched_serving_controls(self):
        legacy = copy.deepcopy(self.control)
        for key in ("capture_id", "provenance", "requested_repeats"):
            del legacy[key]
        for run in legacy["runs"]:
            for row in run.values():
                del row["logprobs"]
        legacy["comparison"] = {"repeats": [{}, {}], "pass": False}
        self.assertTrue(q.compare(self.ref, self.sha, legacy)["pass"])
        with self.assertRaises((ValueError, KeyError)):
            q.compare_control(self.ref, self.sha, legacy, self.data)

    def test_rejects_missing_or_inconsistent_raw_token_evidence(self):
        row = self.control["runs"][1]["a"]
        for value in ([], [-0.201], [-0.201, True], [float("nan"), -0.201],
                      [0.001, -0.403], [-0.21, -0.201]):
            with self.subTest(value=value), patch.dict(row, {"logprobs": value}), self.assertRaises(ValueError):
                self.paired()
        del row["logprobs"]
        with self.assertRaises((ValueError, KeyError)):
            self.paired()

    def test_rejects_missing_or_mutable_pins_before_contacting_server(self):
        with patch.object(q.quality_eval, "Client") as client:
            for key, value in (("pack_revision", "main"), ("image_id", "latest"), ("clock_lock_mhz", 0)):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    q.serve(self.ref, self.sha, "unused", 2, **{**self.pins, key: value})
            client.assert_not_called()

    def test_reference_rejects_wrong_source_mode_ids_or_arithmetic(self):
        for key, value in (("mode", "native"), ("rev", "other"), ("start", 16), ("harness", {}),
                           ("image", "latest"), ("corpus", "other"), ("pswpout_delta", 1),
                           ("pswpout_delta", False), ("pswpout_delta", None)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                q.compare({**self.ref, key: value}, self.sha, self.data)
        self.ref["per_passage"]["a"]["ids"][1] = 99
        with self.assertRaises(ValueError):
            self.result()

    def test_served_rejects_wrong_model_alignment_and_missing_or_reordered_rows(self):
        for key, value in (("model", "other"), ("ref_sha256", "other"), ("corpus", "other"),
                           ("start", 16), ("runs", [])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                q.compare(self.ref, self.sha, {**self.data, key: value})
        for key, value in (("ids_sha256", "other"), ("n", 1), ("mean_nll", float("nan")),
                           ("mean_nll", -0.1), ("mean_nll", False)):
            data = copy.deepcopy(self.data)
            data["runs"][0]["a"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                q.compare(self.ref, self.sha, data)
        first = self.data["runs"][0]
        row = first.pop("a")
        with self.assertRaises(ValueError):
            self.result()
        first["a"] = row
        with self.assertRaises(ValueError):
            self.result()

    def test_cannot_drop_a_complete_repeat_or_trust_a_saved_verdict(self):
        data = copy.deepcopy(self.data)
        data["runs"].pop()
        with self.assertRaises(ValueError):
            q.compare(self.ref, self.sha, data)
        del data["requested_repeats"]
        data["comparison"] = {"repeats": [{}, {}], "pass": True}
        with self.assertRaises((KeyError, ValueError)):
            q.compare(self.ref, self.sha, data)
        data["runs"] = self.data["runs"]
        data["requested_repeats"] = 2
        data["comparison"]["pass"] = False
        self.assertTrue(q.compare(self.ref, self.sha, data)["pass"])

    def test_rejects_bad_server_tokens_and_scores_before_recording_any_row(self):
        row = self.ref["per_passage"]["a"]
        server = FakeServer("", q.SOURCE_REPO)
        for kind in ("token", "bool", "short", "missing", "positive", "nan"):
            def mutate(route, request):
                out = server.post(route, request)
                ch = out["choices"][0]
                scores = ch["prompt_logprobs"]
                if kind == "token":
                    ch["prompt_token_ids"][0] = 1
                elif kind == "short":
                    scores.pop()
                elif kind == "missing":
                    del scores[17]["17"]
                else:
                    scores[17]["17"]["logprob"] = {"bool": False, "positive": 1, "nan": float("nan")}[kind]
                return out

            with self.subTest(kind=kind), self.assertRaises((ValueError, KeyError)):
                q.served_row(SimpleNamespace(post=mutate), "a", row)

    def test_cli_recomputes_gate_and_binds_original_reference_bytes(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            ref, output = Path(tmp) / "ref.json", Path(tmp) / "serve.json"
            q.save(ref, self.ref)
            run = ["serve", "--reference", str(ref), "--out", str(output), "--url", "unused",
                   "--pack-revision", self.pins["pack_revision"], "--image-id", self.pins["image_id"],
                   "--clock-lock-mhz", "2200"]
            check = ["compare", "--reference", str(ref), "--served", str(output)]
            self.assertEqual(q.main(run), 0)
            with self.assertRaises(ValueError):
                q.main(run)
            data = json.loads(output.read_bytes())
            self.assertTrue(data["comparison"]["pass"])
            control = Path(tmp) / "control.json"
            q.save(control, {**self.control, "ref_sha256": q.digest(ref)})
            pair = ["compare-control", *check[1:], "--control", str(control)]
            self.assertEqual(q.main(pair), 0)
            data["runs"][1]["a"]["mean_nll"] = 2
            data["runs"][1]["a"]["logprobs"] = [-2.0, -2.0]
            output.write_text(json.dumps(data))
            self.assertEqual(q.main(check), 1)
            self.assertEqual(q.main(pair), 1)
            ref.write_text(json.dumps(self.ref))
            with self.assertRaises(ValueError):
                q.main(check)


class Sources(unittest.TestCase):
    def test_pinned_corpus_and_metadata(self):
        ids = [row["id"] for row in q.corpus()]
        self.assertEqual(len(ids), 40)
        self.assertEqual(len(set(ids)), 40)
        self.assertEqual(q.SCORED, 19812)
        for value in (*q.SOURCE_SHA.values(), q.IDS_SHA, q.SHARDS_SHA):
            self.assertRegex(value, r"^[0-9a-f]{64}$")
        with self.assertRaises(ValueError):
            q.read_receipt('{"a":{"n":3, "n":4}}')

    def test_preflight_distinguishes_lfs_identity_and_rehashing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = "mock.safetensors"
            index = root / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": {"fake": name}}))
            blob = root / "blob"
            blob.write_bytes(b"abc")
            oid = q.digest(blob)
            blob = blob.rename(root / oid)
            (root / name).symlink_to(blob)
            with patch.object(q, "SOURCE_SHA", {index.name: q.digest(index)}), \
                    patch.object(q, "SHARDS_SHA", q.array_digest([(name, 3, oid)])):
                self.assertEqual(q.preflight(root)["verification"], "LFS names and sizes")
                self.assertEqual(q.preflight(root, True)["verification"], "full bytes")
                blob.write_bytes(b"xyz")
                with self.assertRaises(ValueError):
                    q.preflight(root, True)
                blob.write_bytes(b"longer")
                with self.assertRaises(ValueError):
                    q.preflight(root)


if __name__ == "__main__":
    unittest.main()
