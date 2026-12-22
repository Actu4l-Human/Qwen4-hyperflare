import json
import math
import tempfile
import unittest
from pathlib import Path

from fit_draft import fit, measured_costs, observations, read_trace


def round_(run, request, peaks, accepted, emitted, *, copy=False):
    return dict(run=run, request=request, peaks=peaks, offered=len(peaks),
                scheduled=len(peaks), accepted=accepted, emitted=emitted, copy=copy)


class FitDraftTests(unittest.TestCase):
    def test_rejection_labels_stop_at_first_rejection_or_clipped_eos(self):
        rejected = round_("a", "1", [12, 9, 1, 15], 1, 2)
        clipped = round_("a", "2", [12, 9, 1, 15], 2, 2)
        copied = round_("a", "3", [12, 9, 1, 15], 1, 2, copy=True)
        self.assertEqual(list(observations([rejected, clipped, copied])), [
            (0, 12, 0), (1, 9, 1), (0, 12, 0), (1, 9, 0),
        ])

    def test_fit_rejects_run_overlap(self):
        rows = [round_("same", "1", [0, 15], 0, 1)]
        with self.assertRaisesRegex(ValueError, "disjoint"):
            fit(rows, rows, rows)

    def test_real_fit_recovers_heldout_signal_without_changing_weights(self):
        def split(run, reverse=False):
            rows = []
            # Focused fixture; production fitting consumes observed GPU rounds only.
            for request in range(60):
                accepted = int((request % 4 == 0) == reverse)
                rows.append(round_(run, str(request), [1], accepted, accepted + 1))
                rows.append(round_(run, str(request), [14], 1 - accepted, 2 - accepted))
            return rows

        model, metrics = fit(split("train"), split("cal"), split("test"))
        changed_model, changed = fit(split("train"), split("cal"), split("test", reverse=True))
        self.assertEqual(model, changed_model)
        self.assertLess(metrics["test"]["brier"], metrics["test"]["constant_brier"])
        self.assertGreater(changed["test"]["brier"], metrics["test"]["brier"])
        self.assertTrue(all(math.isfinite(v) for v in model))

    def test_calibrated_cutoff_withdraws_rejected_tail_without_losing_accepted_prefix(self):
        def split(run):
            return [round_(run, str(request), [15, 15, 1, 1, 1, 1, 1], 2, 3)
                    for request in range(60)]

        model, metrics = fit(split("train"), split("cal"), split("test"))
        self.assertGreater(model[-1], 0.)
        self.assertEqual(metrics["test"]["withdrawn"], 300)
        self.assertEqual(metrics["test"]["foregone_accepted"], 0)

    def test_lane_cutoff_uses_calibration_not_test_or_graph_capacity(self):
        def split(run, reverse=False):
            rows = []
            for active in (1, 4, 8):
                for i in range(60):
                    # A single high-confidence proposal, then a low-confidence
                    # tail. The whole tail pays off only at high concurrency.
                    accepted = 4 if (active == 8) != reverse else 1
                    rows.append(dict(round_(run, str(i), [15, 0, 0, 0], accepted, accepted + 1),
                                     active=active, scale=110, context_log2=10))
                    rows.append(dict(round_(run, str(i), [0], 0, 1),
                                     active=active, scale=110, context_log2=10))
            return rows

        model, metrics = fit(split("a"), split("b"), split("c"), by_lanes=True)
        changed, _ = fit(split("a"), split("b"), split("d", True), by_lanes=True)
        self.assertEqual(model, changed)
        self.assertEqual(len(model), 7)
        self.assertGreater(model[4], model[6])
        self.assertEqual(metrics["test"]["lanes"]["5+"]["foregone_accepted"], 0)
        self.assertEqual(metrics["test"]["lanes"]["1"]["withdrawn"], 240)
        self.assertEqual(metrics["test"]["lanes"]["2-4"]["withdrawn"], 240)
        self.assertEqual(metrics["test"]["lanes"]["1"]["context_log2"], {"10": 120})
        self.assertGreater(metrics["test"]["gain_at_slot_cost"], 0)

    def test_v2_requires_consistent_scale_and_valid_live_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.log"
            row = dict(round_("a", "1", [12], 1, 2), active=1, scale=110, context_log2=8)
            path.write_text("qwen4_draft_v2 " + json.dumps(row) + "\n")
            self.assertEqual(read_trace(path), [row])
            for bad in (dict(active=0), dict(active=True), dict(scale=101), dict(context_log2=-1)):
                path.write_text("qwen4_draft_v2 " + json.dumps(row | bad) + "\n")
                with self.assertRaisesRegex(ValueError, "schema"):
                    read_trace(path)
            with self.assertRaisesRegex(ValueError, "scale"):
                fit([row], [dict(row, run="b")], [dict(row, run="c", scale=115)], by_lanes=True)
            with self.assertRaisesRegex(ValueError, "v2"):
                fit([round_("a", "1", [12], 1, 2)], [dict(row, run="b")], [dict(row, run="c")],
                    by_lanes=True)

    def test_cost_uses_one_program_per_launch_and_removes_context_penalty(self):
        rows = []
        for active in (1, 4, 8):
            for i in range(40):
                # Larger contexts are independently more expensive. Estimating
                # cost across contexts would attribute that work to wider graphs.
                long = i >= 20
                packed = active + i % 2 + long
                ns = 1000 + 500 * long + packed * 10
                row = dict(round_("cal", str(i), [12], 1, 2), active=active, scale=115,
                           context_log2=10 + long)
                rows.append(dict(row, program=dict(batch=active, packed=packed, gpu_ns=ns, emitted=active * 2)))
                rows.extend([row] * (active - 1))
        costs, evidence = measured_costs(rows)
        for active, cost, info in zip((1, 4, 8), costs, evidence.values(), strict=True):
            self.assertEqual(info['launches'], 40)
            self.assertAlmostEqual(cost, 10 * 2 * active / (1250 + (active + 1) * 10))
        with self.assertRaisesRegex(ValueError, 'variation'):
            measured_costs([r for r in rows if 'program' not in r])

    def test_trace_rejects_invalid_program_geometry_or_times(self):
        row = dict(round_("a", "1", [12], 1, 2), active=4, scale=110, context_log2=8)
        program = dict(batch=4, packed=12, gpu_ns=1500, emitted=6)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace"
            for bad in (dict(batch=2), dict(packed=3), dict(gpu_ns=True), dict(emitted=0), dict(content='text')):
                path.write_text("qwen4_draft_v2 " + json.dumps(dict(row, program=program | bad)) + "\n")
                with self.assertRaisesRegex(ValueError, 'program'):
                    read_trace(path)

    def test_trace_rejects_unknown_content_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.log"
            line = round_("a", "1", [12], 1, 2)
            line["prompt"] = "not valid telemetry"
            path.write_text("server log\nqwen4_draft_v1 " + json.dumps(line) + "\n")
            with self.assertRaisesRegex(ValueError, "schema"):
                read_trace(path)


if __name__ == "__main__":
    unittest.main()
