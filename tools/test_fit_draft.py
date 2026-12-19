import json
import math
import tempfile
import unittest
from pathlib import Path

from fit_draft import fit, observations, read_trace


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
