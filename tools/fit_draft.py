#!/usr/bin/env python3
"""Fit a causal Qwen4 DFlash2 verification cutoff from opt-in Helios logs."""

import argparse
import json
import math
import re
from pathlib import Path


PREFIX = "qwen4_draft_v1 "
_RUN = re.compile(r"[A-Za-z0-9._-]{1,64}\Z", re.ASCII)
_FIELDS = {"run", "request", "peaks", "offered", "scheduled", "accepted", "emitted", "copy"}


def read_trace(path):
    rows = []
    with path.open(encoding="utf-8", errors="replace") as source:
        for number, line in enumerate(source, 1):
            if not line.startswith(PREFIX):
                continue
            fields = line[len(PREFIX):]
            if len(fields) > 512:
                raise ValueError(f"line {number}: oversized draft trace")
            try:
                row = json.loads(fields)
            except ValueError as exc:
                raise ValueError(f"line {number}: malformed draft trace JSON") from exc
            if not isinstance(row, dict) or row.keys() != _FIELDS or not all(
                isinstance(row[k], str) and _RUN.fullmatch(row[k]) for k in ("run", "request")
            ) or type(row["copy"]) is not bool or any(
                type(row[k]) is not int for k in ("offered", "scheduled", "accepted", "emitted")
            ):
                raise ValueError(f"line {number}: invalid draft trace schema")
            offered, scheduled, accepted, emitted = (row[k] for k in ("offered", "scheduled", "accepted", "emitted"))
            peaks = row["peaks"]
            if not (0 <= accepted <= offered <= scheduled <= 7 and accepted <= emitted <= accepted + 1
                    and emitted > 0 and isinstance(peaks, list) and len(peaks) == offered
                    and all(type(p) is int and 0 <= p <= 15 for p in peaks)):
                raise ValueError(f"line {number}: inconsistent draft trace")
            if offered != scheduled and not row["copy"]:
                raise ValueError(f"line {number}: collect neural training data with the learned cutoff off")
            rows.append(row)
    if not rows:
        raise ValueError(f"no {PREFIX.strip()} records in {path}")
    return rows


def observations(rows):
    for row in rows:
        if row["copy"]:
            continue
        accepted = row["accepted"]
        # emitted == accepted means EOS/request cap clipped the replacement/bonus.
        for pos in range(accepted):
            yield pos, row["peaks"][pos], 0
        if row["emitted"] > accepted and accepted < row["offered"]:
            yield accepted, row["peaks"][accepted], 1


def features(pos, peak):
    x, y = peak / 15., pos / 6.
    return 1., x, y, x * y


def sigmoid(x):
    return 1. / (1. + math.exp(-max(-40., min(40., x))))


def score(weights, values):
    return sum(w * x for w, x in zip(weights, values, strict=True))


def histogram(rows):
    counts = {}
    for pos, peak, rejected in observations(rows):
        counts.setdefault((pos, peak), [0, 0])[rejected] += 1
    return [(features(pos, peak), no, yes) for (pos, peak), (no, yes) in sorted(counts.items())]


def optimize(rows, initial):
    """Batch gradient descent for regularized binomial log likelihood on grouped counts."""
    weights = list(initial)
    total = sum(n + y for _, n, y in rows)
    for _ in range(900):
        gradient = [0.] * len(weights)
        for values, no, yes in rows:
            err = (no + yes) * sigmoid(score(weights, values)) - yes
            for i, x in enumerate(values):
                gradient[i] += err * x
        for i, grad in enumerate(gradient):
            # A small ridge penalty stabilizes rare and separable positions.
            weights[i] -= .5 * (grad / total + (.001 * (weights[i] - initial[i]) if i else 0.))
        if max(abs(g) for g in gradient) / total < 1e-6:
            break
    return weights


def quality(weights, rows, base_rate):
    accepted = sum(no for _, no, _ in rows)
    rejected = sum(yes for _, _, yes in rows)
    total = accepted + rejected
    loss = brier = 0.
    bins = [[0., 0, 0] for _ in range(10)]
    for x, no, yes in rows:
        p = min(1. - 1e-12, max(1e-12, sigmoid(score(weights, x))))
        loss -= no * math.log1p(-p) + yes * math.log(p)
        brier += no * p * p + yes * (1. - p) ** 2
        group = bins[min(9, int(p * len(bins)))]
        group[0] += p * (no + yes)
        group[1] += yes
        group[2] += no + yes
    return dict(reached=total, rejected=rejected, log_loss=loss / total, brier=brier / total,
                constant_brier=(accepted * base_rate ** 2 + rejected * (1. - base_rate) ** 2) / total,
                calibration_error=sum(abs(pred - yes) for pred, yes, _ in bins) / total)


def policy_cost(weights, rows, thresholds):
    totals = [[0, 0] for _ in thresholds]  # withdrawn slots and accepted drafts foregone
    for row in rows:
        if row["copy"] or row["accepted"] == row["emitted"]:
            continue  # EOS/cap can hide the true acceptance chain.
        survival = 1.
        curves = []
        for pos, peak in enumerate(row["peaks"]):
            survival *= sigmoid(-score(weights, features(pos, peak)))
            curves.append(survival)
        for i, threshold in enumerate(thresholds):
            keep = sum(value >= threshold for value in curves)
            totals[i][0] += len(curves) - keep
            totals[i][1] += max(0, row["accepted"] - keep)
    return totals


def fit(train, calibration, test, *, slot_cost=.15):
    if not math.isfinite(slot_cost) or not 0. < slot_cost < 1.:
        raise ValueError("slot cost must be strictly between zero and one")
    splits = train, calibration, test
    runs = [set(row["run"] for row in rows) for rows in splits]
    if runs[0] & runs[1] or runs[0] & runs[2] or runs[1] & runs[2]:
        raise ValueError("train, calibration and test run IDs must be disjoint")
    histograms = [histogram(rows) for rows in splits]
    for rows, name in zip(histograms, ("train", "calibration", "test"), strict=True):
        if not all(sum(row[i] for row in rows) >= 20 for i in (1, 2)):
            raise ValueError(f"{name} needs at least 20 reached neural positions in each class")
    train_hist, calibration_hist, test_hist = histograms
    weights = optimize(train_hist, [0.] * 4)
    # Platt calibration on independent runs. Fold the affine map into the
    # fitted weights; clipping the slope prevents inverting the learned order.
    logits = [((1., score(weights, x)), no, yes) for x, no, yes in calibration_hist]
    bias, scale = optimize(logits, [0., 1.])
    if scale <= 0.:
        rejected = sum(yes for _, _, yes in calibration_hist)
        accepted = sum(no for _, no, _ in calibration_hist)
        bias, scale = math.log(rejected / accepted), 0.
    weights = [bias + scale * weights[0], *(scale * w for w in weights[1:])]
    # Zero is the no-cut control. Select only from calibration; test is report-only.
    thresholds = (0., .04, .06, .08, .10, .12, .15, .20, .25, .30, .40, .50)
    calibration_cost = policy_cost(weights, calibration, thresholds)
    index = max(range(len(thresholds)), key=lambda i: slot_cost * calibration_cost[i][0] - calibration_cost[i][1])
    threshold = thresholds[index]
    model = tuple(round(v, 9) for v in (*weights, threshold))
    base = sum(yes for _, _, yes in train_hist) / sum(no + yes for _, no, yes in train_hist)
    metrics = {name: quality(model[:-1], rows, base) for name, rows in zip(
        ("train", "calibration", "test"), histograms, strict=True)}
    for name, rows in (("calibration", calibration), ("test", test)):
        withdrawn, lost = policy_cost(model[:-1], rows, (threshold,))[0]
        metrics[name].update(withdrawn=withdrawn, foregone_accepted=lost,
                             gain_at_slot_cost=slot_cost * withdrawn - lost)
    return model, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "calibration", "test", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--slot-cost", type=float, default=.15,
                        help="minimum accepted draft value per additional verifier slot (default .15)")
    args = parser.parse_args()
    try:
        model, metrics = fit(*(read_trace(path) for path in (args.train, args.calibration, args.test)),
                             slot_cost=args.slot_cost)
        if model[-1] == 0.:
            raise ValueError("calibration found no cutoff better than no-cut at this slot cost")
        if any(not math.isfinite(x) or abs(x) > 64. for x in model[:-1]):
            raise ValueError("fitted cutoff coefficients exceed the recipe's numeric range")
        if metrics["test"]["gain_at_slot_cost"] <= 0.:
            raise ValueError("the calibrated cutoff did not beat no-cut on the untouched test split")
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(dict(model="v1:" + ",".join(map(str, model)), metrics=metrics, slot_cost=args.slot_cost),
                      output, indent=2, allow_nan=False)
            output.write("\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
