#!/usr/bin/env python3
"""Fit a causal Qwen4 DFlash2 verification cutoff from opt-in Helios logs."""

import argparse
from collections import Counter, defaultdict
import json
import math
import re
from pathlib import Path


PREFIX = "qwen4_draft_v1 "
PREFIX_V2 = "qwen4_draft_v2 "
LANES = ("1", "2-4", "5+")
_RUN = re.compile(r"[A-Za-z0-9._-]{1,64}\Z", re.ASCII)
_FIELDS = {"run", "request", "peaks", "offered", "scheduled", "accepted", "emitted", "copy"}
_FIELDS_V2 = _FIELDS | {"active", "scale", "context_log2"}


def read_trace(path):
    rows = []
    with path.open(encoding="utf-8", errors="replace") as source:
        for number, line in enumerate(source, 1):
            if not line.startswith((PREFIX, PREFIX_V2)):
                continue
            v2 = line.startswith(PREFIX_V2)
            fields = line[len(PREFIX_V2 if v2 else PREFIX):]
            if len(fields) > 512:
                raise ValueError(f"line {number}: oversized draft trace")
            try:
                row = json.loads(fields)
            except ValueError as exc:
                raise ValueError(f"line {number}: malformed draft trace JSON") from exc
            fields = _FIELDS_V2 if v2 else _FIELDS
            if v2 and isinstance(row, dict) and "program" in row:
                fields = fields | {"program"}
            if not isinstance(row, dict) or row.keys() != fields or not all(
                isinstance(row[k], str) and _RUN.fullmatch(row[k]) for k in ("run", "request")
            ) or type(row["copy"]) is not bool or any(
                type(row[k]) is not int for k in ("offered", "scheduled", "accepted", "emitted")
            ):
                raise ValueError(f"line {number}: invalid draft trace schema")
            if v2 and not (
                type(row["active"]) is int and 1 <= row["active"] <= 64
                and type(row["scale"]) is int and row["scale"] in (100, 105, 110, 115, 120)
                and type(row["context_log2"]) is int and 0 <= row["context_log2"] <= 63
            ):
                raise ValueError(f"line {number}: invalid v2 draft trace schema")
            if "program" in row:
                p = row["program"]
                if not (isinstance(p, dict) and p.keys() == {"batch", "packed", "gpu_ns", "emitted"}
                        and all(type(v) is int for v in p.values())
                        and row["active"] <= p["batch"] <= 64 and p["batch"] <= p["packed"] <= p["batch"] * 8
                        and 0 < p["gpu_ns"] < 2**64 and row["active"] <= p["emitted"] <= p["packed"]):
                    raise ValueError(f"line {number}: invalid program geometry or cost")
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
        raise ValueError(f"no qwen4_draft_v1 or qwen4_draft_v2 records in {path}")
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


def lane_groups(rows):
    groups = {name: [] for name in LANES}
    for row in rows:
        if not row["copy"]:
            active = row["active"]
            groups["1" if active == 1 else "2-4" if active <= 4 else "5+"].append(row)
    return groups


def measured_costs(rows):
    """Estimate cost of a packed row in emitted tokens from calibration only.

    Fit GPU time against packed capacity, with separate intercepts per active
    count, captured batch and first-lane context bin. An observational slope
    is not proof that the scheduler can skip a graph or reclaim its padding.
    """
    if any("active" not in row for row in rows):
        raise ValueError("measured costs require v2 traces")
    evidence = {}
    for band, group in lane_groups(rows).items():
        strata = defaultdict(list)
        for row in group:
            if p := row.get("program"):
                strata[row["active"], p["batch"], row["context_log2"]].append(p)
        n = tokens = ns = 0
        xx = xy = 0.
        for programs in strata.values():
            if len({p["packed"] for p in programs}) < 2:
                continue
            size = len(programs)
            time = sum(p["gpu_ns"] for p in programs)
            mean_x = sum(p["packed"] for p in programs) / size
            for p in programs:
                dx = p["packed"] - mean_x
                xx += dx * dx
                xy += dx * (p["gpu_ns"] - time / size)
            n += size
            tokens += sum(p["emitted"] for p in programs)
            ns += time
        if n < 20 or xx <= 0:
            raise ValueError(f"insufficient packed-width variation at {band} active lanes")
        slope = xy / xx
        price = slope * tokens / ns
        if not 0 < price < 1:
            raise ValueError(f"no usable marginal slot cost at {band} active lanes")
        evidence[band] = dict(launches=n, ns_per_slot=slope, ns_per_token=ns / tokens, slot_cost=price)
    return tuple(info["slot_cost"] for info in evidence.values()), evidence


def fit(train, calibration, test, *, slot_cost=.15, by_lanes=False, lane_slot_costs=None):
    if lane_slot_costs is not None and (not by_lanes or len(lane_slot_costs) != 3):
        raise ValueError("three lane slot costs require --by-lanes")
    groups = LANES if by_lanes else ("all",)
    costs = lane_slot_costs if lane_slot_costs is not None else (slot_cost,) * len(groups)
    if not all(math.isfinite(c) and 0. < c < 1. for c in costs):
        raise ValueError("slot cost must be strictly between zero and one")
    splits = train, calibration, test
    scales = {row.get("scale") for rows in splits for row in rows}
    if by_lanes and None in scales:
        raise ValueError("--by-lanes requires v2 traces with active lane counts")
    if len(scales) != 1:
        raise ValueError("all splits must use the same draft scale and trace version")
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
    weights = tuple(round(v, 9) for v in weights)
    base = sum(yes for _, _, yes in train_hist) / sum(no + yes for _, no, yes in train_hist)
    names = ("train", "calibration", "test")
    metrics = {name: quality(weights, rows, base) for name, rows in zip(names, histograms, strict=True)}
    buckets = {name: lane_groups(rows) if by_lanes else {"all": rows}
               for name, rows in zip(names, splits, strict=True)}
    selected = []
    for group, cost in zip(groups, costs, strict=True):
        if by_lanes:
            for name in names:
                rows = buckets[name][group]
                hist = histogram(rows)
                if not all(sum(row[i] for row in hist) >= 20 for i in (1, 2)):
                    raise ValueError(f"{name} needs 20 reached neural positions in each class at {group} active lanes")
                summary = quality(weights, hist, base)
                summary["context_log2"] = dict(Counter(str(row["context_log2"]) for row in rows))
                metrics[name].setdefault("lanes", {})[group] = summary
        candidates = policy_cost(weights, buckets["calibration"][group], thresholds)
        index = max(range(len(thresholds)), key=lambda i: cost * candidates[i][0] - candidates[i][1])
        selected.append(thresholds[index])
        for name in ("calibration", "test"):
            withdrawn, lost = (candidates[index] if name == "calibration" else
                               policy_cost(weights, buckets[name][group], (thresholds[index],))[0])
            outcome = dict(withdrawn=withdrawn, foregone_accepted=lost, gain_at_slot_cost=cost * withdrawn - lost)
            if by_lanes:
                metrics[name]["lanes"][group].update(outcome, threshold=thresholds[index], slot_cost=cost)
            for key, value in outcome.items():
                metrics[name][key] = metrics[name].get(key, 0) + value
    return (*weights, *selected), metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "calibration", "test", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--by-lanes", action="store_true",
                        help="fit v2 thresholds for 1, 2–4 and 5+ active GPU lanes, respectively")
    costs = parser.add_mutually_exclusive_group()
    costs.add_argument("--slot-cost", type=float, default=.15,
                       help="minimum accepted draft value per additional verifier slot (default .15)")
    costs.add_argument("--lane-slot-costs", type=float, nargs=3, metavar=("C1", "C4", "C8"),
                       help="measured marginal verifier slot costs in accepted tokens for --by-lanes")
    costs.add_argument("--measure-slot-costs", action="store_true",
                       help="with --by-lanes, estimate slot costs from packed GPU time on calibration data")
    args = parser.parse_args()
    try:
        splits = [read_trace(path) for path in (args.train, args.calibration, args.test)]
        if args.measure_slot_costs:
            if not args.by_lanes:
                raise ValueError("--measure-slot-costs requires --by-lanes")
            args.lane_slot_costs, evidence = measured_costs(splits[1])
        model, metrics = fit(*splits, slot_cost=args.slot_cost, by_lanes=args.by_lanes,
                             lane_slot_costs=args.lane_slot_costs)
        if not any(model[4:]):
            raise ValueError("calibration found no cutoff better than no-cut at this slot cost")
        if any(not math.isfinite(x) or abs(x) > 64. for x in model[:4]):
            raise ValueError("fitted cutoff coefficients exceed the recipe's numeric range")
        if metrics["test"]["gain_at_slot_cost"] <= 0.:
            raise ValueError("the calibrated cutoff did not beat no-cut on the untouched test split")
        version = "v2:" if args.by_lanes else "v1:"
        artifact = dict(model=version + ",".join(map(str, model)), metrics=metrics,
                        slot_cost=args.lane_slot_costs or args.slot_cost)
        if args.measure_slot_costs:
            artifact["cost_fit"] = evidence
        if "scale" in splits[0][0]:
            artifact["draft_scale"] = f"{splits[0][0]['scale'] / 100:.2f}"
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(artifact, output, indent=2, allow_nan=False)
            output.write("\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
