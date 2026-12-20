#!/usr/bin/env python3
"""Expose NVIDIA's Qwen4 ModelOpt checkpoint as a data-only Ignition view.

The 128 FP8 planes and their shared FP32 scale already match the Unbound
layout. Normalize the asset paths, not the weights. All view entries point
back to independently pinned files; no derived weight manifest is required.

Exit status: 0 verified; 1 absent/incomplete; 2 invalid input or view;
3 a present checkpoint file failed its pin (do not fetch over it).
"""
import argparse
import sys
from pathlib import Path

if __name__ == "__main__":
    # Isolated Python (-I) omits the trusted script directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from qwen4_view import COMMON_ASSETS, INDEX, IncompleteCheckpoint, PinMismatch, Pins, checkpoint_files, prepare_view

REPOSITORY = "nvidia/Qwen4-35B-A3B-NVFP4"
REVISION = "00b1f612ea8c24739c2fc38d010d92ce54349e22"
# SHA-256 and byte size, using the publisher's LFS OIDs rather than Xet IDs:
# https://huggingface.co/api/models/nvidia/Qwen4-35B-A3B-NVFP4/tree/00b1f612ea8c24739c2fc38d010d92ce54349e22
PINS = Pins({
    "model-00001-of-00004.safetensors": ("18e032207305f8b8c5f544c29edc2d9d239d0aa043a46d50b7ce3529690307d7", 20480479940),
    "model-00002-of-00004.safetensors": ("861eff72c0a56f389155d972b44a24337f25bff458db29ab03739c0a418c2d27", 10006116632),
    "model-00003-of-00004.safetensors": ("b5ae34bb832c9dce29e84f21fff93959dbf67bb6e5c7e595cecbca303c625a7e", 10007327728),
    "model-00004-of-00004.safetensors": ("0fb81e2c2937cf96bd6a0a45b764cd842b9db8c413aeb9cacd5d773e724a8b33", 6384025288),
}, {
    "config.json": ("1066b73057d266cc59c722ba2c0372f79c9928e9a0b95d15c91bdf78e9ad4e79", 26082),
    "hf_quant_config.json": ("0748e1791d339962c1654745ac25544bb17528fe63f47b8a0dbd48dc2c3ff87e", 21944),
    INDEX: ("9e6f00c4c192b22d7afefff639fd8cbe6d55d4f8d7585aad53f8759778c01b52", 13708861),
    **COMMON_ASSETS,
})


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, help="private directory for shard integrity receipts")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list-files", action="store_true")
    mode.add_argument("--snapshot-only", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("paths", type=Path, nargs="*")
    args = parser.parse_args(argv)
    if len(args.paths) != (0 if args.list_files else 1 if args.snapshot_only else 2):
        parser.error("expected SNAPSHOT VIEW, --snapshot-only SNAPSHOT or --list-files")
    if args.list_files:
        print(*PINS.assets, *PINS.shards, sep="\n")
        return 0
    snapshot = args.paths[0].absolute()
    try:
        if args.snapshot_only:
            checkpoint_files(snapshot, args.state, PINS)
        else:
            prepare_view(snapshot, args.paths[1].absolute(), pins=PINS, state=args.state, check=args.check)
    except PinMismatch as exc:
        print(f"Qwen4 NVIDIA checkpoint: {exc}; move the file aside before fetching again", file=sys.stderr)
        return 3
    except IncompleteCheckpoint as exc:
        print(f"Qwen4 NVIDIA checkpoint: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        print(f"Qwen4 NVIDIA checkpoint: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
