"""Check that every shipped patch applies to the pinned sources of every release.

FLARE_VERSION selects a release from tools/qwen4_setup.py. The launcher builds its
exporter and runtime from that release plus these patches, so a patch that no
longer applies is the one way a release stops being usable. CPU only.

Pass existing Git repositories that contain the pinned commits to avoid fetching:
  scripts/check-patches.py --hyperflare DIR --recipes DIR
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import qwen4_setup as setup  # noqa: E402

IGNITION = ("patches/hyperflare-prepare-deps.patch", "patches/hyperflare-no-gpu-kv-codec.patch",
            "patches/hyperflare-forward-cache-python.patch")
# Documented manual builds: each stack goes on top of the managed runtime patches.
RUNTIME_LAB = {
    "hybrid-draft": ("hyperflare-hybrid-draft.patch",),
    "adaptive-draft": ("hyperflare-hybrid-draft.patch", "hyperflare-adaptive-draft.patch"),
    "pr1416": ("hyperflare-pr1416-speculative-batch-recheck.patch",),
    "prefix-coalesce": ("hyperflare-prefix-coalesce.patch",),
}
# Measured recipe candidates that are not part of a managed exporter; each goes on the default stack.
RECIPE_LAB = {
    "pr713": ("patches/hyperflare-recipes-pr713-overlap-schedules.patch",),
    "gb10-l2": ("patches/hyperflare-recipes-gb10-l2.patch",),
}
SOURCES = {"hyperflare": "https://github.com/NVIDIA/hyperflare-inference.git",
           "recipes": "https://github.com/local-inference-lab/hyperflare-recipes.git"}


def git(tree: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, text=True)


def checkout(origin: Path, revision: str, source: str | None, name: str) -> None:
    """Create a bare object store holding one pinned commit, from a local repository or the network."""
    subprocess.run(["git", "init", "-q", "--bare", str(origin)], check=True)
    if source:
        # An existing checkout: borrow its objects instead of copying or fetching them.
        objects = subprocess.run(["git", "-C", source, "rev-parse", "--git-path", "objects"],
                                 check=True, capture_output=True, text=True).stdout.strip()
        alternates = origin / "objects/info/alternates"
        alternates.write_text(str((Path(source) / objects).resolve()) + "\n")
    else:
        subprocess.run(["git", "-C", str(origin), "fetch", "-q", "--no-tags", "--depth=1", SOURCES[name], revision],
                       check=True)
    if git(origin, "cat-file", "-e", f"{revision}^{{commit}}").returncode:
        raise SystemExit(f"{name}: pinned commit {revision} is not available")


def apply_stack(origin: Path, revision: str, tree: Path, patches: tuple[Path, ...]) -> str | None:
    """Apply patches in order to a fresh checkout. Return the first failure, or None."""
    subprocess.run(["git", "-C", str(origin), "worktree", "add", "-q", "--detach", str(tree), revision], check=True)
    for patch in patches:
        result = git(tree, "apply", str(patch))
        if result.returncode:
            return f"{patch.name}: {(result.stderr.strip().splitlines() or ['git apply failed'])[0]}"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hyperflare", help="local Git repository that contains the pinned Hyperflare commits")
    parser.add_argument("--recipes", help="local Git repository that contains the pinned recipe commits")
    args = parser.parse_args()
    failures = []
    for name, digest in setup.INPUTS.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            failures.append(f"{name}: SHA-256 differs from tools/qwen4_setup.py")
    for name, digest in setup._VISION_PATCHES.items():
        if hashlib.sha256((ROOT / "patches" / name).read_bytes()).hexdigest() != digest:
            failures.append(f"patches/{name}: SHA-256 differs from tools/qwen4_setup.py")
    stacks = 0
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for release, (hyperflare, recipes) in setup.RELEASES.items():
            hf_origin, rec_origin = root / f"hyperflare-{release}.git", root / f"recipes-{release}.git"
            checkout(hf_origin, hyperflare, args.hyperflare, "hyperflare")
            checkout(rec_origin, recipes, args.recipes, "recipes")
            runtime = tuple(ROOT / "patches" / name for name in setup._VISION_PATCHES)
            cases = [("ignition", hf_origin, hyperflare, tuple(ROOT / p for p in IGNITION)),
                     ("runtime", hf_origin, hyperflare, runtime)]
            cases += [(f"runtime + {name}", hf_origin, hyperflare, runtime + tuple(ROOT / "patches" / p for p in lab))
                      for name, lab in RUNTIME_LAB.items()]
            cases += [(f"exporter {variant}", rec_origin, recipes, tuple(ROOT / p for p in patches))
                      for variant, patches in setup.VARIANTS.items()]
            cases += [(f"exporter multi-vision + {name}", rec_origin, recipes,
                       tuple(ROOT / p for p in (*setup.VARIANTS["multi-vision"], *lab)))
                      for name, lab in RECIPE_LAB.items()]
            for index, (label, origin, revision, patches) in enumerate(cases):
                error = apply_stack(origin, revision, root / f"tree-{release}-{index}", patches)
                stacks += 1
                print(f"{'ok  ' if error is None else 'FAIL'} Hyperflare {release}: {label} ({len(patches)} patches)"
                      + (f": {error}" if error else ""))
                if error:
                    failures.append(f"Hyperflare {release}: {label}: {error}")
    shipped = {p.name for p in (ROOT / "patches").glob("*.patch")}
    used = {Path(p).name for p in (*IGNITION, *setup.INPUTS, *setup._VISION_PATCHES)}
    used |= {Path(p).name for stack in (*RUNTIME_LAB.values(), *RECIPE_LAB.values()) for p in stack}
    for name in sorted(shipped - used):
        failures.append(f"patches/{name}: shipped but not part of any checked stack")
    print(f"{stacks} stacks, {len(shipped)} shipped patches, {len(failures)} failures")
    for failure in failures:
        print(f"  {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
