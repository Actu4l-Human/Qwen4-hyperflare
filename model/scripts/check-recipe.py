"""Check dependency compatibility and numeric regressions in the patched recipe tree."""

from __future__ import annotations

import argparse
import ast
from collections.abc import Mapping
from dataclasses import dataclass
import importlib.metadata
import math
from pathlib import Path
import sys
from types import ModuleType
import tomllib
import unittest
from unittest.mock import patch

import pytest
import torch


TESTS = (
    "test_qwen4_fp32_ple_scalar_is_losslessly_bound_to_b12x",
    "test_qwen4_modelopt_preserves_both_expert_weight_scales",
)


def load_selected(path: Path, namespace: dict, **expected: type[ast.stmt]) -> None:
    # Avoid GPU-only module imports. This selects code from the pinned sources;
    # it is not a sandbox for arbitrary checkout contents.
    selected = {}
    for node in ast.parse(path.read_bytes(), filename=str(path)).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            name = node.name
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        else:
            continue
        if name in expected:
            if type(node) is not expected[name] or name in selected:
                raise SystemExit(f"{path}: unexpected or duplicate definition of {name}")
            selected[name] = node
    missing = expected.keys() - selected.keys()
    if missing:
        raise SystemExit(f"{path}: missing required definitions: {', '.join(sorted(missing))}")
    exec(compile(ast.Module(body=list(selected.values()), type_ignores=[]), str(path), "exec"), namespace)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe_root", type=Path, help="pinned local recipe checkout with the patch applied")
    args = parser.parse_args()
    qwen = args.recipe_root / "hyperflare_recipes/recipes/qwen38"
    torch.set_default_device("cpu")
    cases = ModuleType("_qwen4_recipe_cpu_cases")
    sys.modules[cases.__name__] = cases
    namespace = vars(cases)
    namespace.update(dataclass=dataclass, Mapping=Mapping, math=math, isfinite=math.isfinite, pytest=pytest, torch=torch)
    load_selected(qwen / "geometry.py", namespace,
                  QwenGeometry=ast.ClassDef, QWEN38_GEOMETRY=ast.Assign, QWEN4_35B_GEOMETRY=ast.Assign)
    namespace['importlib'] = importlib
    load_selected(qwen / "checkpoint_schema.py", namespace, TEXT_PREFIX=ast.Assign,
                  TRANSFORMERS_VERSION=ast.Assign, require_transformers_version=ast.FunctionDef)
    load_selected(qwen / "ple.py", namespace, _fp8_lookup_scale=ast.FunctionDef)
    load_selected(qwen / "weights.py", namespace, _expert_scale_vectors=ast.FunctionDef)
    load_selected(args.recipe_root / "tests/recipes/test_qwen4_35b_fp8_ple_mtp.py", namespace,
                  **dict.fromkeys(TESTS, ast.FunctionDef))
    def test_transformers_guard():
        lock = Path(__file__).resolve().parents[2] / 'requirements/uv.lock'
        packages = tomllib.loads(lock.read_text())['package']
        pinned, = (p['version'] for p in packages if p['name'] == 'transformers')
        with patch.object(importlib.metadata, 'version', return_value=pinned):
            cases.require_transformers_version('Qwen preparation')
        with patch.object(importlib.metadata, 'version', return_value='5.23.0'):
            with pytest.raises(RuntimeError, match='found 5[.]23[.]0'):
                cases.require_transformers_version('Qwen preparation')

    suite = unittest.TestSuite(unittest.FunctionTestCase(namespace[name]) for name in TESTS)
    suite.addTest(unittest.FunctionTestCase(test_transformers_guard))
    return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
