"""CPU checks for the fused SM90 wheel/dispatcher integration.

The real public wrappers call ops defined with the production C++ schemas.
Only CUDA allocation/launch is substituted; this catches tuple-vs-flat ABI
mismatches and lost ring/lag metadata without loading a compiled extension.
"""
from __future__ import annotations

import ast
import importlib.util
import re
import types
import unittest
from pathlib import Path
from typing import Optional, Tuple, Union

import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("sm90_weight_contract", ROOT / "deep_gemm/mega/mxfp4.py")
mxfp4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mxfp4)


def dispatcher_schemas():
    text = (ROOT / "csrc/torch_library_api.cpp").read_text()
    macros = dict(re.findall(r"^#define (DG_\w+) (.+)$", text, re.MULTILINE))

    def expand(expr):
        return "".join(ast.literal_eval(t) if t.startswith('"') else expand(macros[t])
                       for t in re.findall(r'"(?:\\.|[^"\\])*"|DG_\w+', expr))

    wanted = {"get_token_alignment_for_sm90_fused_mega_moe",
              "get_symm_buffer_size_for_sm90_fused_mega_moe",
              "slice_symm_buffer_for_sm90_fused_mega_moe",
              "sm90_fused_fp8_mega_moe", "sm90_fused_fp8_mxfp4_mega_moe", "fp8_mega_moe"}
    schemas = {}
    for expr in re.findall(r"m\.def\((.*?)\);", text, re.DOTALL):
        schema = expand(expr)
        if schema.partition("(")[0] in wanted:
            schemas[schema.partition("(")[0]] = schema
    assert set(schemas) == wanted
    return schemas


def load_definitions(relative_path, names, namespace):
    path = ROOT / relative_path
    nodes = [n for n in ast.parse(path.read_text()).body
             if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    tree = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), namespace)


class FusedTorchLibraryContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schemas = dispatcher_schemas()
        cls.library = torch.library.Library("sm90_fused_binding_contract", "DEF")
        for schema in cls.schemas.values():
            cls.library.define(schema)
        cls.ops = torch.ops.sm90_fused_binding_contract
        cls.library.impl("get_token_alignment_for_sm90_fused_mega_moe", lambda: 128)
        cls.library.impl("get_symm_buffer_size_for_sm90_fused_mega_moe", lambda *args: (1024, 64, 7))
        cls.library.impl("slice_symm_buffer_for_sm90_fused_mega_moe", lambda buffer, *args: [buffer[i:i + 1] for i in range(8)], "CPU")
        for name in ("fp8_mega_moe", "sm90_fused_fp8_mega_moe", "sm90_fused_fp8_mxfp4_mega_moe"):
            names = [a.name for a in torch._C.parse_schema(cls.schemas[name]).arguments]

            def kernel(*args, _names=names):
                a = dict(zip(_names, args))
                value = a["num_tokens_bound"] + a.get("l2_lag_encoded", 0) + 100 * a.get("split_k", False)
                a["y"].fill_(value)
                if a["cumulative_local_expert_recv_stats"] is not None:
                    a["cumulative_local_expert_recv_stats"].add_(1)
                a["sym_buffer"].fill_(3)

            cls.library.impl(name, kernel, "CPU")

    def setUp(self):
        self.group = types.SimpleNamespace(size=lambda: 1, rank=lambda: 0, barrier=lambda: None)
        tensor = torch.empty
        proxy = types.SimpleNamespace(
            empty=lambda n, **kw: tensor(n, dtype=kw["dtype"], device="cpu"),
            int8=torch.int8, cuda=types.SimpleNamespace(synchronize=lambda: None))
        self.ns = dict(torch=proxy, types=types, Optional=Optional, Tuple=Tuple, Union=Union,
                       _C=self.ops, _validate_processed_mxfp4_kernel_weights=mxfp4._validate_processed_mxfp4_kernel_weights)
        load_definitions("deep_gemm/mega/sm90_fused.py",
                         {"_default_l2_act_sf_gran_k_sm90_fused", "SM90FusedSymmBuffer", "fp8_mxfp4_mega_moe"}, self.ns)
        self.ns["align"] = lambda n, a: (n + a - 1) // a * a
        self.ns["SM90SymmBuffer"] = type("LegacyBuffer", (), {})
        load_definitions("sgl_deep_gemm/__init__.py",
                         {"get_symm_buffer_for_sm90_mega_moe", "fp8_mega_moe"}, self.ns)

    def buffer(self):
        return self.ns["get_symm_buffer_for_sm90_mega_moe"](
            self.group, 1, 6, 1, 512, 256, fused=True)

    def test_buffer_keeps_alignment_ring_lag_and_aliases(self):
        buffer = self.buffer()
        self.assertEqual((buffer.num_max_tokens_per_rank, buffer.num_ring_tokens, buffer.l2_lag_encoded), (128, 64, 7))
        buffer.x.fill_(9)
        self.assertEqual(buffer.buffer[0].item(), 9)
        self.assertEqual(buffer.handle.buffer_ptrs, [buffer.buffer.data_ptr()])
        buffer.destroy()
        self.assertIsNone(buffer.buffer)
        self.assertIsNone(buffer.l1_acts)

    def test_mxfp4_flat_triples_stats_and_split_k(self):
        l1 = (torch.full((1, 512, 256), 0x21, dtype=torch.int8), torch.full((1, 512, 16), 127, dtype=torch.uint8))
        l2 = (torch.full((1, 512, 128), 0x43, dtype=torch.int8), torch.full((1, 512, 8), 127, dtype=torch.uint8))
        weights = mxfp4.transform_weights_for_fp8_mxfp4_fused_mega_moe_sm90(l1, l2, layout="tiled")
        buffer = self.buffer()
        y = torch.empty((1, 512), dtype=torch.bfloat16)
        stats = torch.zeros(1, dtype=torch.int32)
        self.ns["fp8_mxfp4_mega_moe"](y, *weights, buffer, stats, num_tokens_bound=6, split_k=True)
        self.assertTrue(torch.all(y == 113))
        self.assertEqual(stats.item(), 1)
        self.assertTrue(torch.all(buffer.buffer == 3))

    def test_fp8_fused_and_legacy_preserve_token_bound(self):
        weights = ((torch.ones(1), torch.ones(1)), (torch.ones(1), torch.ones(1)))
        for fused in (False, True):
            buffer = self.buffer()
            if not fused:
                legacy = self.ns["SM90SymmBuffer"]()
                legacy.__dict__.update(buffer.__dict__)
                buffer = legacy
            y = torch.empty((1, 512), dtype=torch.bfloat16)
            self.ns["fp8_mega_moe"](y, *weights, buffer, num_tokens_bound=6)
            self.assertTrue(torch.all(y == (13 if fused else 6)))

    def test_wave_options_require_fused_buffer(self):
        with self.assertRaisesRegex(ValueError, "fused=True"):
            self.ns["get_symm_buffer_for_sm90_mega_moe"](
                self.group, 1, 6, 1, 512, 256, num_experts_per_wave=1)

    def test_source_and_wheel_wrappers_match(self):
        for name in ("get_symm_buffer_for_sm90_mega_moe", "fp8_mega_moe"):
            nodes = []
            for rel in ("deep_gemm/__init__.py", "sgl_deep_gemm/__init__.py"):
                nodes.append(next(n for n in ast.parse((ROOT / rel).read_text()).body
                                  if isinstance(n, ast.FunctionDef) and n.name == name))
            self.assertEqual(ast.dump(nodes[0]), ast.dump(nodes[1]))


if __name__ == "__main__":
    unittest.main()
