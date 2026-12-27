# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Opt-in prefill indexer kernels (ATOM_K31_MQA_DIR / ATOM_K31_IDX_FUSED):
loaded by path, and `_score_concat_passes` routes bands to them only when set."""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1] / "atom/model_ops/indexer"


def _load_ext(monkeypatch, mqa_dir="", idx_dir=""):
    monkeypatch.setenv("ATOM_K31_MQA_DIR", mqa_dir)
    monkeypatch.setenv("ATOM_K31_IDX_FUSED", idx_dir)
    spec = importlib.util.spec_from_file_location("ext_kernels_t", ROOT / "ext_kernels.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_unset_loads_nothing(monkeypatch):
    m = _load_ext(monkeypatch)
    assert m.mqa is None and m.idx is None


def test_dirs_load_their_modules_by_path(monkeypatch, tmp_path):
    (tmp_path / "mqa_logits_hk.py").write_text("def fp8_mqa_logits(**kw):\n    return 'mine'\n")
    (tmp_path / "idx_fused.py").write_text("NAME = 'fused'\n")
    m = _load_ext(monkeypatch, str(tmp_path), str(tmp_path))
    assert m.mqa() == "mine" and m.idx.NAME == "fused"


def _score(ext, stable, wants=lambda first: False):
    """The production `_score_concat_passes` over one pass of two bands."""
    calls = []
    tree = ast.parse((ROOT / "score.py").read_text())
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_score_concat_passes"]
    ns = {
        "ext_kernels": ext,
        "fp8_mqa_logits": lambda **kw: calls.append(("aiter", kw["Q"].shape[0])),
        "top_k_per_row_decode": lambda *a, **kw: calls.append(("topk", a[4])),
        "_gather_pass_keys": lambda cache, keys, p: ("k", "s"),
        "_all_gather_slot": lambda *a: calls.append("gather"),
        "get_dcp_group": lambda: None,
    }
    exec(compile(ast.Module(body=fn, type_ignores=[]), "score.py", "exec"), ns)  # noqa: S102
    p = SimpleNamespace(lo=0, hi=6, stride=6, key_base=0, bands=((0, 4), (4, 6)), world=1, row_base=0, rank=0)
    rows = SimpleNamespace(
        concat=SimpleNamespace(row_starts=torch.zeros(6, dtype=torch.int32)),
        workspace=SimpleNamespace(packed_logits=lambda: torch.zeros(64)),
        passes=(p,), packed_offsets=torch.zeros(6, dtype=torch.int64),
        row_ends=torch.ones(6, dtype=torch.int32), width=8,
    )  # fmt: skip
    if ext.idx is not None:
        ext.idx.wants = lambda q, *a: wants(q.shape[0])
        ext.idx.sample_keys = lambda *a: calls.append("sample") or "S"
        ext.idx.band_topk = lambda q, *a, **kw: (calls.append(("fused", q.shape[0])), kw["pending"].append(1))
        ext.idx.finish = lambda pending: calls.append(("finish", len(pending)))
    ns["_score_concat_passes"](torch.zeros(6, 2), torch.zeros(6, 2), None, rows, 2048, stable, torch.zeros(6, 2048))
    return calls


def test_plain_bands_take_aiter_then_topk():
    calls = _score(SimpleNamespace(mqa=None, idx=None), stable=False)
    assert calls == [("aiter", 4), ("topk", 4), ("aiter", 2), ("topk", 2)]


def test_mqa_dir_replaces_the_logits_kernel():
    seen = []
    ext = SimpleNamespace(mqa=lambda **kw: seen.append(kw["Q"].shape[0]), idx=None)
    calls = _score(ext, stable=False)
    assert seen == [4, 2] and calls == [("topk", 4), ("topk", 2)]


@pytest.mark.parametrize("stable", [False, True])
def test_fused_takes_the_bands_it_wants_unless_stable(stable):
    ext = SimpleNamespace(mqa=None, idx=SimpleNamespace())
    calls = _score(ext, stable=stable, wants=lambda rows: rows == 4)
    if stable:  # stable top-k never goes to the fused path
        assert calls == [("aiter", 4), ("topk", 4), ("aiter", 2), ("topk", 2)]
    else:
        assert calls == ["sample", ("fused", 4), ("aiter", 2), ("topk", 2), ("finish", 1)]
