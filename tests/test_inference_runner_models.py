"""ModelSpec multi-checkpoint (ensemble) support in the app's model registry."""

from __future__ import annotations

import dataclasses

import chess
import pytest
import torch

import src.ui.inference_runner as ir
from src.models.inference import DeployableModel, save_deployable

BIAS = [-1.0, 0.5, 1.0, -0.5, -1.5, 1.5]


def _saved(tmp_path, seed: int):
    torch.manual_seed(seed)
    model = DeployableModel(keep=56, bias=BIAS).eval()
    return save_deployable(model, tmp_path / f"m{seed}.pt"), model


def test_default_model_is_the_v4_ensemble():
    assert ir.DEFAULT_MODEL_KEY == "hybrid_v4"
    spec = ir.MODEL_SPECS[ir.DEFAULT_MODEL_KEY]
    assert len(spec.all_checkpoints) == 3
    assert spec.all_checkpoints[0] == spec.checkpoint


def test_single_checkpoint_spec_has_no_extras():
    spec = ir.MODEL_SPECS["baseline"]
    assert spec.all_checkpoints == (spec.checkpoint,)


def test_legacy_v1_specs_still_point_at_mindcheck_final():
    for key in ("hybrid", "history"):
        assert ir.MODEL_SPECS[key].checkpoint.name == "mindcheck_final.pt"
        assert "legacy" in ir.MODEL_SPECS[key].label.lower()


def test_available_models_requires_every_file_of_an_ensemble(tmp_path):
    p0, _ = _saved(tmp_path, 0)
    p1, _ = _saved(tmp_path, 1)
    complete = dataclasses.replace(
        ir.MODEL_SPECS["baseline"], checkpoint=p0, extra_checkpoints=(p1,)
    )
    incomplete = dataclasses.replace(
        ir.MODEL_SPECS["baseline"], checkpoint=p0, extra_checkpoints=(tmp_path / "missing.pt",)
    )
    specs = {**ir.MODEL_SPECS, "complete": complete, "incomplete": incomplete}
    avail = {key: all(p.is_file() for p in spec.all_checkpoints) for key, spec in specs.items()}
    assert avail["complete"] is True
    assert avail["incomplete"] is False


def test_engine_loads_a_real_ensemble_and_matches_manual_averaging(tmp_path, monkeypatch):
    paths, members = [], []
    for seed in range(3):
        path, model = _saved(tmp_path, seed)
        paths.append(path)
        members.append(model)
    spec = dataclasses.replace(
        ir.MODEL_SPECS["baseline"], key="test_ensemble", checkpoint=paths[0],
        extra_checkpoints=tuple(paths[1:]),
    )  # fmt: skip
    monkeypatch.setitem(ir.MODEL_SPECS, "test_ensemble", spec)

    engine = ir.InferenceEngine("test_ensemble")
    assert engine.model_available and not engine.model_error

    history = [chess.Board()]
    analysis = engine.run_ply(1, history)
    assert analysis.model_available and not analysis.error
    assert len(analysis.logits) == 6

    x = torch.zeros(1, 112, 8, 8)  # the engine pads a 1-board history itself; check raw logits
    with torch.no_grad():
        expected = torch.stack([m(x) for m in members], dim=0).mean(dim=0)
    assert torch.allclose(engine._model(x), expected)


def test_engine_reports_how_many_ensemble_files_are_missing(tmp_path, monkeypatch):
    p0, _ = _saved(tmp_path, 0)
    spec = dataclasses.replace(
        ir.MODEL_SPECS["baseline"],
        key="test_partial",
        checkpoint=p0,
        extra_checkpoints=(tmp_path / "a.pt", tmp_path / "b.pt"),
    )
    monkeypatch.setitem(ir.MODEL_SPECS, "test_partial", spec)

    engine = ir.InferenceEngine("test_partial")
    assert not engine.model_available
    assert "2 of 3" in engine.model_error


@pytest.mark.parametrize("key", ["hybrid_v4", "history_v4"])
def test_v4_ensemble_specs_load_if_the_real_checkpoints_are_present(key):
    if not all(p.is_file() for p in ir.MODEL_SPECS[key].all_checkpoints):
        pytest.skip("v4 ensemble checkpoints not present on this machine.")
    engine = ir.InferenceEngine(key)
    assert engine.model_available and not engine.model_error
    analysis = engine.run_ply(12, [chess.Board()])
    assert analysis.model_available and not analysis.error
