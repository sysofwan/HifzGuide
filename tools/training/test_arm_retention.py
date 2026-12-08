"""What a run leaves on disk: the final-step keeper and at most two rolling snapshots (PRD #333 S4,
issue #346, architect r12 Q3), written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
* There is no "best" checkpoint: choosing one needs a metric fixed in advance, and the verdict is
  read from the keeper. The keeper is the final step's ``checkpoint.pt``, as today.
* A run that saves every ``save_every`` steps keeps, beside ``checkpoint.pt``, the **two most
  recent earlier** saves as ``checkpoint.step<N>.pt`` (``N`` the step it holds, zero-padding
  allowed): crash and diagnostic copies, 1.9 GB each, so disk stays bounded however long the run.
  Each is a full checkpoint whose ``step`` is its ``N``. A timed prefix saves nothing.
"""

from __future__ import annotations

import re

import pytest

torch = pytest.importorskip("torch")

from training import distill_train as dt  # noqa: E402
from training.test_arm_config import _ArmBatches, _config  # noqa: E402
from training.test_distill_train import _CPUTorch, _PlainOutput  # noqa: E402


def _train_saving(tmp_path, monkeypatch, *, steps: int, save_every: int):
    out_dir = tmp_path / "run"
    init_from = tmp_path / "h448.pt"
    init_from.write_bytes(b"h448 stands in for the warm start")
    config = _config("control", out_dir=str(out_dir), mix="tlog=3,tadabur=1", batch_size=4,
                     num_workers=1, steps=steps, save_every=save_every)
    loader = _ArmBatches(labelled=False)
    monkeypatch.setattr(dt, "torch", _CPUTorch())
    monkeypatch.setattr(dt, "load_run_teacher", lambda *a, **k: torch.nn.Linear(1, 1))
    monkeypatch.setattr(dt, "build_student", lambda spec, num_classes=43: torch.nn.Linear(1, 1))
    monkeypatch.setattr(dt, "FeatureProjector", lambda *a, **k: torch.nn.Linear(1, 1))
    monkeypatch.setattr(dt, "build_dataloaders", lambda config: (loader, loader))
    monkeypatch.setattr(dt, "evaluate", lambda *a, **k: {})
    monkeypatch.setattr(dt, "forward_step", lambda teacher_in, *a, **k: _PlainOutput(
        sum(p.sum() for p in a[2].parameters()) * 0.0))
    monkeypatch.setattr(dt, "load_student_weights", lambda *a, **k: 0)
    dt.train(config, init_from=init_from)
    return out_dir


def _snapshot_steps(out_dir) -> list[int]:
    return sorted(int(re.fullmatch(r"checkpoint\.step0*(\d+)\.pt", path.name).group(1))
                  for path in out_dir.glob("checkpoint.step*.pt"))


def test_a_run_keeps_the_final_step_and_the_two_saves_before_it(tmp_path, monkeypatch):
    out_dir = _train_saving(tmp_path, monkeypatch, steps=10, save_every=2)

    assert _snapshot_steps(out_dir) == [6, 8]
    assert torch.load(out_dir / "checkpoint.pt", weights_only=False)["step"] == 10


def test_each_snapshot_is_a_checkpoint_of_the_step_it_names(tmp_path, monkeypatch):
    out_dir = _train_saving(tmp_path, monkeypatch, steps=10, save_every=2)

    assert _snapshot_steps(out_dir) == [6, 8]
    for step in _snapshot_steps(out_dir):
        (path,) = [p for p in out_dir.glob("checkpoint.step*.pt")
                   if int(re.search(r"(\d+)", p.name).group(1)) == step]
        state = torch.load(path, weights_only=False)
        assert state["step"] == step
        assert {"student", "projector", "optimizer", "scheduler", "config"} <= set(state)


def test_a_short_run_keeps_what_it_saved(tmp_path, monkeypatch):
    out_dir = _train_saving(tmp_path, monkeypatch, steps=5, save_every=2)

    assert _snapshot_steps(out_dir) == [2, 4]
    assert torch.load(out_dir / "checkpoint.pt", weights_only=False)["step"] == 5


def test_nothing_but_the_keeper_and_its_snapshots_is_a_checkpoint(tmp_path, monkeypatch):
    out_dir = _train_saving(tmp_path, monkeypatch, steps=10, save_every=2)

    names = sorted(path.name for path in out_dir.glob("*.pt"))
    assert "checkpoint.pt" in names
    assert not [name for name in names if "best" in name]
    assert all(name == "checkpoint.pt" or re.fullmatch(r"checkpoint\.step\d+\.pt", name)
               for name in names)
    assert len(names) == 3
