"""Direct ``Decoder(...)`` checkpoint paths refuse registered #346 arms (reviewer r1 R1.1)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from training import distill_eval, distill_gate, edit_decomposition, window_position
from training.decoding import refuse_arm_checkpoint

ARMS = ("control", "labels_sukun")


def _arm_checkpoint(tmp_path, arm: str) -> Path:
    path = tmp_path / f"{arm}.pt"
    torch.save({"config": {"preset": "h256", "arm": arm}}, path)
    return path


@pytest.mark.parametrize("arm", ARMS)
def test_the_eval_set_path_refuses_a_registered_arm_before_any_manifest_or_weight(
    tmp_path, arm, monkeypatch
):
    import training.decode_evalset as de

    path = _arm_checkpoint(tmp_path, arm)
    called: list[str] = []
    monkeypatch.setattr(de, "load_manifest", lambda _p: called.append("manifest"))
    monkeypatch.setattr(
        distill_eval, "load_student_from_checkpoint",
        lambda *a, **k: called.append("weights"),
    )
    args = SimpleNamespace(
        checkpoint=path, eval_set=tmp_path, ema=False, batch_size=0, split="dev",
        compare_decodes=None, save_decodes=None, json=True,
    )

    with pytest.raises(SystemExit, match="refusing"):
        distill_eval.run_evalset(args, torch.device("cpu"))

    assert called == []


@pytest.mark.parametrize("arm", ARMS)
def test_the_eval_set_cli_refuses_a_registered_arm(tmp_path, arm, monkeypatch):
    import training.decode_evalset as de

    path = _arm_checkpoint(tmp_path, arm)
    called: list[str] = []
    monkeypatch.setattr(de, "load_manifest", lambda _p: called.append("manifest"))
    monkeypatch.setattr(
        distill_eval, "load_student_from_checkpoint",
        lambda *a, **k: called.append("weights"),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        sys, "argv",
        ["cli.py", "--checkpoint", str(path), "--eval-set", str(tmp_path), "--split", "dev",
         "--json"],
    )

    with pytest.raises(SystemExit, match="refusing"):
        distill_eval.main()

    assert called == []


def test_a_non_arm_checkpoint_is_not_refused_by_the_direct_guard(tmp_path):
    path = tmp_path / "student.pt"
    torch.save({"config": {"preset": "h256"}}, path)

    assert refuse_arm_checkpoint(path, "test") is None


@pytest.mark.parametrize(
    "module, extra",
    [
        (distill_gate, ["--audio-root", "clips"]),
        (edit_decomposition, ["--eval-set", "bundle", "--out", "out.json"]),
        (window_position, ["--eval-set", "bundle", "--out", "out.json"]),
        (distill_eval, ["--audio-root", "clips"]),
    ],
    ids=["distill_gate", "edit_decomposition", "window_position", "distill_eval audio-root"],
)
def test_every_direct_checkpoint_decoder_refuses_a_registered_arm(
    tmp_path, module, extra, monkeypatch
):
    path = _arm_checkpoint(tmp_path, "labels_sukun")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(sys, "argv", ["cli.py", "--checkpoint", str(path), *extra])

    with pytest.raises(SystemExit, match="refusing"):
        module.main()
