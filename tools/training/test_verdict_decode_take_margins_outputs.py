"""Sol r2 R2.2 and R2.3: take margins publish only under their model's names, all or nothing, locked.

Added after ``test_verdict_decode_take_margins_frozen.py`` (whose ``Frozen`` world it reuses; that
file stands unchanged).

* **R2.2.** ``--out``'s basename must be ``<model>.take_margins.json``. The two frozen take
  manifests hold the same 350 ordered WAV digests, so base's margins under h448's name would
  pass the readout's parallel-list check. Any other basename -- the other model's name, a bare
  ``take_margins.json``, the provenance sidecar's own name (``provenance.<model>.take_margins.json``) -- is a ``ValueError`` before a
  decoder loads, and nothing is written.
* **R2.3.** A refusal at any point leaves neither final file, and a run never touches a file it
  did not create. Sol's reproduction: a checksum-identical copy of the frozen manifest under a
  scratch name carrying an excluded lineage alias (``c95``) passes the input and producer checks
  and then fails ``lineage.write_provenance``; the artifact must not be left behind, so a retry
  with the original manifest succeeds instead of finding an existing output.
"""

from __future__ import annotations

import json
import shutil

import pytest

from training.test_verdict_decode_take_margins_frozen import Frozen

OTHER = {"base": "h448", "h448": "base"}


@pytest.fixture(params=["base", "h448"])
def frozen(request, tmp_path, monkeypatch) -> Frozen:
    return Frozen(tmp_path, monkeypatch, request.param)


# --- R2.2: the names are the model's ----------------------------------------------------------------
@pytest.mark.parametrize("name", [
    "{other}.take_margins.json", "take_margins.json", "{model}.json", "{model}.margins.json",
    "provenance.{model}.take_margins.json", "{model}.take_margins.json.bak"])
def test_an_output_not_named_for_the_model_is_refused_before_a_load(frozen, name):
    wrong = frozen.out.with_name(name.format(model=frozen.model, other=OTHER[frozen.model]))
    frozen.out = wrong
    frozen.provenance = wrong.with_name(f"provenance.{wrong.stem}.json")
    with pytest.raises(ValueError):
        frozen.main()
    assert frozen.loads == [] and frozen.scored == []
    assert not wrong.parent.exists() or list(wrong.parent.iterdir()) == []


def test_the_models_own_name_is_still_accepted(frozen):
    assert frozen.main() == 0
    assert json.loads(frozen.out.read_text(encoding="utf-8"))["margins"]


# --- R2.3: nothing is left behind by a refusal --------------------------------------------------------
def _aliased_copy(frozen: Frozen):
    """The frozen manifest's bytes under a scratch name that names excluded lineage."""
    scratch = frozen.out.parent.parent / "scratch" / "c95.manifest.json.gz"
    scratch.parent.mkdir(parents=True)
    shutil.copyfile(frozen.world.manifest, scratch)
    return scratch


def test_a_provenance_refusal_leaves_neither_final_file(frozen):
    with pytest.raises((SystemExit, ValueError)):
        frozen.main(manifest=_aliased_copy(frozen))
    assert frozen.nothing_written()


def test_a_run_refused_after_scoring_can_be_retried_with_the_right_manifest(frozen):
    with pytest.raises((SystemExit, ValueError)):
        frozen.main(manifest=_aliased_copy(frozen))
    assert frozen.main() == 0
    assert frozen.out.is_file() and frozen.provenance.is_file()


def test_a_refused_run_leaves_a_neighbouring_file_as_it_was(frozen):
    neighbour = frozen.out.with_name("notes.txt")
    neighbour.parent.mkdir(parents=True)
    neighbour.write_bytes(b"not this run's")
    with pytest.raises((SystemExit, ValueError)):
        frozen.main(manifest=_aliased_copy(frozen))
    assert neighbour.read_bytes() == b"not this run's"
    assert frozen.nothing_written()
