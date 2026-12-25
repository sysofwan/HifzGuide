"""The verdict readout's entry point: it refuses without a completed freeze, binds the run to it
and decodes nothing (#348, PR 2), written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
``training.verdict_readout.run(run_dir)`` takes a verdict grade run (``training.verdict_grades``),
reads the freeze through ``training.freeze_guard`` (the committed ``docs/clean-tlog-freeze.md`` and
``.json`` pair, validated by ``freeze_record.validate``) and returns a JSON-able dict:
``schema "clean-tlog-verdict-readout/1"``, ``freeze_record_sha256``, ``statistics`` (the record's
section-7 block), ``rows`` (``training.verdict_registry``'s ids) and ``verdicts`` (per arm, the
bars). It never loads a model, never calls the guard's decode check and never runs the harness.

* Without a completed freeze (nothing committed, files untracked, the record edited after the
  commit, a record that is not ``complete``) it raises ``SystemExit`` naming
  ``clean-tlog-freeze``.
* A run whose header names another record digest is a ``ValueError`` naming
  ``freeze_record_sha256``.
* Section 7 exactly: B = 10,000, seed ``clean-tlog-verdict-2026-12``; a record whose
  ``statistics.seed_int`` is not that seed's integer is refused (``ValueError`` naming
  ``seed_int``).
"""

from __future__ import annotations

import json

import pytest

from training import freeze_guard, muraja_policy
from training import verdict_readout_fixtures as fx
from training import verdict_readout_oracle as oracle


@pytest.fixture(scope="module")
def readout(tmp_path_factory):
    return fx.readout(tmp_path_factory.mktemp("run"))


@pytest.mark.parametrize("state", ["missing", "untracked", "edited"])
def test_the_readout_refuses_to_run_without_a_completed_freeze(tmp_path, state):
    with pytest.raises(SystemExit, match="clean-tlog-freeze"):
        fx.readout(tmp_path, state=state)


def test_the_readout_refuses_a_record_that_is_not_complete(tmp_path):
    rec = fx.record()
    rec["status"] = "draft"
    with pytest.raises(SystemExit, match="clean-tlog-freeze"):
        fx.readout(tmp_path, rec=rec)


def test_a_run_bound_to_another_freeze_is_refused(tmp_path):
    with pytest.raises(ValueError, match="freeze_record_sha256"):
        fx.readout(tmp_path, header_edit=lambda h: h.update(freeze_record_sha256="00" * 32))


def test_the_readout_names_its_schema_and_the_freeze_it_read(tmp_path, readout):
    assert readout["schema"] == "clean-tlog-verdict-readout/1"
    with fx.checkout(tmp_path) as (_, sha):
        assert readout["freeze_record_sha256"] == sha


def test_the_statistics_block_is_sections_7_and_the_records(readout):
    rec = fx.record()
    assert readout["statistics"] == rec["statistics"]
    assert readout["statistics"]["replicates"] == oracle.REPLICATES == 10_000
    assert readout["statistics"]["seed"] == oracle.SEED
    assert readout["statistics"]["seed_int"] == oracle.SEED_INT


def test_a_record_whose_seed_integer_is_not_the_signed_seeds_is_refused(tmp_path):
    rec = fx.record()
    rec["statistics"]["seed_int"] = 20261008
    with pytest.raises(ValueError, match="seed_int"):
        fx.readout(tmp_path, rec=rec)


def test_the_readout_is_deterministic(tmp_path, readout):
    again = fx.readout(tmp_path)
    assert json.dumps(again, sort_keys=True) == json.dumps(readout, sort_keys=True)


def test_the_readout_decodes_nothing_and_runs_no_harness(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the readout must read grade files only")

    monkeypatch.setattr(freeze_guard, "require_frozen", refuse)
    monkeypatch.setattr(freeze_guard, "require_tau_s", refuse)
    monkeypatch.setattr(muraja_policy, "require_harness", refuse)
    assert fx.readout(tmp_path)["rows"]["H1"]["status"] == "computed"
