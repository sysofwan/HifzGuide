"""Selfcheck r1 S1.2 and S1.4 for the confirm.1 producer's wiring (#410, first PR), locked.

``test_verdict_decode_confirm.py`` runs ``produce_confirm_1`` on injected inputs; this file
runs what surrounds it, with the inputs, the harness and the loader patched.

* **S1.2.** ``truth_panel._look_inputs(..., role="fresh.confirm.1")`` reads, checks and cites the
  ``fresh.confirm.1`` decode and identification trees and not ``fresh.look``'s.
  ``confirm_decode.main produce`` loads base and h448 (``load_baselines``), runs
  ``produce_confirm_1`` over ``_confirm_inputs``'s rows, and writes the four files at
  ``<repo>/tools/tadabur/verdict_decodes`` (``--out-dir`` defaults there) with its groups under
  ``--cache-dir/groups``; ``main frame`` loads nothing, reads no harness and writes nothing.
* **S1.4.** Before ``_confirm_inputs`` opens ``<repo>/data/quran.db`` for the placements,
  ``main`` (either subcommand) hashes it and refuses (``ValueError`` naming
  ``quran_db_sha256``, nothing loaded or written) unless it equals the freeze's pin.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from tadabur import tlog_fresh, tlog_ident, tlog_pool, truth_panel
from tadabur import truth_panel_fixtures as fx
from tadabur.tlog_index import sha256_file
from training import confirm_decode, freeze_guard, lineage
from training.test_verdict_decode_confirm import FILES, OUT, Run, _stream

CONFIRM_1 = tlog_fresh.FRESH_ROLES[1]
QURAN_DB = b"synthetic quran.db"


@pytest.fixture(autouse=True)
def fake_audio(monkeypatch):
    monkeypatch.setattr(tlog_pool, "default_audio",
                        lambda data: np.frombuffer(data, dtype=np.float32))


# --- S1.2: the role reaches the trees ----------------------------------------------------------
def _write_tree(directory: Path, role: str, rows: list[dict], *, decoded: bool,
                data_slices: list[dict] | None = None) -> Path:
    """One fresh role's tree the way ``tlog_pool.write_trees`` lays it out."""
    path = Path(directory) / role / "clean.jsonl.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if decoded:
        (path.parent / "meta.json").write_text(json.dumps(
            {"model": tlog_pool.BASE_MODEL, "revision": tlog_pool.BASE_REVISION}),
            encoding="utf-8")
    else:
        lineage.write_provenance(
            Path(directory), kind="label", source="tlog",
            parents=[lineage.base_parent(tlog_ident.BASE_REVISION)], label_files=[path],
            data_slices=data_slices or [])
    return Path(directory)


def _keyed(row: dict, **fields) -> dict:
    return {"split": row["split"], "shard_file": row["shard_file"], "row": row["row"],
            "audio_sha256": row["audio_sha256"], **fields}


def _trees(tmp_path: Path, role: str) -> tuple[Path, Path]:
    decodes = fx.decodes()
    decodes_dir = _write_tree(tmp_path / "decodes", role, [
        _keyed(row, spans=decodes[fx.key(row)]) for row in fx.look_rows()], decoded=True)
    tree = decodes_dir / role / "clean.jsonl.gz"
    ident_dir = _write_tree(tmp_path / "ident", role, [
        _keyed(row, assigned_label=row["assigned_label"], word_from=1, word_to=2,
               straddles=False) for row in fx.look_rows()],
        decoded=False, data_slices=[{"path": str(tree), "sha256": sha256_file(tree)}])
    return decodes_dir, ident_dir


def test_the_confirm_role_reads_and_cites_the_confirm_trees(tmp_path):
    decodes_dir, ident_dir = _trees(tmp_path, CONFIRM_1)
    decodes, _reference_of, citations = truth_panel._look_inputs(
        decodes_dir, ident_dir, fx.look_rows(), {}, role=CONFIRM_1)
    assert set(decodes) == {tlog_pool.row_key(row) for row in fx.look_rows()}
    assert {entry["role"] for entry in citations} >= {f"{CONFIRM_1}.decodes",
                                                      f"{CONFIRM_1}.ident"}
    assert not [entry for entry in citations if tlog_fresh.FRESH_ROLES[0] in entry["role"]]
    assert all(CONFIRM_1 in entry["path"] for entry in citations)


def test_trees_of_the_look_role_are_not_read_for_the_confirm_role(tmp_path):
    decodes_dir, ident_dir = _trees(tmp_path, tlog_fresh.FRESH_ROLES[0])
    with pytest.raises((ValueError, OSError)):
        truth_panel._look_inputs(decodes_dir, ident_dir, fx.look_rows(), {}, role=CONFIRM_1)


# --- S1.2 / S1.4: main's wiring ------------------------------------------------------------------
class Wired:
    def __init__(self, tmp_path: Path, monkeypatch, *, quran_db: bytes = QURAN_DB):
        self.run = Run(tmp_path, monkeypatch)
        database = self.run.repo / "data" / "quran.db"
        database.parent.mkdir(parents=True)
        database.write_bytes(QURAN_DB)
        self.run.record["pins"]["quran_db_sha256"] = sha256_file(database)
        database.write_bytes(quran_db)
        self.loads: list = []
        self.inputs: list = []
        self.harness: list = []
        run = self.run
        monkeypatch.setattr(freeze_guard, "_validated_freeze", lambda: run.record)

        def inputs(args, record):
            self.inputs.append(args)
            arguments = run.carve_arguments()
            return (run.rows, arguments["decodes"], arguments["reference_of"],
                    arguments["muraja_placement"])

        def observed(record):
            self.harness.append(record)
            return run.commit, run.harness

        monkeypatch.setattr(confirm_decode, "_confirm_inputs", inputs)
        monkeypatch.setattr(confirm_decode, "_observed_harness", observed)
        monkeypatch.setattr(confirm_decode, "load_baselines",
                            lambda models: self.loads.append(tuple(models)) or run.decoders)
        monkeypatch.setattr(tlog_pool, "shard_rows", _stream(run.calls, len(run.rows)))
        self.cache = tmp_path / "cache"

    def arguments(self, command: str) -> list[str]:
        common = ["--repo", str(self.run.repo), "--ident-dir", "ident", "--decodes-dir", "decodes"]
        if command == "frame":
            return ["frame", *common]
        return ["produce", *common, "--cache-dir", str(self.cache)]

    def main(self, command: str) -> int:
        return confirm_decode.main(self.arguments(command))


@pytest.fixture
def wired(tmp_path, monkeypatch) -> Wired:
    return Wired(tmp_path, monkeypatch)


def test_produce_loads_both_baselines_and_writes_the_four_files_at_the_default_paths(wired):
    assert wired.main("produce") == 0
    assert wired.loads == [("base", "h448")]
    assert wired.run.out == wired.run.repo / OUT
    assert wired.run.written() == FILES
    assert (wired.cache / "groups").is_dir()
    assert [(args.ident_dir, args.decodes_dir) for args in wired.inputs] == [
        (Path("ident"), Path("decodes"))]


def test_frame_loads_nothing_reads_no_harness_and_writes_nothing(wired, monkeypatch, capsys):
    scratch = wired.run.scratch
    monkeypatch.chdir(scratch)
    before = sorted(scratch.rglob("*"))
    assert wired.main("frame") == 0
    assert wired.loads == [] and wired.harness == [] and wired.run.calls == []
    assert sorted(scratch.rglob("*")) == before
    assert capsys.readouterr().out.strip()  # the carve's own counts


@pytest.mark.parametrize("command", ["frame", "produce"])
def test_a_changed_quran_db_is_refused_before_the_inputs_or_a_load(tmp_path, monkeypatch, command):
    wired = Wired(tmp_path, monkeypatch, quran_db=QURAN_DB + b" edited")
    with pytest.raises(ValueError, match="quran_db_sha256"):
        wired.main(command)
    assert wired.inputs == [] and wired.loads == []
    assert wired.run.written() == set()
