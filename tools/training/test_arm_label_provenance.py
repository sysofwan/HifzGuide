"""The label set a run trained on, named in its provenance by the run that wrote it and by a
digest of its shard listing (PRD #333 S4, issue #346), written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
* ``training.tlog_labels.shard_listing_digest(manifest_path) -> str``: a 64-hex SHA-256 over the
  set's shard listing -- every shard's path and SHA-256 as the manifest records them. It changes
  with any shard's digest or path and does not depend on the order the manifest lists them in.
* ``TrainConfig.label_run_id`` (default ``""``): the #342 run directory the label set came from
  (e.g. ``2026-12-07-full-r2``).
* A run whose config names a label set writes, beside the existing ``label_set`` slice (which is
  unchanged), one more ``data_slices`` entry
  ``{"name": "label_run", "run_id": <label_run_id>, "shards_sha256": <the digest above>}``. The
  control has neither.
"""

from __future__ import annotations

import json
import re

import pytest

torch = pytest.importorskip("torch")

from tadabur.tlog_index import sha256_file  # noqa: E402
from training import distill_train as dt  # noqa: E402
from training import lineage  # noqa: E402
from training import tlog_labels as tl  # noqa: E402
from training.test_arm_config import _config  # noqa: E402
from training.test_tlog_label_set import _write  # noqa: E402

RUN_ID = "2026-12-07-full-r2"


def _rewrite(manifest_path, edit) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    edit(manifest)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_the_digest_is_a_sha256_of_the_shard_listing(tmp_path):
    digest = tl.shard_listing_digest(_write(tmp_path / "set"))

    assert re.fullmatch(r"[0-9a-f]{64}", digest)


def test_the_digest_is_the_same_for_the_same_set_read_again(tmp_path):
    manifest = _write(tmp_path / "set")

    assert tl.shard_listing_digest(manifest) == tl.shard_listing_digest(manifest)


def test_the_digest_follows_every_shard_digest(tmp_path):
    manifest = _write(tmp_path / "set")
    before = tl.shard_listing_digest(manifest)

    _rewrite(manifest, lambda m: m["shards"][1].update(sha256="ef" * 32))

    assert tl.shard_listing_digest(manifest) != before


def test_the_digest_follows_every_shard_path(tmp_path):
    manifest = _write(tmp_path / "set")
    before = tl.shard_listing_digest(manifest)

    _rewrite(manifest, lambda m: m["shards"][0].update(path="labels/clean/other.jsonl.gz"))

    assert tl.shard_listing_digest(manifest) != before


def test_the_digest_does_not_depend_on_the_order_the_manifest_lists_the_shards(tmp_path):
    manifest = _write(tmp_path / "set")
    before = tl.shard_listing_digest(manifest)

    _rewrite(manifest, lambda m: m["shards"].reverse())

    assert tl.shard_listing_digest(manifest) == before


def test_the_digest_does_not_read_the_statistics_or_the_code_commit(tmp_path):
    manifest = _write(tmp_path / "set")
    before = tl.shard_listing_digest(manifest)

    _rewrite(manifest, lambda m: m.update(code_commit="b" * 40))

    assert tl.shard_listing_digest(manifest) == before


def _provenance(tmp_path, **overrides) -> dict:
    label_set = _write(tmp_path / "set")
    init_from = tmp_path / "h448.pt"
    init_from.write_bytes(b"h448 stands in for the warm start")
    config = _config("labels_sukun", out_dir=str(tmp_path / "run"),
                     label_manifest=str(label_set),
                     label_manifest_sha256=sha256_file(label_set), **overrides)
    (tmp_path / "run").mkdir()
    dt.write_run_config(tmp_path / "run", config, init_from, use_ema=False)
    return json.loads((tmp_path / "run" / lineage.FILENAME).read_text(encoding="utf-8"))


def test_the_label_slice_names_the_run_it_came_from_and_its_shard_listing(tmp_path):
    manifest = _provenance(tmp_path, label_run_id=RUN_ID)

    label_set = tmp_path / "set" / tl.MANIFEST_NAME
    assert {"name": "label_run", "run_id": RUN_ID,
            "shards_sha256": tl.shard_listing_digest(label_set)} in manifest["data_slices"]
    assert {"name": "label_set", "path": str(label_set),
            "sha256": sha256_file(label_set)} in manifest["data_slices"]


def test_the_run_id_is_part_of_the_run_config_too(tmp_path):
    _provenance(tmp_path, label_run_id=RUN_ID)

    record = json.loads((tmp_path / "run" / dt.CONFIG_FILENAME).read_text(encoding="utf-8"))
    assert record["label_run_id"] == RUN_ID


def test_a_run_with_no_label_set_names_no_label_run(tmp_path):
    init_from = tmp_path / "h448.pt"
    init_from.write_bytes(b"h448")
    (tmp_path / "run").mkdir()

    dt.write_run_config(tmp_path / "run", _config("control", out_dir=str(tmp_path / "run")),
                        init_from, use_ema=False)

    manifest = json.loads((tmp_path / "run" / lineage.FILENAME).read_text(encoding="utf-8"))
    assert not any(isinstance(s, dict) and s.get("name") == "label_run"
                   for s in manifest["data_slices"])
    assert dt.TrainConfig(preset="h448", audio_root="a", out_dir="o").label_run_id == ""
