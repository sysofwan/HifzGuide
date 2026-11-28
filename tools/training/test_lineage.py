"""The lineage guard and the provenance manifest (#334, docs/adr/0014-*.md).

The clean tlog fine-tune may descend only from the Muaalem base, w2v-bert-2.0 and ``h448``. This
file pins the contract of ``training.lineage``, the one module the entry points call:

* ``FORBIDDEN_SHA256``: ``{sha256: name}`` of every checkpoint or release file that descends from
  C95, r2 or r3.
* ``FORBIDDEN_PATH_FRAGMENTS`` / ``FORBIDDEN_ALIASES``: the excluded runs' directory names, and
  the short aliases the committed decodes use (``c95``, ``candidate_ema``, ``control_ema``),
  matched on token boundaries; ``EXCLUDED_SOURCE_NAMES`` are ADR-0013's banned names, imported
  from its guard.
* ``FILENAME``: the manifest's name beside a run's outputs, ``"provenance.json"``.
* ``require_clean(manifest: Mapping) -> None``: ``SystemExit`` naming the offending value when any
  string anywhere in the manifest is a forbidden SHA-256 (case-insensitive), contains a
  forbidden path fragment or excluded source name, or is a forbidden alias on a token boundary,
  or when the manifest's ``source`` is ``"device"`` and its ``model_asset_version`` is missing,
  unparsable or 1.0.8 or later (fail closed).
* ``read_identities(parts_dir, models, *, key_prefix) -> {key: record}``: the producers' records,
  refused (``ValueError``) when one is missing or names no ``model_ref`` and no checkpoint
  digest or hub revision; ``identity_parents`` turns each into a parent named by its
  ``model_ref``.
* ``write_provenance(out_dir, *, kind, parents=(), data_slices=(), label_files=(), source="",
  model_asset_version=None) -> Path``: runs ``require_clean`` on what it is about to write, then
  writes ``<out_dir>/provenance.json`` (sorted keys, UTF-8, byte-identical on a rerun). A parent
  is a mapping with any of ``name``, ``path``, ``sha256``, ``hub_revision``; ``label_files`` are
  paths whose SHA-256 the helper computes.
* ``scan_text(label: str, text: str) -> list[str]``: one ``"<label>:<line>: <reason>"`` per line
  that carries a forbidden SHA or path fragment; empty when clean.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from test_no_quran_lab_material import TERMS as ADR_0013_TERMS
from training import lineage

REPO = Path(__file__).resolve().parents[2]

#: The excluded model's outputs and the benchmarks built from them, as ADR-0013 spells them.
EXCLUDED_SOURCES = tuple(term.decode("utf-8") for term in ADR_0013_TERMS)

C95 = "8490b63d0664827d5a2e2e3121eb4af7b22069273db39268c7638cc7d8839cd6"
R2_CANDIDATE = "893523710186cb16854dd62a258331644e2284abbee8b2cb54e8ab9d32dbea58"
R3_CANDIDATE = "1193e2117b56381ccc078a5b5e21d61d0ad0903565dcca0cb110b39ce24ed4a9"
CONSONANT1_CANDIDATE = "057678950541569739d3bb40bed8e8bcf490d97096ea814d14df97627dc214a2"
R2_CONTROL = "da5fb5bf02c7b078efbfb781855c44f171bc24a2d709cd71eefc7d2443c20473"
V107_MODELS_ZIP = "f8dc3311fe4506c505b22c4a205d30fdcf8c3b7a45b9cd1ae9008d1f7b12c439"
V107_SAFETENSORS = "7b760511334e53ca115a2dd466e57a9241c4e3c7a30498916b721d0f6d650d89"
FORBIDDEN_SHAS = (C95, R2_CANDIDATE, R3_CANDIDATE, CONSONANT1_CANDIDATE, R2_CONTROL,
                  V107_MODELS_ZIP, V107_SAFETENSORS)

H448 = "eadc3f7504653cf4f88f4fb77482e1eb0f307e786ca5844d54ad72bc5483aa7a"
MUAALEM_REVISION = "01a1ef9fbe40d144ef845101e89ff924aed3fef5"

FORBIDDEN_PATHS = (
    "/root/scratch/issue-94/repo-fix/tools/runs/aug94_candidate_v2/checkpoint.pt",
    "/root/scratch/issue-178/repo/tools/runs/consonant1_candidate/checkpoint.pt",
    "/root/scratch/issue-223/runs/consonant2_control/checkpoint.pt",
    "/root/scratch/issue-228/runs/consonant2_candidate/checkpoint.pt",
    "/root/scratch/issue-252/runs/consonant3_candidate/checkpoint.pt",
    "r2_candidate_ema",
    "r3_candidate_ema",
    "sysofwan/hifzguide-muaalem-mini-v2",
)

H448_PARENT = {"name": "h448", "sha256": H448,
               "path": "/root/repos/HifzGuide/tools/runs/h448_stream/checkpoint.pt"}
BASE_PARENT = {"name": "muaalem-base", "path": "obadx/muaalem-model-v3_2",
               "hub_revision": MUAALEM_REVISION}


def _train(*parents: dict, **fields) -> dict:
    return {"kind": "train", "parents": list(parents), **fields}


def _refused(manifest: dict) -> str:
    with pytest.raises(SystemExit) as refusal:
        lineage.require_clean(manifest)
    return str(refusal.value)


# --- what is forbidden ------------------------------------------------------------------------


def _recorded(pattern: str, path: str) -> str:
    """The one digest ``pattern`` captures in a committed record."""
    (found,) = re.findall(pattern, (REPO / path).read_text(encoding="utf-8"))
    return found


def _excluded_shas_the_repo_records() -> set[str]:
    """The excluded lineage's digests, read from the repo's own committed records.

    The round specs pin five; the v1.0.7 release note pins its archive and ``publish_hf`` pins
    the mini-v2 weights it exported. Reading them here rather than repeating the literals is
    what makes a typo or a stale digest fail instead of agreeing with itself.
    """
    from training import aug_readout_spec as spec

    return {
        spec.C95_SHA256,
        spec.CANDIDATE_SHA256,
        spec.R2_CANDIDATE_SHA256,
        spec.R2_CONTROL_SHA256,
        spec.R3_CANDIDATE_SHA256,
        _recorded(r"\| models\.zip \| [\d,]+ \| `([0-9a-f]{64})` \|", "docs/release-v1.0.7.md"),
        _recorded(r'RELEASE_STAGE_SAFETENSORS_SHA256 = \(\s*"([0-9a-f]{64})"',
                  "tools/training/publish_hf.py"),
    }


def test_the_forbidden_list_names_every_sha_the_repo_records_for_the_excluded_lineage():
    recorded = _excluded_shas_the_repo_records()
    assert recorded == set(FORBIDDEN_SHAS), (
        "the records and this file's literals disagree; update both and the ADR together")
    assert recorded <= set(lineage.FORBIDDEN_SHA256)
    assert all(lineage.FORBIDDEN_SHA256.values()), "every SHA carries the name it is refused as"
    assert H448 not in lineage.FORBIDDEN_SHA256


def test_a_forbidden_fragment_is_matched_whatever_case_it_is_declared_in(monkeypatch):
    monkeypatch.setattr(lineage, "FORBIDDEN_PATH_FRAGMENTS", ("Some_Excluded_Run",))
    withheld = _train({"name": "x", "path": "/runs/some_excluded_run/checkpoint.pt"})
    assert "Some_Excluded_Run" in _refused(withheld)


def test_a_forbidden_digest_in_a_key_is_refused():
    assert C95 in _refused({C95: "a value"})


@pytest.mark.parametrize("sha", FORBIDDEN_SHAS)
def test_a_forbidden_parent_sha_is_refused_and_named(sha):
    assert sha in _refused(_train({"name": "warm start", "sha256": sha}))


def test_a_forbidden_sha_is_refused_in_any_case_and_in_any_field():
    assert C95 in _refused(_train({"name": "x", "sha256": C95.upper()})).lower()
    nested = {"kind": "label", "data_slices": [{"note": {"graded_by": R3_CANDIDATE}}]}
    assert R3_CANDIDATE in _refused(nested)


@pytest.mark.parametrize("path", FORBIDDEN_PATHS)
def test_a_forbidden_checkpoint_path_is_refused_and_named(path):
    assert path in _refused(_train({"name": "warm start", "path": path}))


@pytest.mark.parametrize("alias", ["c95", "candidate_ema", "control_ema"])
def test_an_excluded_alias_is_refused_as_a_parent_and_as_a_label_source(alias):
    # the committed decodes name their decoders by alias, not by run directory
    assert alias in _refused(_train({"name": alias, "path": alias}))
    assert alias in _refused({"kind": "label", "label_files": [
        {"path": f"tools/tadabur/tlog_mining/decodes/tlog.mined.{alias}.jsonl.gz",
         "sha256": "0" * 64}]})


def test_an_alias_needs_a_token_of_its_own():
    # a few characters occur inside unrelated names and digests; a substring test would refuse
    lineage.require_clean({"kind": "label", "data_slices": [
        {"sha256": "abc95f" + "0" * 58}, {"name": "candidate_emax"}]})


@pytest.mark.parametrize("source", EXCLUDED_SOURCES)
def test_an_excluded_source_is_refused_as_a_data_slice(source):
    assert source in _refused({"kind": "label", "data_slices": [
        {"name": "labels", "path": f"/scratch/{source}/labels.jsonl"}]})


def test_the_published_mini_model_is_not_confused_with_its_forbidden_successor():
    lineage.require_clean(_train({"name": "mini", "path": "sysofwan/hifzguide-muaalem-mini"}))


def test_h448_and_the_muaalem_base_pass():
    lineage.require_clean(_train(H448_PARENT, BASE_PARENT))
    lineage.require_clean(_train(BASE_PARENT))


# --- Muraja device data -----------------------------------------------------------------------


@pytest.mark.parametrize("version", ["1.0.8", "1.0.10", "1.1.0", "2.0.0"])
def test_device_data_graded_by_model_assets_from_1_0_8_is_refused(version):
    assert version in _refused(
        {"kind": "label", "source": "device", "model_asset_version": version})


@pytest.mark.parametrize("version", [None, "", "latest"])
def test_device_data_fails_closed_without_a_readable_model_asset_version(version):
    _refused({"kind": "label", "source": "device", "model_asset_version": version})
    _refused({"kind": "label", "source": "device"})


def test_device_data_graded_by_an_earlier_model_asset_passes():
    lineage.require_clean({"kind": "label", "source": "device", "model_asset_version": "1.0.5"})


def test_other_sources_need_no_model_asset_version():
    lineage.require_clean({"kind": "label", "source": "tlog"})


# --- the manifest -----------------------------------------------------------------------------


def test_the_manifest_records_parents_data_slices_and_hashed_label_files(tmp_path):
    labels = tmp_path / "labels.jsonl"
    labels.write_bytes(b'{"key": 1}\n')
    out = tmp_path / "run"
    path = lineage.write_provenance(
        out, kind="label", parents=[H448_PARENT, BASE_PARENT], data_slices=["tlog:look"],
        label_files=[labels], source="tlog")
    assert path == out / lineage.FILENAME == out / "provenance.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["kind"] == "label" and manifest["source"] == "tlog"
    assert manifest["parents"] == [H448_PARENT, BASE_PARENT]
    assert manifest["data_slices"] == ["tlog:look"]
    assert manifest["label_files"] == [
        {"path": str(labels), "sha256": hashlib.sha256(b'{"key": 1}\n').hexdigest()}]


def test_a_rerun_writes_identical_bytes(tmp_path):
    first = lineage.write_provenance(tmp_path / "a", kind="train", parents=[BASE_PARENT, H448_PARENT])
    again = lineage.write_provenance(tmp_path / "b", kind="train", parents=[BASE_PARENT, H448_PARENT])
    assert first.read_bytes() == again.read_bytes()


def test_a_forbidden_parent_writes_no_manifest(tmp_path):
    with pytest.raises(SystemExit):
        lineage.write_provenance(tmp_path / "run", kind="train",
                                 parents=[{"name": "warm start", "sha256": R2_CANDIDATE}])
    assert not (tmp_path / "run" / lineage.FILENAME).exists()


def test_a_device_manifest_is_refused_before_it_is_written(tmp_path):
    with pytest.raises(SystemExit):
        lineage.write_provenance(tmp_path / "run", kind="label", source="device",
                                 model_asset_version="1.0.9")
    assert not (tmp_path / "run" / lineage.FILENAME).exists()


# --- the producer records the parents come from -----------------------------------------------


@pytest.mark.parametrize("record", [
    {},
    {"identity": None},
    {"identity": {}},
    {"identity": {"model_ref": ""}},
    {"identity": {"model_ref": "h448"}},
    {"identity": {"model_ref": "base", "checkpoint_sha256": ""}},
])
def test_an_identity_record_that_does_not_name_its_weights_is_refused(tmp_path, record):
    # a friendly model alias in the file name is not evidence of which weights decoded
    (tmp_path / "h448.identity.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError):
        lineage.read_identities(tmp_path, ["h448"], key_prefix="tlog.look")


def test_a_checkpoint_identity_becomes_a_parent_with_its_ref_and_digest(tmp_path):
    (tmp_path / "h448.identity.json").write_text(json.dumps(
        {"identity": {"model_ref": "/runs/h448_stream/checkpoint.pt",
                      "checkpoint_sha256": H448, "weights": "ema"}}), encoding="utf-8")
    parents = lineage.identity_parents(
        lineage.read_identities(tmp_path, ["h448"], key_prefix="tlog.look"))
    assert parents == [{"name": "/runs/h448_stream/checkpoint.pt",
                        "path": "/runs/h448_stream/checkpoint.pt", "sha256": H448}]


def test_a_hub_identity_becomes_a_parent_with_its_resolved_revision(tmp_path):
    (tmp_path / "base.identity.json").write_text(json.dumps(
        {"identity": {"model_ref": "obadx/muaalem-model-v3_2",
                      "hub_revision": MUAALEM_REVISION}}), encoding="utf-8")
    parents = lineage.identity_parents(
        lineage.read_identities(tmp_path, ["base"], key_prefix="tlog.look"))
    assert parents == [{"name": "obadx/muaalem-model-v3_2",
                        "path": "obadx/muaalem-model-v3_2",
                        "hub_revision": MUAALEM_REVISION}]


# --- the scan ---------------------------------------------------------------------------------


def test_the_scan_names_the_label_and_the_line_of_each_hit():
    text = json.dumps({"parents": [{"sha256": H448}, {"sha256": C95}],
                       "init": "/runs/consonant3_candidate/checkpoint.pt"}, indent=1)
    hits = lineage.scan_text("runs/x/run_config.json", text)
    lines = text.splitlines()
    assert [hit.split(": ", 1)[0] for hit in hits] == [
        f"runs/x/run_config.json:{1 + next(i for i, line in enumerate(lines) if C95 in line)}",
        f"runs/x/run_config.json:{1 + next(i for i, line in enumerate(lines) if 'consonant3' in line)}",
    ]


def test_the_scan_is_silent_on_h448_and_the_muaalem_base():
    text = json.dumps(_train(H448_PARENT, BASE_PARENT), indent=2)
    assert lineage.scan_text("provenance.json", text) == []
