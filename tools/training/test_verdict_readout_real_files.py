"""The readout's checks over the bytes ``training.confirm_decode`` really wrote, committed (#348,
PR 3b-i, self-check r1 S1.1).

Locked: later turns may add tests but never weaken or rewrite these.

``test_verdict_readout_real_producer.py`` tests the seam (``groups``, ``check_pins``,
``check_producer``, ``check_provenance``) one function at a time. Here the real producer's files
are committed into a throwaway checkout the way the plan has them committed, and the readout's own
functions that read them run on the committed bytes:

* the frame list and the base and h448 manifests the real ``confirm_decode`` wrote (a list with six-
  reason rows and rule rows, ``55:17``, ``90:8-10``, ``106:1-4``, ``no_ayah`` and a row the list
  files under ``straddles`` that the rule covers), in the first commit;
* each arm's confirm.1 manifest over the same placements (the h448 manifest's items under the arm's
  own producer block) and its provenance, written by ``lineage.write_provenance`` with
  ``verdict_frame.provenance_slice`` at ``verdict_frame.arm_provenance_path``, in a later commit.

**What runs, and why not the whole ``verdict_readout.run``.** A full ``run`` needs a grade run, a
site file for every kind and model, and manifests for every site kind, all over the SAME rows as
the producer's list: the synthetic site world is built from its own frozen universe and decodes,
so feeding it the producer's rows means rebuilding that world. Instead this runs, on the real
``Sites`` and ``verdict_grades.Run`` types (built directly, no fake reader), the two functions
``run`` calls over the list, the manifests, the provenance and the commit order:

* ``verdict_readout._check_site_manifests`` (opens each file as a committed document, hashes it,
  checks every producer block and ``pins``, each arm's provenance digests, ``groups``, the
  field-by-field binding of every placement row against all four manifests, the ``margins``
  window, the frozen ``ayah`` and ``gating``, the grade universe, and the commit order);
* ``verdict_readout._check_universe(..., listed=...)`` with the groups it returned.

Neither production code nor the producer's output is adapted to fit: if a real shape is refused,
these fail with that refusal.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pytest

from tadabur.tlog_index import sha256_file
from training import (confirm_decode, freeze_guard, lineage, verdict_frame, verdict_grades,
                      verdict_readout, verdict_readout_world as world, verdict_sites)
from training import verdict_readout_fixtures as fx
from training import verdict_readout_site_fixtures as sfx
from training.test_verdict_decode_confirm import fake_audio  # noqa: F401  (autouse fixture)
from training.test_verdict_readout_real_producer import (  # noqa: F401  (``made`` is a fixture)
    RULE_ROWS, SIX_ROWS, key_of, made, universe_of)
from training.verdict_grades import GradeKey


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _path(name: str) -> str:
    return f"{sfx.MANIFEST_DIR}/{name}"


class Committed:
    """The real producer's files and the arms' manifests and provenance in a git checkout."""

    def __init__(self, made, root: Path, *, arms_first: bool = False):
        self.made, self.root, self.record = made, root, made.record
        self.rec_sha = _sha(json.dumps(self.record, sort_keys=True).encode("utf-8"))
        head = sfx.header(self.record, self.rec_sha)["models"]
        self.identities = {model: head[model]["identity"] for model in sfx.MODELS}
        out = made.out
        self.frame_path = _path(confirm_decode.FRAME_LIST_NAME)
        self.paths = {model: _path(confirm_decode.manifest_name(model)) for model in sfx.MODELS}
        baselines = {self.frame_path: (out / confirm_decode.FRAME_LIST_NAME).read_bytes(),
                     **{self.paths[model]: (out / confirm_decode.manifest_name(model)).read_bytes()
                        for model in ("base", "h448")},
                     **self._ship_a()}
        root.mkdir(parents=True)
        fx._git(root, "init", "-q")
        self.bytes = dict(baselines)
        arms = self._arms(baselines)
        for batch, message in ((arms, "arms"), (baselines, "baselines")) if arms_first \
                else ((baselines, "baselines"), (arms, "arms")):
            sfx._commit(root, batch, message)
            self.bytes.update(batch)

    def _ship_a(self) -> dict:
        return {_path(f"{model}.ship_a.json"): world.manifest_bytes(
            {"producer": sfx.ship_a_producer(model, self.identities[model])})
            for model in sfx.MODELS}

    def _arms(self, baselines: dict) -> dict:
        """Each arm's manifest: the real h448 items under the arm's producer block, and the arm
        launcher's provenance naming the digests of the list and of the two real manifests."""
        h448 = self.made.manifest("h448")
        digests = {"list_sha256": _sha(baselines[self.frame_path]),
                   "base_manifest_sha256": _sha(baselines[self.paths["base"]]),
                   "h448_manifest_sha256": _sha(baselines[self.paths["h448"]])}
        files = {}
        for arm in sfx.ARMS:
            manifest = {**h448, "producer": world.producer_block(
                arm, self.identities[arm], sfx.fingerprint(self.record, "look_words", arm, ""))}
            files[self.paths[arm]] = gzip.compress(world.manifest_bytes(manifest), mtime=0)
            provenance = lineage.write_provenance(
                self.root / "scratch" / arm, kind="eval", source="tlog",
                data_slices=[{"role": "fresh.confirm.1"},
                             verdict_frame.provenance_slice(**digests)],
                filename=Path(verdict_frame.arm_provenance_path(self.paths[arm])).name)
            files[verdict_frame.arm_provenance_path(self.paths[arm])] = provenance.read_bytes()
        return files

    def ref(self, path: str) -> dict:
        return {"path": path, "sha256": _sha(self.bytes[path])}

    @property
    def sites(self) -> verdict_sites.Sites:
        """The real ``Sites`` type with the header's four manifests and frame list, and the
        decode manifests of the other site kinds pointing at files the real checks accept."""
        confirm = {model: self.ref(self.paths[model]) for model in sfx.MODELS}
        manifests = {}
        for model in sfx.MODELS:
            manifests[verdict_sites.SiteKey("ship_a", model, "")] = self.ref(
                _path(f"{model}.ship_a.json"))
            for kind in ("look_words", "panel", "takes"):
                manifests[verdict_sites.SiteKey(kind, model, "")] = confirm[model]
        for model in verdict_sites.FLAG_TASHKEEL_MODELS:
            manifests[verdict_sites.SiteKey("flag_tashkeel", model, "")] = confirm[model]
        for tau in self.record["tau_s"]["reported"]:
            variant = f"tau_s={tau}"
            for kind in ("panel", "takes"):
                manifests[verdict_sites.SiteKey(kind, "labels_sukun", variant)] = confirm[
                    "labels_sukun"]
            manifests[verdict_sites.SiteKey("tau_s_words", "labels_sukun", variant)] = confirm[
                "labels_sukun"]
        return verdict_sites.Sites(
            {}, manifests, None, confirm, self.ref(self.frame_path), self.identities)

    @property
    def universe(self) -> dict:
        return {key: {**item, "cluster": item["ayah"][0] if item["ayah"] else None}
                for key, item in universe_of(self.made).items()}

    @property
    def graded(self) -> set[str]:
        return {item["key"] for item in self.made.manifest("base")["items"]}

    @property
    def grades(self) -> verdict_grades.Run:
        """The grade files' view: every margin word of every placement; the rule rows declared
        ungradable under the rule entry that covers them."""
        universe = self.universe
        rows = [{"key": item["key"], "word": int(word), "cluster": universe[item["key"]]["cluster"],
                 "gating": universe[item["key"]]["gating"]}
                for item in self.made.manifest("base")["items"] for word in item["margins"]]
        rule = verdict_frame.parse_rule(self.record["ungradable"]["rule"])
        declared = tuple(
            (verdict_readout.CONFIRM_1, key_of(self.made, number),
             "no_ayah" if universe[key_of(self.made, number)]["ayah"] is None
             else rule.entries[universe[key_of(self.made, number)]["ayah"]])
            for number in RULE_ROWS)
        return verdict_grades.Run(
            {GradeKey(verdict_readout.CONFIRM_1, "h448", "strict", "off", "checks"): tuple(rows),
             GradeKey(verdict_readout.QDAT, "h448", "shipped_default", "off", "checks"): ()},
            declared)


@pytest.fixture
def checkout(made, tmp_path, monkeypatch) -> Committed:
    monkeypatch.setattr(freeze_guard, "REPO_ROOT", tmp_path / "checkout")
    return Committed(made, tmp_path / "checkout")


def read(committed: Committed) -> dict:
    return verdict_readout._check_site_manifests(
        committed.sites, committed.record, committed.grades, committed.universe)


def test_the_real_list_and_manifests_pass_the_readouts_manifest_checks(checkout):
    result = read(checkout)
    assert set(result["frame"]) == checkout.graded
    assert set(result["manifests"]) == set(sfx.MODELS)
    assert {model: set(items) for model, items in result["items"].items()} == {
        model: checkout.graded for model in sfx.MODELS}


def test_the_checks_name_the_listed_rows_and_leave_the_rule_rows_to_the_grade_files(checkout):
    result = read(checkout)
    assert set(result["listed"]) == {key_of(checkout.made, number) for number in SIX_ROWS}
    assert result["listed"].isdisjoint(
        {key_of(checkout.made, number) for number in RULE_ROWS})


def test_every_frozen_row_is_covered_by_the_grades_the_declarations_and_the_list(checkout):
    result = read(checkout)
    expected = {verdict_readout.CONFIRM_1: checkout.universe, verdict_readout.QDAT: {}}
    verdict_readout._check_universe(
        checkout.grades, expected, checkout.record, listed=result["listed"])


def test_the_provenance_digests_are_those_of_the_committed_real_files(checkout):
    expected = {"list_sha256": sha256_file(checkout.made.out / confirm_decode.FRAME_LIST_NAME),
                "base_manifest_sha256": sha256_file(
                    checkout.made.out / confirm_decode.manifest_name("base")),
                "h448_manifest_sha256": sha256_file(
                    checkout.made.out / confirm_decode.manifest_name("h448"))}
    for arm in sfx.ARMS:
        provenance = json.loads(
            checkout.bytes[verdict_frame.arm_provenance_path(checkout.paths[arm])])
        verdict_frame.check_provenance(provenance, expected, arm)


def test_arms_committed_before_the_baselines_are_refused_on_the_real_files(
        made, tmp_path, monkeypatch):
    """The commit order is read from the real bytes' history: the baselines and the list must be
    proper ancestors of each arm's manifest commit."""
    monkeypatch.setattr(freeze_guard, "REPO_ROOT", tmp_path / "checkout")
    with pytest.raises(ValueError, match="ancestor"):
        read(Committed(made, tmp_path / "checkout", arms_first=True))
