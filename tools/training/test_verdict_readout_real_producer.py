"""The readout against what ``training.confirm_decode`` really writes (#348, PR 3b-i), written
before the code.

Locked: later turns may add tests but never weaken or rewrite these.

``test_verdict_decode_confirm.Run`` runs the real producer (``confirm_decode.produce_confirm_1``)
over a synthetic slice with fake decoders and writes its three outputs: ``confirm_1_frame.jsonl``,
the two gzipped ``<model>.confirm_1.json.gz`` manifests and ``provenance.json``. Here the slice
holds, among 150 rows (50 gating, a budget of one row), all six left-out reasons and rows on each
rule entry, and the readout's checks read the real files:

* ``verdict_frame.groups`` puts every row in exactly one group: the five rule rows (``no_ayah``,
  ``55:17``, ``90:8-10`` and ``106:1-4`` as the list's own entries, and a straddling row of 106:2
  that the list files under ``straddles``) in the rule group, the six-reason rows listed, and the
  rest graded (the manifests' items), the budget of one gating row used by one ``unphraseable``
  row;
* ``verdict_frame.check_pins`` accepts both manifests' ``pins`` against the freeze record the run
  was made under, and ``verdict_readout.check_producer`` accepts their producer blocks;
* the provenance an arm launcher writes with ``verdict_frame.provenance_slice`` through
  ``lineage.write_provenance`` passes ``verdict_frame.check_provenance``, and the baselines' own
  ``provenance.json`` (no such slice) does not.

(A ``verdict_readout.run`` over real producer files would need a grade run and four decodes of the
same rows; the seam tested here is the one ``run`` calls. The synthetic site fixtures write the
same shapes.)
"""

from __future__ import annotations

import json

import pytest

from tadabur import tlog_ident
from tadabur.tlog_index import sha256_file
from training import confirm_decode, lineage, verdict_frame, verdict_readout
from training.confidence_dial_fresh import item_key
from training.test_verdict_decode_confirm import Run, fake_audio  # noqa: F401  (autouse fixture)

#: Row numbers of the synthetic slice (150 rows; the first 50 are gating).
RULE_ROWS = {10: "55:17", 11: "90:8-10", 12: "106:1-4", 13: "no_ayah", 60: "straddles"}
SIX_ROWS = {7: "unphraseable", 61: "not_confirmed", 62: "not_decoded", 63: "word_parity",
            64: "frames_short", 66: "straddles"}


@pytest.fixture
def made(tmp_path, monkeypatch) -> Run:
    run = Run(tmp_path, monkeypatch)
    run.gating_world(unphraseable=(7,), undecoded=(62,))
    rows = run.rows
    rows[10]["assigned_label"] = "55:17"
    rows[11]["assigned_label"] = "90:9"
    rows[12]["assigned_label"] = "106:3"
    rows[13]["assigned_label"] = None
    rows[60].update(straddles=True, assigned_label="106:2")  # the rule wins over this reason
    rows[61]["label_source"] = tlog_ident.FILENAME
    rows[63]["assigned_label"] = "1:99"
    rows[66]["straddles"] = True
    run.decoders["base"].refuse(64)
    run.produce()
    return run


def universe_of(run: Run) -> dict:
    return {item_key(row): {"ayah": confirm_decode._parse_ayah(row.get("assigned_label")),
                            "gating": row["stratum"] == "gating", "cluster": None}
            for row in run.rows}


def key_of(run: Run, number: int) -> str:
    return item_key(run.rows[number])


def test_the_real_list_holds_what_the_test_expects(made):
    """Sanity: the producer's reasons are the carve's own, and the rule entries for kept rows."""
    reasons = {row["key"]: row["reason"] for row in made.frame_list() if "reason" in row}
    expected = {7: "unphraseable", 10: "55:17", 11: "90:8-10", 12: "106:1-4", 13: "no_ayah",
                60: "straddles", 61: "not_confirmed", 62: "not_decoded", 63: "word_parity",
                64: "frames_short", 66: "straddles"}
    assert reasons == {key_of(made, number): reason for number, reason in expected.items()}


def test_every_row_of_the_real_list_is_in_exactly_one_group(made):
    graded = {item["key"] for item in made.manifest("base")["items"]}
    result = verdict_frame.groups(
        universe_of(made), made.record["ungradable"]["rule"], made.frame_list(), graded)
    assert set(result.rule) == {key_of(made, number) for number in RULE_ROWS}
    assert dict(result.listed) == {key_of(made, number): reason
                                   for number, reason in SIX_ROWS.items()}
    assert set(result.graded) == graded
    assert len(result.graded) + len(result.rule) + len(result.listed) == len(made.rows)


def test_the_real_lists_gating_budget_is_exactly_used(made):
    """One gating row (the unphraseable one) is left out of 50: 2% of 50 is one row. A second
    would be refused by the producer itself; the readout agrees on the same list."""
    universe = universe_of(made)
    graded = {item["key"] for item in made.manifest("base")["items"]}
    frame = made.frame_list()
    victim = next(row for row in frame if "key" in row and "reason" not in row
                  and universe[row["key"]]["gating"])
    frame = [{"key": row["key"], "reason": "not_decoded"} if row is victim else row
             for row in frame]
    with pytest.raises(ValueError, match="frame"):
        verdict_frame.groups(universe, made.record["ungradable"]["rule"], frame,
                             graded - {victim["key"]})


@pytest.mark.parametrize("model", ["base", "h448"])
def test_the_real_manifests_pins_are_the_freezes(made, model):
    verdict_frame.check_pins(made.manifest(model), made.record, model)


@pytest.mark.parametrize("model", ["base", "h448"])
def test_pins_that_are_not_the_freezes_are_refused(made, model):
    other = json.loads(json.dumps(made.record))
    other["pins"]["harness_binary_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="pins"):
        verdict_frame.check_pins(made.manifest(model), other, model)


def test_the_real_producer_blocks_pass_the_readouts_producer_check(made):
    pins = made.record["pins"]
    identities = {"base": {"revision": pins["base_model"]["revision"]},
                  "h448": {"sha256": pins["h448_sha256"]}}
    for model in ("base", "h448"):
        verdict_readout.check_producer(
            model, made.manifest(model)["producer"], identities[model], made.record,
            "fresh_look", f"{model} confirm_1 manifest")


def test_the_digests_of_the_real_files_are_what_an_arms_provenance_names(made, tmp_path):
    expected = {"list_sha256": sha256_file(made.out / confirm_decode.FRAME_LIST_NAME),
                "base_manifest_sha256": sha256_file(made.out / confirm_decode.manifest_name("base")),
                "h448_manifest_sha256": sha256_file(made.out / confirm_decode.manifest_name("h448"))}
    path = lineage.write_provenance(
        tmp_path / "arm", kind="eval", source="tlog",
        data_slices=[verdict_frame.provenance_slice(**expected)],
        filename="provenance.control.confirm_1.json")
    verdict_frame.check_provenance(json.loads(path.read_text(encoding="utf-8")), expected,
                                   "control")


def test_the_baselines_own_provenance_is_not_an_arms(made):
    baseline = json.loads((made.out / confirm_decode.PROVENANCE_NAME).read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="confirm_1_frame"):
        verdict_frame.check_provenance(baseline, {name: "a" * 64 for name in
                                                  verdict_frame.PROVENANCE_FIELDS}, "base")
