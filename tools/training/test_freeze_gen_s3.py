"""S3 of the clean-tlog freeze, as the owner approved it on 2026-12-24 (#409, round 2).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (brief Decisions; prereg §5.3 table row S3 and §5.3's under-20 rule)
-----------------------------------------------------------------------------------------------
The count is made on fresh.look gating from base's committed decode and scaled to confirm.1.

``training.freeze_calc.s3_unseen_count(slots, seen_ayat) -> int``: each slot is
``{"surah": int, "ayah": int, "prescribed": str, "heard": str | None}``. The slots do not come
from the sizing words' ``slot_outcomes`` (those hold only fatha, damma and kasra slots, never a
sukun one): they are the mushaf's sukun on a carrier, from the reference text, with the mark
base's aligned decode puts on it (``heard`` is ``None`` when it puts none). The extractor that
builds them from the committed inputs is round 3 (architect r27 C3); this function only counts.
A slot is an unseen slot when the mushaf prescribes ``"sukun"``, base heard no mark, and
``(surah, ayah)`` is not in ``seen_ayat`` (a set of ``(surah, ayah)`` pairs).

``freeze_calc.s3_section(look_count, *, look_gating, confirm_1_gating, owner_remedy=None)``:

* ``unseen_slots = floor(look_count x confirm_1_gating / look_gating)`` (floor, never round);
  ``demoted = unseen_slots < 200``; ``basis == "fresh_look_gating_scaled"``;
  ``look_count`` is echoed. The counts are arguments, never literals (2,828 and 5,428 on the
  committed slice).
* A projection from 100 to 400 **inclusive** is too uncertain to freeze: it raises ``ValueError``
  matching "owner remedy" unless ``owner_remedy`` is a dated owner amendment for S3,
  ``{"kind": "owner_amendment", "bar": "S3", "commit": <7-40 hex>, "date": "YYYY-MM-DD"}``. With
  one, the section is returned as the rule gives it (so 100-199 is demoted, 200-400 is not).
  A remedy for another bar, or with a malformed commit or date, does not count.

``freeze_calc.labelled_sukun_sites(statistics) -> int``: the labelled sukun sites in a label
manifest's ``statistics`` block: ``sites.mid_word.labelled + sites.waqf_final.labelled +
sites.wasl_final.labelled``, which is 92,756 + 14,411 + 36,367 = 143,534 on the committed
manifest (geminate, sakt and sub are not sukun sites).

``freeze_calc.read_seen_ayat(path, *, label_set_manifest_sha256) -> frozenset``: the committed
``label_set_seen_ayat`` input is ``{"label_set_manifest_sha256": <hex>, "ayat": ["2:255", ...]}``,
the ayat of the label set that has at least one labelled sukun site. It raises ``ValueError``
when the recorded manifest digest is not the one passed (a list derived from another label set),
when an ayah is not ``"<surah>:<ayah>"``, or when the file is missing a key.

Hand-worked: a 1,000-slot count scales by 5,428 / 2,828 = 1.91937 to 1,919.37, floored to 1,919.
With the committed counts 52 -> 99.8 -> 99, 53 -> 101.7 -> 101, 208 -> 399.2 -> 399 and
209 -> 401.2 -> 401. With ``look_gating=100`` and ``confirm_1_gating=400`` the scale is exactly 4:
24 -> 96, 25 -> 100, 49 -> 196, 50 -> 200, 100 -> 400, 101 -> 404.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from training import freeze_calc
from training import freeze_fixtures as fixtures
from training import freeze_record

LOOK, CONFIRM = 2828, 5428
LABEL_MANIFEST = (Path(__file__).resolve().parent / "label_run" / "2026-12-07-full-r2"
                  / "labels.manifest.json")
REMEDY = {"kind": "owner_amendment", "bar": "S3", "commit": "a" * 40, "date": "2026-12-24"}


def _s3(look_count: int, **kwargs) -> dict:
    kwargs.setdefault("look_gating", LOOK)
    kwargs.setdefault("confirm_1_gating", CONFIRM)
    return freeze_calc.s3_section(look_count, **kwargs)


def _scaled(look_count: int, **kwargs) -> dict:
    """The four-fold projection of the 100 / 400 counts, for the window's edge cases."""
    return _s3(look_count, look_gating=100, confirm_1_gating=400, **kwargs)


# --- the projection ---------------------------------------------------------------------------


def test_the_look_count_scales_by_the_gating_counts_and_floors():
    section = _s3(1000)

    assert section == {"unseen_slots": 1919, "demoted": False, "look_count": 1000,
                       "basis": "fresh_look_gating_scaled"}


@pytest.mark.parametrize("look_count, unseen", [(0, 0), (1, 1), (52, 99), (209, 401), (1000, 1919)])
def test_the_projection_is_the_floor_of_the_scaled_count(look_count, unseen):
    assert _s3(look_count)["unseen_slots"] == unseen


def test_the_projection_reads_its_scale_from_the_arguments():
    assert _scaled(1000)["unseen_slots"] == 4000
    assert _s3(1000, look_gating=1, confirm_1_gating=1)["unseen_slots"] == 1000


@pytest.mark.parametrize("look_count, demoted", [(0, True), (24, True), (101, False),
                                                 (1000, False)])
def test_s3_is_demoted_when_fewer_than_200_slots_are_projected(look_count, demoted):
    assert _scaled(look_count)["demoted"] is demoted


@pytest.mark.parametrize("look_count", [-1, 1.5, "10", None, True])
def test_a_look_count_that_is_not_a_non_negative_integer_is_refused(look_count):
    with pytest.raises(ValueError, match="look_count|integer"):
        _s3(look_count)


# --- the 100-400 window needs an owner remedy -------------------------------------------------


@pytest.mark.parametrize("look_count, unseen", [(25, 100), (49, 196), (50, 200), (99, 396),
                                                (100, 400)])
def test_a_projection_from_100_to_400_inclusive_is_refused_without_a_remedy(look_count, unseen):
    assert look_count * 4 == unseen

    with pytest.raises(ValueError, match="owner remedy"):
        _scaled(look_count)


@pytest.mark.parametrize("look_count, unseen", [(24, 96), (101, 404)])
def test_a_projection_just_outside_the_window_needs_no_remedy(look_count, unseen):
    assert _scaled(look_count)["unseen_slots"] == unseen


@pytest.mark.parametrize("look_count, unseen, refused", [
    (52, 99, False), (53, 101, True), (208, 399, True), (209, 401, False)])
def test_the_window_is_applied_to_the_projected_count_on_the_committed_gating_counts(
        look_count, unseen, refused):
    assert _s3(look_count, owner_remedy=REMEDY)["unseen_slots"] == unseen
    if refused:
        with pytest.raises(ValueError, match="owner remedy"):
            _s3(look_count)
    else:
        assert _s3(look_count) == _s3(look_count, owner_remedy=REMEDY)


@pytest.mark.parametrize("look_count, demoted", [(49, True), (50, False), (100, False)])
def test_a_dated_owner_remedy_lets_the_window_through_and_the_rule_still_decides_demotion(
        look_count, demoted):
    section = _scaled(look_count, owner_remedy=REMEDY)

    assert section["unseen_slots"] == look_count * 4
    assert section["demoted"] is demoted


@pytest.mark.parametrize("remedy", [
    {**REMEDY, "bar": "G3"},
    {**REMEDY, "date": "24-12-2026"},
    {**REMEDY, "date": ""},
    {**REMEDY, "commit": "not-a-commit"},
    {**REMEDY, "kind": "note"},
    {key: value for key, value in REMEDY.items() if key != "date"},
    {},
])
def test_a_remedy_that_is_not_a_dated_owner_amendment_for_s3_does_not_count(remedy):
    with pytest.raises(ValueError, match="owner remedy"):
        _scaled(50, owner_remedy=remedy)


def test_the_section_the_projection_gives_passes_the_schema():
    for look_count in (1000, 20):
        record = fixtures.valid_record()
        record["s3"] = {**_s3(look_count), "cases": record["s3"]["cases"],
                        "engine": record["s3"]["engine"]}

        assert freeze_record.validate(record) is None


def test_a_projected_unseen_count_of_the_window_can_be_frozen_with_its_remedy_in_the_record():
    record = fixtures.valid_record()
    record["s3"] = {**_s3(60, owner_remedy=REMEDY),    # 60 x 5428 / 2828 = 115.2 -> 115
                    "cases": record["s3"]["cases"], "engine": record["s3"]["engine"]}
    record["remedies"] = [REMEDY]

    assert record["s3"]["unseen_slots"] == 115
    assert freeze_record.validate(record) is None


# --- counting the unseen slots in base's decode ----------------------------------------------


def _slot(surah, ayah, prescribed="sukun", heard=None) -> dict:
    return {"surah": surah, "ayah": ayah, "prescribed": prescribed, "heard": heard}


def test_an_unseen_slot_is_a_prescribed_sukun_base_heard_no_mark_on_in_an_unseen_ayah():
    slots = [
        _slot(2, 1),                         # counts
        _slot(2, 1),                         # a second slot in the same ayah counts too
        _slot(2, 2),                         # the ayah is seen
        _slot(3, 1, heard="fatha"),          # base heard a mark
        _slot(3, 1, heard="sukun"),          # base heard the sukun
        _slot(3, 2, prescribed="fatha"),     # the mushaf prescribes a haraka
        _slot(3, 2, prescribed="shaddah"),   # ... or something else
    ]

    assert freeze_calc.s3_unseen_count(slots, {(2, 2)}) == 2


def test_a_seen_ayah_is_the_pair_of_surah_and_ayah_not_the_ayah_number_alone():
    slots = [_slot(2, 5), _slot(3, 5)]

    assert freeze_calc.s3_unseen_count(slots, {(2, 5)}) == 1


def test_with_no_seen_ayat_every_prescribed_sukun_with_no_heard_mark_counts():
    slots = [_slot(1, 1), _slot(1, 2), _slot(1, 3, heard="kasra")]

    assert freeze_calc.s3_unseen_count(slots, set()) == 2


def test_no_slots_give_a_zero_count():
    assert freeze_calc.s3_unseen_count([], {(1, 1)}) == 0


# --- the labelled sukun sites -----------------------------------------------------------------


def test_the_labelled_sukun_sites_are_mid_word_and_the_two_finals():
    statistics = {"sites": {
        "mid_word": {"labelled": 10, "flipped": 1000},
        "waqf_final": {"labelled": 20, "word_not_agree": 1000},
        "wasl_final": {"labelled": 40},
        "geminate": {"geminate": 7000},
        "sub": {"labelled": 700},
        "sakt": {"labelled": 5},
    }}

    assert freeze_calc.labelled_sukun_sites(statistics) == 70


def test_the_committed_label_set_has_143534_labelled_sukun_sites():
    statistics = json.loads(LABEL_MANIFEST.read_text(encoding="utf-8"))["statistics"]

    assert freeze_calc.labelled_sukun_sites(statistics) == 143_534


# --- the seen-ayat input ----------------------------------------------------------------------

DIGEST = "b" * 64


def _write_seen(tmp_path, **overrides) -> Path:
    payload = {"label_set_manifest_sha256": DIGEST, "ayat": ["2:255", "114:6"], **overrides}
    path = tmp_path / "seen_ayat.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_the_seen_ayat_are_read_as_surah_ayah_pairs(tmp_path):
    seen = freeze_calc.read_seen_ayat(_write_seen(tmp_path), label_set_manifest_sha256=DIGEST)

    assert seen == frozenset({(2, 255), (114, 6)})


def test_a_seen_ayat_list_derived_from_another_label_set_is_refused(tmp_path):
    path = _write_seen(tmp_path)

    with pytest.raises(ValueError, match="label_set_manifest_sha256"):
        freeze_calc.read_seen_ayat(path, label_set_manifest_sha256="c" * 64)


@pytest.mark.parametrize("ayah", ["2-255", "2:", ":5", "two:five", "2:255:1", "", 255])
def test_a_seen_ayat_entry_that_is_not_surah_colon_ayah_is_refused(tmp_path, ayah):
    path = _write_seen(tmp_path, ayat=["1:1", ayah])

    with pytest.raises(ValueError, match="ayah|ayat"):
        freeze_calc.read_seen_ayat(path, label_set_manifest_sha256=DIGEST)


@pytest.mark.parametrize("missing", ["label_set_manifest_sha256", "ayat"])
def test_a_seen_ayat_file_missing_a_key_is_refused(tmp_path, missing):
    payload = {"label_set_manifest_sha256": DIGEST, "ayat": ["1:1"]}
    del payload[missing]
    path = tmp_path / "seen_ayat.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=missing):
        freeze_calc.read_seen_ayat(path, label_set_manifest_sha256=DIGEST)
