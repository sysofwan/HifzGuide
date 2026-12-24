"""Amendment 1 A8's four Ship A lists, rebuilt by the freeze (#409, round 1).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (``training.freeze_a8``)
------------------------------------------------
* ``a8_digest(site_ids) -> str`` -- the SHA-256 of the **sorted** site ids joined by newlines
  (A8: "the SHA-256 of its sorted site ids joined by newlines"), with no trailing newline.
* ``a8_section(root=REPO_ROOT, *, verdicts_path=None) -> dict`` -- the record's ``a8`` key, rebuilt from the committed
  ``tools/tadabur/ship_a/worklist.jsonl``, the owner's ``listening_session/verdicts.jsonl``,
  ``tadabur.exclusions.current()`` and ``exposure.unseen_violations`` by A8's own procedure.
  It is its own file so the (committed-data) rebuild runs beside the other test files.

The oracle is amendment 1 itself: the four digests, the site counts 45 / 22 / 364 / 42, the clip
counts 44 / 18 for the first two lists, and 443 of the 473 sites with a committed h448 result.
"""

from __future__ import annotations

import hashlib

import pytest

from training import freeze_a8
from training import freeze_fixtures as fixtures
from training import freeze_record

LISTS = ("letter_swap", "shaddah_not_prescribed", "mushaf_letter", "shaddah_as_prescribed")


def test_the_digest_is_over_the_sorted_ids_joined_by_newlines_without_a_trailing_one():
    expected = hashlib.sha256("a\nb\nc".encode("utf-8")).hexdigest()

    assert freeze_a8.a8_digest(["c", "a", "b"]) == expected
    assert freeze_a8.a8_digest(["a", "b", "c"]) == expected


def test_the_digest_of_one_site_is_the_hash_of_its_id_alone():
    assert freeze_a8.a8_digest(["x#0@1:ط↔ق"]) == hashlib.sha256(
        "x#0@1:ط↔ق".encode("utf-8")).hexdigest()


def test_the_rebuilt_lists_are_the_amendments_four_digests_and_counts():
    section = freeze_a8.a8_section()

    assert tuple(section["lists"]) == LISTS
    for name in LISTS:
        entry = section["lists"][name]
        assert entry["sha256"] == freeze_record.A8_DIGESTS[name], name
    assert [section["lists"][name]["sites"] for name in LISTS] == [45, 22, 364, 42]
    assert section["lists"]["letter_swap"]["clips"] == 44
    assert section["lists"]["shaddah_not_prescribed"]["clips"] == 18
    for name in ("mushaf_letter", "shaddah_as_prescribed"):
        entry = section["lists"][name]
        assert 0 < entry["clips"] <= entry["sites"], name
    assert section["h448_check_sites"] == 443


def test_the_rebuilt_section_passes_the_schema():
    record = fixtures.valid_record()
    record["a8"] = freeze_a8.a8_section()

    assert freeze_record.validate(record) is None


def test_lists_that_differ_from_the_amendments_digests_are_refused(tmp_path):
    # ``verdicts_path`` points the rebuild at another verdicts file. An empty one empties every
    # list, so a digest cannot be copied from the amendment: it must be derived, and a derived
    # list that is not the amendment's is refused (architect r24 §1: "must equal the amendment's").
    empty = tmp_path / "verdicts.jsonl"
    empty.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="A8"):
        freeze_a8.a8_section(verdicts_path=empty)
