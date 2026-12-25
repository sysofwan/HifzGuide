"""Acceptance tests for the deliberate-takes reference file (#409), committed before the code, locked.

``tadabur.take_references`` builds ``tools/tadabur/deliberate_takes/references.jsonl``, the one
model-free realized reference per site that every take decode is graded against (principal r13
§3), and ``provenance.references.json`` beside it. The site list's own ``provenance.json`` is the
site list's and is never rewritten.

Contract these tests pin
------------------------
* ``build_references(sites) -> list[dict]`` over :class:`tadabur.deliberate_sites.Site` objects:
  one row per site, in the given order, each ``{site_id, reference, word_offsets,
  reference_index, prescribed, rule}``. ``reference`` is ``hafs_segment_reference`` over the
  window's ``words`` (``rule`` ``"plain"``) and ``word_offsets`` its per-word starts, one per window
  word (the phonetizer's final end offset is dropped). Where the phonetizer cannot read the window
  (a waqf lands on a leen word at its end) the ayah's next word is appended, the phonetization is
  cut where that word begins and stripped of its trailing space, and the row's rule is
  ``"next_word_cut"``. ``reference_index = word_offsets[word_index - window_start] + site_index``
  and ``prescribed`` names the haraka that follows the carrier there. A duplicated site id is a
  ``ValueError`` naming it.
* ``check_references(rows, sites)`` raises ``ValueError`` naming the site for a duplicate row, a
  site with no row and a row for no site; it returns ``None`` otherwise.
* ``main(argv)`` takes ``--sites`` (default: the committed list) and ``--out-dir`` (default: the
  committed directory), writes ``references.jsonl`` and ``provenance.references.json`` and
  reproduces the committed files byte for byte.
* The real files are committed: 210 rows, 208 ``plain`` and the two leen windows
  ``next_word_cut``, each row's site word equal to the site list's ``site_word``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tadabur import waqf_segments
from tadabur.deliberate_sites import read_sites
from tadabur.take_references import build_references, check_references, main
from tadabur.truth_sites import HARAKA_CHARS

REPO = Path(__file__).resolve().parents[2]
DELIBERATE = REPO / "tools" / "tadabur" / "deliberate_takes"
RELATIVE = "tools/tadabur/deliberate_takes"
SITES_SHA256 = "a60d315c428d1f29f1a83ab10b0a32a802f618f42371d871966a427df5ac69e5"
LEEN_WINDOWS = ("mid_word:95:6:52", "mid_word:88:17:2")
FIELDS = {"site_id", "reference", "word_offsets", "reference_index", "prescribed", "rule"}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


@pytest.fixture(scope="module")
def sites():
    return read_sites(DELIBERATE / "sites.jsonl")


@pytest.fixture(scope="module")
def committed() -> list[dict]:
    return _jsonl(DELIBERATE / "references.jsonl")


@pytest.fixture(scope="module")
def built(sites) -> list[dict]:
    return build_references(sites)


def _bound(provenance: Path, by: str = "path") -> dict[str, str]:
    """The digests a provenance file binds, keyed by recorded path (or by file name: a run into a
    scratch directory records an absolute path there)."""
    entries = json.loads(provenance.read_text(encoding="utf-8"))["label_files"]
    return {(entry["path"] if by == "path" else Path(entry["path"]).name): entry["sha256"]
            for entry in entries}


def _word_of(row: dict, site) -> str:
    offsets, text = row["word_offsets"], row["reference"]
    position = site.word_index - site.window_start
    end = offsets[position + 1] if position + 1 < len(offsets) else len(text)
    return text[offsets[position]:end].rstrip(" ")


# --- the committed file -------------------------------------------------------------------------


def test_the_site_list_the_references_are_built_from_is_unchanged():
    assert _sha((DELIBERATE / "sites.jsonl").read_bytes()) == SITES_SHA256


def test_the_committed_file_has_exactly_one_row_per_site_in_site_list_order(sites, committed):
    assert len(sites) == 210
    assert [row["site_id"] for row in committed] == [site.site_id for site in sites]


def test_208_rows_are_plain_and_the_two_leen_windows_are_next_word_cut(committed):
    cut = sorted(row["site_id"] for row in committed if row["rule"] == "next_word_cut")

    assert cut == sorted(LEEN_WINDOWS)
    assert sum(row["rule"] == "plain" for row in committed) == 208


def test_every_rows_site_word_equals_the_site_lists(sites, committed):
    wrong = [site.site_id for site, row in zip(sites, committed)
             if _word_of(row, site) != site.site_word]

    assert wrong == []


def test_a_row_has_exactly_the_reference_fields(committed):
    assert all(set(row) == FIELDS for row in committed)


def test_word_offsets_start_every_window_word_in_increasing_order(sites, committed):
    for site, row in zip(sites, committed):
        offsets = row["word_offsets"]
        assert len(offsets) == len(site.words), site.site_id
        assert all(isinstance(start, int) and 0 <= start < len(row["reference"])
                   for start in offsets), site.site_id
        assert offsets == sorted(set(offsets)), site.site_id


def test_reference_index_is_the_site_words_carrier_followed_by_the_prescribed_haraka(
        sites, committed):
    for site, row in zip(sites, committed):
        position = site.word_index - site.window_start
        index = row["reference_index"]
        text = row["reference"]

        assert index == row["word_offsets"][position] + site.site_index, site.site_id
        assert text[index] == site.site_word[site.site_index], site.site_id
        assert row["prescribed"] in HARAKA_CHARS, site.site_id
        assert text[index + 1] == HARAKA_CHARS[row["prescribed"]], site.site_id


def test_a_plain_row_is_the_windows_own_phonetization(sites, committed):
    reference = waqf_segments.hafs_segment_reference()
    for site, row in zip(sites, committed):
        if row["rule"] != "plain":
            continue
        text, offsets = reference(list(site.words))

        assert row["reference"] == text, site.site_id
        assert row["word_offsets"] == offsets[:len(site.words)], site.site_id


@pytest.mark.parametrize("site_id", LEEN_WINDOWS)
def test_a_next_word_cut_row_keeps_the_last_word_in_wasl_form(sites, committed, site_id):
    """Phonetized with the ayah's next word, then cut where that word begins (not re-phonetized
    as a window, which would put a waqf on the leen word)."""
    site = next(site for site in sites if site.site_id == site_id)
    row = next(row for row in committed if row["site_id"] == site_id)
    ayah = waqf_segments.uthmani_words(f"{site.surah}:{site.ayah}")
    words = list(site.words)
    text, offsets = waqf_segments.hafs_segment_reference()([*words, ayah[site.window_end]])

    assert row["reference"] == text[:offsets[len(words)]].rstrip(" ")
    assert row["word_offsets"] == offsets[:len(words)]
    assert not row["reference"].endswith(" ")


# --- the builder ---------------------------------------------------------------------------------


def test_the_builder_reproduces_the_committed_rows(built, committed):
    assert built == committed


def test_the_builder_is_deterministic(sites, built):
    assert build_references(sites) == built


def test_main_writes_the_committed_bytes_twice_over(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    for out_dir in (first, second):
        out_dir.mkdir()
        assert main(["--out-dir", str(out_dir)]) == 0

    assert (first / "references.jsonl").read_bytes() == (second / "references.jsonl").read_bytes()
    assert (first / "references.jsonl").read_bytes() == (DELIBERATE / "references.jsonl").read_bytes()
    assert _bound(first / "provenance.references.json", by="name") == _bound(
        second / "provenance.references.json", by="name")
    assert not (first / "provenance.json").exists()


def test_the_provenance_names_no_model_and_binds_the_site_list_and_the_references():
    provenance = json.loads(
        (DELIBERATE / "provenance.references.json").read_text(encoding="utf-8"))

    assert provenance["parents"] == []
    assert _bound(DELIBERATE / "provenance.references.json") == {
        f"{RELATIVE}/sites.jsonl": SITES_SHA256,
        f"{RELATIVE}/references.jsonl": _sha((DELIBERATE / "references.jsonl").read_bytes()),
    }


def test_the_site_lists_own_provenance_still_binds_only_the_site_list():
    provenance = json.loads((DELIBERATE / "provenance.json").read_text(encoding="utf-8"))

    assert provenance["label_files"] == [
        {"path": f"{RELATIVE}/sites.jsonl", "sha256": SITES_SHA256}]


def test_main_refuses_a_site_list_that_repeats_a_site_and_writes_nothing(tmp_path):
    lines = (DELIBERATE / "sites.jsonl").read_text(encoding="utf-8").splitlines()
    repeated = tmp_path / "sites.jsonl"
    repeated.write_text("\n".join([*lines, lines[0]]) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    with pytest.raises((ValueError, SystemExit)):
        main(["--sites", str(repeated), "--out-dir", str(out_dir)])

    assert list(out_dir.iterdir()) == []


# --- duplicate, missing and unknown sites are refused ----------------------------------------------


def test_the_builder_refuses_a_site_listed_twice(sites):
    with pytest.raises(ValueError, match=sites[0].site_id):
        build_references([sites[0], sites[1], sites[0]])


def test_a_complete_one_row_per_site_set_passes_the_check(sites, built):
    assert check_references(built, sites) is None


def test_a_site_with_two_rows_is_refused(sites, built):
    with pytest.raises(ValueError, match=sites[3].site_id):
        check_references([*built, built[3]], sites)


def test_a_site_with_no_row_is_refused(sites, built):
    with pytest.raises(ValueError, match=sites[3].site_id):
        check_references([row for row in built if row["site_id"] != sites[3].site_id], sites)


def test_a_row_for_a_site_that_is_not_listed_is_refused(sites, built):
    stranger = {**built[0], "site_id": "mid_word:1:1:0"}

    with pytest.raises(ValueError, match="mid_word:1:1:0"):
        check_references([*built, stranger], sites)
