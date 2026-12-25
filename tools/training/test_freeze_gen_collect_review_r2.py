"""Regressions for Sol's round-2 review of the freeze collector (#409 round 3).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (reviewer-r2-findings.md, as the brief's Decisions settle it)
------------------------------------------------------------------------------------
* **R2.1** A take reference row gains ``word_offsets``: the start, in the stored phonetic string,
  of every Uthmani word of the window (one per word, from ``hafs_segment_reference``'s character
  mappings; the string itself is stored unchanged). Wasl merges words with no space, so
  ``freeze_calc.read_take_decodes`` takes the target word from the offsets and never by splitting
  on spaces: the word at ``word_index - window_start`` spans from its offset to the next offset
  (or the end of the string), ignoring a trailing space, and must equal ``site_word``;
  ``reference_index`` must be that offset plus ``site_index``. The offsets are validated: a list of
  integers, one per window word, strictly increasing, each inside the string; a row without them or
  with bad ones is refused with a ``ValueError`` naming the site. The tests below run on the REAL
  committed site list (all 210 rows, phonetized with ``waqf_segments.hafs_segment_reference``, plus
  the ``next_word_cut`` fallback for the two windows that end on a leen word), where the old
  space-splitting reader refuses 51.
* **R2.2** ``clean_tlog_freeze.main``: after collection and before returning or writing, every
  loaded input's digest is recomputed (the sealed manifest by Git metadata only) and the write path
  and ``--compute`` refuse, naming the input, when any differs from what was loaded, even with HEAD
  unchanged; nothing is written.
* **R2.3** ``clean_tlog_freeze.read_remedies``: the remedies path must be a regular file committed
  as a regular blob. A symlink (committed or not, whatever it points at), a directory (tracked or
  not) or any other type is refused with a ``ValueError`` naming ``remedies``; only a path absent
  from HEAD and the worktree means "no remedies".
"""

from __future__ import annotations

import json
import os

import pytest

from tadabur import waqf_segments
from training import clean_tlog_freeze, freeze_calc
from training import freeze_collect_fixtures as fx
from training import freeze_fixtures as fixtures
from training import freeze_scan

# --- R2.1: the reference offsets, on the real committed site list ---------------------------

SITES_PATH = fx.REPO / fx.SITES
MERGED = "mid_word:2:225:75"           # wasl merges the words around its target
LEEN_WINDOWS = ("mid_word:95:6:52", "mid_word:88:17:2")
HARAKA = {"َ": "fatha", "ُ": "damma", "ِ": "kasra"}


@pytest.fixture(scope="module")
def sites() -> list[dict]:
    return [json.loads(line) for line in SITES_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _reference_row(site: dict) -> dict:
    """The model-free reference row of one real site (principal r13 §3, with ``word_offsets``)."""
    reference = waqf_segments.hafs_segment_reference()
    words = site["words"]
    rule = "plain"
    try:
        text, offsets = reference(words)
    except KeyError:                       # a waqf lands on a leen word at the window's end
        ayah = waqf_segments.uthmani_words(f"{site['surah']}:{site['ayah']}")
        text, offsets = reference([*words, ayah[site["window_end"]]])
        text = text[:offsets[len(words)]].rstrip(" ")
        rule = "next_word_cut"
    position = site["word_index"] - site["window_start"]
    index = offsets[position] + site["site_index"]
    return {"site_id": site["site_id"], "reference": text, "word_offsets": offsets[:len(words)],
            "reference_index": index, "prescribed": HARAKA[site["site_word"][site["site_index"] + 1]],
            "rule": rule}


@pytest.fixture(scope="module")
def references(sites) -> list[dict]:
    return [_reference_row(site) for site in sites]


def _world(sites, references, model="base"):
    """A manifest, take log and arguments for ``read_take_decodes`` over ``sites``."""
    items, kept = [], []
    for site in sites:
        for intent in ("correct", "drop"):
            key = f"{site['site_id']}#{intent}#1"
            digest = fx.sha(key.encode())
            items.append({"key": key, "site_id": site["site_id"], "intent": intent, "take_n": 1,
                          "audio_filename": f"{intent}.wav", "wav_sha256": digest, "checks": []})
            kept.append({"site_id": site["site_id"], "intent": intent, "take_n": 1,
                         "kept": True, "sha256": digest})
    manifest = {
        "producer": {"model": model, "fingerprints": {},
                     "identity": {"hub_revision": fixtures.BASE_MODEL_REVISION}},
        "frame": {"source": "deliberate_takes", "takes": len(items), "take_log_sha256": "a" * 64,
                  "site_list_sha256": "b" * 64, "references_sha256": "c" * 64},
        "items": items}
    return manifest, {"model": model, "kept_takes": kept, "sites": sites,
                      "references": references, "take_log_sha256": "a" * 64,
                      "references_sha256": "c" * 64}


def _one_site(sites, references, site_id, **edits):
    """The reader's world over one real site, with ``edits`` applied to its reference row."""
    site = next(site for site in sites if site["site_id"] == site_id)
    row = {**next(row for row in references if row["site_id"] == site_id), **edits}
    return _world([site], [row])


@pytest.fixture(scope="module")
def plain(sites, references) -> str:
    """A real site the old space-splitting reader accepts, with the target past the first word."""
    by_id = {row["site_id"]: row for row in references}
    return next(site["site_id"] for site in sites
                if len(by_id[site["site_id"]]["reference"].split(" ")) == len(site["words"])
                and site["word_index"] - site["window_start"] >= 2
                and site["site_id"].startswith("mid_word:"))


def test_the_real_site_list_has_the_cases_that_break_a_space_split(sites, references):
    by_id = {row["site_id"]: row for row in references}
    merged = [site["site_id"] for site in sites
              if len(by_id[site["site_id"]]["reference"].split(" ")) != len(site["words"])]

    assert len(sites) == 210 and MERGED in merged and len(merged) > 50
    assert {row["site_id"] for row in references if row["rule"] == "next_word_cut"} == set(
        LEEN_WINDOWS)


def test_every_real_site_reads_with_its_offsets(sites, references):
    manifest, arguments = _world(sites, references)

    items = freeze_calc.read_take_decodes(manifest, **arguments)

    assert len(items) == 2 * len(sites)


def test_the_merged_window_site_reads_with_its_offsets(sites, references):
    manifest, arguments = _one_site(sites, references, MERGED)

    assert len(freeze_calc.read_take_decodes(manifest, **arguments)) == 2


def test_the_first_hundred_mid_word_sites_read_with_their_offsets(sites, references):
    mid_word = [site for site in sites if site["site_id"].startswith("mid_word:")][:100]
    wanted = {site["site_id"] for site in mid_word}
    manifest, arguments = _world(mid_word, [row for row in references if row["site_id"] in wanted])

    assert len(freeze_calc.read_take_decodes(manifest, **arguments)) == 200


@pytest.mark.parametrize("shift", ["the previous word's offset", "one character on"])
def test_a_wrong_index_in_a_merged_window_is_refused_naming_the_site(sites, references, shift):
    row = next(row for row in references if row["site_id"] == MERGED)
    site = next(site for site in sites if site["site_id"] == MERGED)
    position = site["word_index"] - site["window_start"]
    index = (row["word_offsets"][position - 1] + site["site_index"]
             if shift.startswith("the previous") else row["reference_index"] + 1)
    manifest, arguments = _one_site(sites, references, MERGED, reference_index=index)

    with pytest.raises(ValueError, match=MERGED):
        freeze_calc.read_take_decodes(manifest, **arguments)


def test_offsets_that_put_the_target_on_another_word_are_refused(sites, references, plain):
    row = next(row for row in references if row["site_id"] == plain)
    site = next(site for site in sites if site["site_id"] == plain)
    position = site["word_index"] - site["window_start"]
    offsets = list(row["word_offsets"])
    offsets[position] = offsets[position - 1] + 1           # still increasing, wrong word
    manifest, arguments = _one_site(sites, references, plain, word_offsets=offsets)

    with pytest.raises(ValueError, match=plain):
        freeze_calc.read_take_decodes(manifest, **arguments)


def _bad_offsets(offsets: list[int], length: int) -> dict:
    return {
        "one short": offsets[:-1],
        "one extra": [*offsets, length - 1],
        "not increasing": [offsets[0], offsets[2], offsets[1], *offsets[3:]],
        "repeated": [offsets[0], offsets[1], offsets[1], *offsets[3:]],
        "negative": [-1, *offsets[1:]],
        "past the string": [*offsets[:-1], length],
        "a bool": [offsets[0], True, *offsets[2:]],
        "a float": [offsets[0], float(offsets[1]), *offsets[2:]],
        "a string": [offsets[0], str(offsets[1]), *offsets[2:]],
        "not a list": {"0": 0},
        "empty": [],
    }


@pytest.mark.parametrize("name", list(_bad_offsets([0, 5, 9, 12, 20], 40)))
def test_offsets_that_are_not_one_increasing_in_range_start_per_word_are_refused(
        sites, references, plain, name):
    row = next(row for row in references if row["site_id"] == plain)
    bad = _bad_offsets(row["word_offsets"], len(row["reference"]))[name]
    manifest, arguments = _one_site(sites, references, plain, word_offsets=bad)

    with pytest.raises(ValueError, match=plain):
        freeze_calc.read_take_decodes(manifest, **arguments)


def test_a_reference_row_without_offsets_is_refused_naming_the_site(sites, references, plain):
    site = next(site for site in sites if site["site_id"] == plain)
    row = {key: value for key, value in next(
        row for row in references if row["site_id"] == plain).items() if key != "word_offsets"}
    manifest, arguments = _world([site], [row])

    with pytest.raises(ValueError, match=plain):
        freeze_calc.read_take_decodes(manifest, **arguments)


@pytest.mark.parametrize("site_id", [MERGED, LEEN_WINDOWS[0], "mid_word:3:77:144"])
def test_a_real_merged_reference_goes_through_x1_whole(sites, references, site_id):
    row = next(row for row in references if row["site_id"] == site_id)
    index, text = row["reference_index"], row["reference"]

    def item(intent, decoded):
        return {"key": f"{site_id}#{intent}#1", "site_id": site_id, "intent": intent,
                "take_n": 1, "checks": [{"flush": True, "hop": decoded, "overlap": ""}]}

    followed = [item("correct", text), item("drop", text)]
    dropped = [item("correct", text), item("drop", fx.dropped_text(text, index))]

    assert freeze_calc.x1_discordant(followed, dropped, [row], [site_id]) == 1
    assert freeze_calc.x1_discordant(followed, followed, [row], [site_id]) == 0


# --- R2.2: the bytes collected are the bytes loaded ------------------------------------------

FLAGS = ["--frozen-on", "2026-12-24", "--attest-no-arm-decoded", "--attest-confirm-1-sealed"]
SEEN_NAME = "label_set_seen_ayat"
EVERY_AYAH = [f"{surah}:{ayah}" for surah in range(1, 115) for ayah in range(1, 287)]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """The session's shared synthetic checkout: read-only, so every test takes a copy first."""
    return fx.shared(tmp_path_factory)


@pytest.fixture(autouse=True)
def _slice_present(monkeypatch):
    """The synthetic history has no slice commit; the sealed-slice check is locked elsewhere."""
    monkeypatch.setattr(freeze_scan, "slice_commit_available", lambda *a, **k: True)


def _seen_with_everything(text: str) -> str:
    payload = json.loads(text)
    return json.dumps({**payload, "ayat": EVERY_AYAH})


def _with_a_blank_line(text: str) -> str:
    return text + "\n"


@pytest.mark.parametrize("name, relative, edit", [
    (SEEN_NAME, fx.SEEN_AYAT, _seen_with_everything),
    ("look_mistake_verdicts", "tools/tadabur/look_mistake/verdicts.jsonl", _with_a_blank_line),
], ids=["seen-ayat list read late", "verdicts read early"])
@pytest.mark.parametrize("mode", ["write", "compute"])
def test_an_input_edited_in_the_worktree_during_collection_refuses_with_head_unchanged(
        world, tmp_path, capsys, mode, name, relative, edit):
    private = fx.working_copy(world, tmp_path)
    out = tmp_path / "docs"
    head = fx.git(private.root, "rev-parse", "HEAD")
    target = private.root / relative

    def edit_then_grade(decodes, harness):
        target.write_text(edit(target.read_text(encoding="utf-8")), encoding="utf-8")
        return fx.grade_all(decodes, harness)

    arguments = ["--out-dir", str(out)] if mode == "write" else ["--compute"]

    with pytest.raises(SystemExit) as stop:
        clean_tlog_freeze.main(
            ["--repo", str(private.root), "--harness-root", str(private.harness_root), *FLAGS,
             *arguments], grade_qdat=edit_then_grade)

    said = str(stop.value.code)
    assert fx.git(private.root, "rev-parse", "HEAD") == head
    assert name in said or relative in said
    assert not (out.exists() and any(out.iterdir()))
    assert "assembled" not in capsys.readouterr().out


# --- R2.3: the remedies path is a regular committed file -------------------------------------

AMENDMENT = "docs/clean-tlog-preregistration-amendment-2.md"
TARGET = "remedy-target.json"


def _commit(root, path, text) -> str:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    fx.git(root, "add", path)
    fx.git(root, "commit", "-qm", f"add {path}")
    return fx.git(root, "rev-parse", "HEAD")


def _remedies_json(commit) -> str:
    return json.dumps([{"kind": "owner_amendment", "bar": "S3", "commit": commit,
                        "date": "2026-12-24"}])


@pytest.fixture
def repo(tmp_path):
    fx.git(tmp_path, "init", "-q")
    _commit(tmp_path, "README.md", "x\n")
    return tmp_path


@pytest.fixture
def amendment(repo) -> str:
    return _commit(repo, AMENDMENT, "an amendment\n")


def _link(repo, target=TARGET):
    link = repo / fx.REMEDIES
    link.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(os.path.relpath(repo / target, link.parent), link)
    return link


def test_a_committed_symlink_admits_no_uncommitted_remedy_bytes(repo, amendment):
    (repo / TARGET).write_text(_remedies_json(amendment), encoding="utf-8")   # never committed
    _link(repo)
    fx.git(repo, "add", fx.REMEDIES)
    fx.git(repo, "commit", "-qm", "link the remedies")

    with pytest.raises(ValueError, match="remedies"):
        clean_tlog_freeze.read_remedies(repo)

    (repo / TARGET).write_text("[]\n", encoding="utf-8")           # HEAD did not move
    with pytest.raises(ValueError, match="remedies"):
        clean_tlog_freeze.read_remedies(repo)


def test_a_committed_symlink_to_a_committed_file_is_still_refused(repo, amendment):
    _commit(repo, TARGET, _remedies_json(amendment))
    _link(repo)
    fx.git(repo, "add", fx.REMEDIES)
    fx.git(repo, "commit", "-qm", "link the remedies")

    with pytest.raises(ValueError, match="remedies"):
        clean_tlog_freeze.read_remedies(repo)


@pytest.mark.parametrize("kind", ["working symlink", "dangling symlink", "directory"])
def test_an_untracked_path_that_is_not_a_file_is_refused_not_ignored(repo, amendment, kind):
    path = repo / fx.REMEDIES
    if kind == "directory":
        path.mkdir(parents=True)
        (path / "remedies.json").write_text(_remedies_json(amendment), encoding="utf-8")
    else:
        if kind == "working symlink":
            (repo / TARGET).write_text(_remedies_json(amendment), encoding="utf-8")
        _link(repo, "does-not-exist.json" if kind == "dangling symlink" else TARGET)

    with pytest.raises(ValueError, match="remedies"):
        clean_tlog_freeze.read_remedies(repo)


def test_a_tracked_directory_at_the_remedies_path_is_refused(repo, amendment):
    _commit(repo, f"{fx.REMEDIES}/remedies.json", _remedies_json(amendment))

    with pytest.raises(ValueError, match="remedies"):
        clean_tlog_freeze.read_remedies(repo)


def test_nothing_at_the_path_still_means_no_remedies(repo):
    assert clean_tlog_freeze.read_remedies(repo) == ()
