"""Regressions for Sol's round-1 review of the freeze collector (#409 round 3).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (reviewer-r1-findings.md, as the brief's Decisions settle it)
------------------------------------------------------------------------------------
* **R1.1** ``freeze_calc.read_take_decodes`` ties a reference row to the site's own occurrence of
  the carrier (principal r13 §3). A reference is the window's phonetic words joined by one space,
  and the site row's ``word_index - window_start`` is the target word's place in it. The reader
  needs ``word_index`` and ``window_start`` on every site row it reads a reference for (a
  ``ValueError`` naming the site when a row lacks them or the place is outside the window) and
  refuses, naming the site, a reference whose word at that place is not ``site_word`` or whose
  ``reference_index`` is not that word's offset plus ``site_index``. The prescribed haraka is
  checked at that target.
* **R1.2** ``freeze_calc.s3_slots(..., marks_from=candidate)`` fixes its denominator on the slots
  base left aligned and unmarked, before it looks at the candidate. A slot base marked is never
  an unseen slot, whatever the candidate's text says there.
* **R1.3** ``clean_tlog_freeze.main``: the write path and ``--compute`` refuse (``SystemExit``
  naming that a freeze is "already" committed) when ``docs/clean-tlog-freeze.json`` is committed,
  and refuse (naming that HEAD "moved") when HEAD changes while the sections are collected; nothing
  is written. Only ``--check`` keeps the historical scan at the record's generator commit.
* **R1.4, R1.5 (declined, with explicit refusals)** the collector supports only a pilot power stop
  at the #381 sitting. It refuses with a message that says ``pilot`` when the verdicts hold an id
  outside the pilot key, when ``power.json`` is not a power stop at the pilot, and when a G1
  remedy is committed (the message also names ``G1``).
* **R1.6** ``clean_tlog_freeze.read_remedies``: a tracked remedies file that is deleted from the
  worktree or the index, or replaced by something that is not a file, is refused (``ValueError``
  naming ``remedies``); only a path absent from both HEAD and the worktree means "no remedies". A
  remedy's amendment commit must be an ancestor of HEAD, so an amendment on an unmerged sibling
  branch is refused (``ValueError`` naming the commit).
"""

from __future__ import annotations

import json

import pytest

from training import clean_tlog_freeze, freeze_calc
from training import freeze_a8
from training import freeze_collect_fixtures as fx
from training import freeze_fixtures as fixtures
from training import freeze_scan

# --- R1.1: the reference index is the target word's -------------------------------------------

WORD = "كَتَبَ"                    # C1 = ك at index 0, prescribed fatha
OTHER = "كُتِبَ"                   # the same carrier, a different haraka
FOREIGN = "هُوَ"
STEP = len(WORD) + 1               # the second word starts one space after the first
SITE = "mid_word:1:1:0"


def _take_world(window, *, position, site_word=WORD, index=None, prescribed="fatha",
                window_start=0, with_places=True):
    """One site, its correct and drop takes, and a reference over ``window``."""
    site = {"site_id": SITE, "site_word": site_word, "site_index": 0}
    if with_places:
        site.update(word_index=window_start + position, window_start=window_start)
    if index is None:
        index = sum(len(word) + 1 for word in window[:position])
    items, kept = [], []
    for intent in ("correct", "drop"):
        digest = f"{intent}".encode().hex().ljust(64, "0")
        items.append({"key": f"{SITE}#{intent}#1", "site_id": SITE, "intent": intent,
                      "take_n": 1, "audio_filename": f"{intent}.wav", "wav_sha256": digest,
                      "checks": [{"flush": True, "hop": " ".join(window), "overlap": ""}]})
        kept.append({"site_id": SITE, "intent": intent, "take_n": 1, "kept": True,
                     "sha256": digest, "audio_filename": f"{intent}.wav"})
    manifest = {
        "producer": {"model": "base", "fingerprints": {},
                     "identity": {"hub_revision": fixtures.BASE_MODEL_REVISION}},
        "frame": {"source": "deliberate_takes", "takes": len(items), "take_log_sha256": "a" * 64,
                  "site_list_sha256": "b" * 64, "references_sha256": "c" * 64},
        "items": items}
    starts = [sum(len(word) + 1 for word in window[:number]) for number in range(len(window))]
    references = [{"site_id": SITE, "reference": " ".join(window), "word_offsets": starts,
                   "reference_index": index, "prescribed": prescribed, "rule": "plain"}]
    return manifest, {"model": "base", "kept_takes": kept, "sites": [site],
                      "references": references, "take_log_sha256": "a" * 64,
                      "references_sha256": "c" * 64}


def _read(window, **kwargs):
    manifest, arguments = _take_world(window, **kwargs)
    return freeze_calc.read_take_decodes(manifest, **arguments)


@pytest.mark.parametrize("window, position, index, window_start", [
    ([WORD, WORD], 0, 0, 0),
    ([WORD, WORD], 1, STEP, 0),
    ([FOREIGN, WORD, WORD], 1, len(FOREIGN) + 1, 0),
    ([FOREIGN, FOREIGN, WORD, FOREIGN], 2, 2 * (len(FOREIGN) + 1), 13),
], ids=["first of two", "second of two", "after a foreign word", "window offset 13"])
def test_the_index_on_the_target_words_carrier_is_read(window, position, index, window_start):
    assert len(_read(window, position=position, index=index, window_start=window_start)) == 2


@pytest.mark.parametrize("position, index", [(0, STEP), (1, 0)],
                         ids=["first word's site, second kaf", "second word's site, first kaf"])
def test_the_other_occurrence_of_a_repeated_carrier_and_haraka_is_refused(position, index):
    with pytest.raises(ValueError, match=SITE):
        _read([WORD, WORD], position=position, index=index)


def test_a_reference_whose_target_word_is_not_the_site_word_is_refused_even_on_the_same_letter():
    # the window's word at the site's place is FOREIGN; index 0 lands on a kaf with a fatha, in
    # the other word, so only the target-word rule can refuse it
    with pytest.raises(ValueError, match=SITE):
        _read([WORD, FOREIGN], position=1, index=0)


def test_the_prescribed_haraka_is_read_at_the_target_not_at_another_word():
    window = [WORD, OTHER]

    assert len(_read(window, position=1, site_word=OTHER, prescribed="damma")) == 2
    with pytest.raises(ValueError, match=SITE):
        _read(window, position=1, site_word=OTHER, prescribed="fatha")


def test_the_target_is_found_from_the_window_start_not_the_ayah_word_index():
    # word_index 15 and window_start 13 place the site third in its window, not 16th
    window = [FOREIGN, FOREIGN, WORD, FOREIGN, FOREIGN]
    index = 2 * (len(FOREIGN) + 1)

    assert len(_read(window, position=2, index=index, window_start=13)) == 2
    with pytest.raises(ValueError, match=SITE):
        _read(window, position=2, index=0, window_start=13)


def test_a_site_placed_outside_its_window_is_refused_naming_the_site():
    manifest, arguments = _take_world([WORD, WORD], position=0)
    arguments["sites"][0]["word_index"] = 5

    with pytest.raises(ValueError, match=SITE):
        freeze_calc.read_take_decodes(manifest, **arguments)


@pytest.mark.parametrize("missing", ["word_index", "window_start"])
def test_a_site_row_without_its_place_in_the_window_is_refused_naming_the_site(missing):
    manifest, arguments = _take_world([WORD, WORD], position=0)
    del arguments["sites"][0][missing]

    with pytest.raises(ValueError, match=SITE):
        freeze_calc.read_take_decodes(manifest, **arguments)


# --- R1.2: S3's denominator is fixed on base's unmarked slots --------------------------------

ITEM = {"key": "clean:shard:1", "gating": True, "surah": 2, "ayah": 7}
MID_WORD = "يَكذِبُ"                # the ك is sakin inside the word
MARKED = "يَكَذِبُ"                 # base (or a candidate) puts a fatha on it
UNALIGNED = "سَمَعَ"


def _slots(reference, decode, **extra):
    words = reference.split(" ")
    return freeze_calc.s3_slots(ITEM, decode, reference, graded_words=set(range(1, len(words) + 1)),
                                waqf_words=frozenset(), **extra)


def _unseen(slots) -> int:
    return freeze_calc.s3_unseen_count(slots, set())


@pytest.mark.parametrize("candidate", [MID_WORD, UNALIGNED, MARKED],
                         ids=["candidate unmarked", "candidate unaligned", "candidate marked"])
def test_a_slot_base_marked_is_never_unseen_whatever_the_candidate_says(candidate):
    assert _unseen(_slots(MID_WORD, MARKED)) == 0                          # base alone
    assert _unseen(_slots(MID_WORD, MARKED, marks_from=candidate)) == 0


def test_only_the_slots_base_left_unmarked_are_counted_in_candidate_mode():
    reference = f"{MID_WORD} مِن بَدَ"
    base = f"{MARKED} مِن بَدَ"                    # base marks word 1's slot and leaves word 2's
    candidate = reference                        # the candidate leaves both unmarked

    assert _unseen(_slots(reference, base)) == 1
    assert _unseen(_slots(reference, base, marks_from=candidate)) == 1


@pytest.mark.parametrize("candidate, counted", [(MID_WORD, 1), (UNALIGNED, 1), (MARKED, 0)],
                         ids=["unmarked", "unaligned", "marked"])
def test_an_eligible_slot_follows_the_candidates_reading(candidate, counted):
    slots = _slots(MID_WORD, MID_WORD, marks_from=candidate)

    assert _unseen(slots) == counted


# --- R1.3: one revision is scanned, collected and recorded -----------------------------------

FREEZE = "docs/clean-tlog-freeze.json"
FLAGS = ["--frozen-on", "2026-12-24", "--attest-no-arm-decoded", "--attest-confirm-1-sealed"]
POST_FREEZE_MANIFEST = "docs/post-freeze-decode-manifest.json"
ARM_MANIFEST = {"producer": {"identity": {"config_arm": "control"}}}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """The session's shared synthetic checkout: read-only, so every test takes a copy first."""
    return fx.shared(tmp_path_factory)


@pytest.fixture(autouse=True)
def _slice_present(monkeypatch):
    """The synthetic history has no slice commit; the sealed-slice check is locked elsewhere."""
    monkeypatch.setattr(freeze_scan, "slice_commit_available", lambda *a, **k: True)


def _main(checkout, *extra, out=None):
    mode = ["--out-dir", str(out)] if out is not None else []
    return clean_tlog_freeze.main(
        ["--repo", str(checkout.root), "--harness-root", str(checkout.harness_root), *FLAGS,
         *mode, *extra], grade_qdat=fx.grade_all)


def _written(out) -> bool:
    return out.exists() and any(out.iterdir())


def _freeze_record(root) -> bytes:
    """What a committed freeze leaves for the scan: the generator commit it names."""
    return json.dumps({"generator": {"git_commit": fx.git(root, "rev-parse", "HEAD")}}).encode()


@pytest.fixture
def private(world, tmp_path):
    return fx.working_copy(world, tmp_path)


@pytest.mark.parametrize("mode", ["write", "compute"])
def test_a_committed_freeze_refuses_regeneration(private, tmp_path, capsys, mode):
    out = tmp_path / "docs"
    extra = {"write": {"out": out}, "compute": {}}[mode]
    arguments = ["--compute"] if mode == "compute" else []

    with fx.committed_change(private.root, FREEZE, _freeze_record(private.root)):
        with pytest.raises(SystemExit) as stop:
            _main(private, *arguments, **extra)

    assert "already" in str(stop.value.code).lower()
    assert not _written(out)
    assert "assembled" not in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["write", "compute"])
def test_a_manifest_committed_after_the_freeze_never_reaches_a_replacement(
        private, tmp_path, mode):
    out = tmp_path / "docs"
    extra = {"write": {"out": out}, "compute": {}}[mode]
    arguments = ["--compute"] if mode == "compute" else []

    with fx.committed_change(private.root, FREEZE, _freeze_record(private.root)):
        with fx.committed_change(private.root, POST_FREEZE_MANIFEST,
                                 json.dumps(ARM_MANIFEST).encode()):
            with pytest.raises(SystemExit):
                _main(private, *arguments, **extra)

    assert not _written(out)


def test_readiness_still_scans_the_generator_commit_after_a_freeze(private, capsys):
    with fx.committed_change(private.root, FREEZE, _freeze_record(private.root)):
        with fx.committed_change(private.root, POST_FREEZE_MANIFEST,
                                 json.dumps(ARM_MANIFEST).encode()):
            code = _main(private, "--check")

    said = capsys.readouterr().out
    assert code == 0 and "scan hit" not in said


@pytest.mark.parametrize("mode", ["write", "compute"])
def test_a_head_that_moves_during_the_collection_refuses_and_writes_nothing(
        private, tmp_path, monkeypatch, capsys, mode):
    out = tmp_path / "docs"
    extra = {"write": {"out": out}, "compute": {}}[mode]
    arguments = ["--compute"] if mode == "compute" else []
    real = freeze_a8.a8_section              # the collection's last section

    def advance_then_collect(*args, **kwargs):
        fx.git(private.root, "commit", "-q", "--allow-empty", "-m", "advance during collection")
        return real(*args, **kwargs)

    monkeypatch.setattr(freeze_a8, "a8_section", advance_then_collect)

    with pytest.raises(SystemExit) as stop:
        _main(private, *arguments, **extra)

    assert "moved" in str(stop.value.code).lower()
    assert not _written(out)
    assert "assembled" not in capsys.readouterr().out


# --- R1.4, R1.5: only a pilot power stop is supported ----------------------------------------

LOOK = "tools/tadabur/look_mistake"
EXTENSION_ID = "065ad0a9d4c71a11"        # new in extension 1, not in the pilot key


def _refusal(private, tmp_path, *extra) -> str:
    with pytest.raises(SystemExit) as stop:
        _main(private, *extra, out=tmp_path / "docs")
    assert not _written(tmp_path / "docs")
    return str(stop.value.code)


def test_a_verdict_on_an_id_outside_the_pilot_key_is_refused_saying_pilot(private, tmp_path):
    pilot_ids = {json.loads(line)["id"] for line in
                 (private.root / LOOK / "key.jsonl").read_text(encoding="utf-8").splitlines()}
    assert EXTENSION_ID not in pilot_ids
    verdicts = (private.root / LOOK / "verdicts.jsonl").read_bytes()
    row = {"id": EXTENSION_ID, "kinds": [], "note": "", "sub_reason": None,
           "verdict": "correct", "whole_played": False}
    extended = verdicts + (json.dumps(row) + "\n").encode()

    with fx.committed_change(private.root, f"{LOOK}/verdicts.jsonl", extended):
        said = _refusal(private, tmp_path)

    assert "pilot" in said.lower()


@pytest.mark.parametrize("edit", [{"stop": False}, {"block_boundary": False}],
                         ids=["no power stop", "no block boundary"])
def test_a_power_record_that_is_not_a_pilot_power_stop_is_refused_saying_pilot(
        private, tmp_path, edit):
    power = json.loads((private.root / LOOK / "power.json").read_text(encoding="utf-8"))
    changed = json.dumps({**power, **edit}, sort_keys=True).encode()

    with fx.committed_change(private.root, f"{LOOK}/power.json", changed):
        said = _refusal(private, tmp_path)

    assert "pilot" in said.lower()


def test_a_committed_g1_remedy_is_refused_naming_g1_and_the_pilot(private, tmp_path):
    amendment = private.facts.amendment_commit
    remedies = json.loads((private.root / fx.REMEDIES).read_text(encoding="utf-8"))
    remedies.append({"kind": "owner_amendment", "bar": "G1", "commit": amendment,
                     "date": "2026-12-24"})

    with fx.committed_change(private.root, fx.REMEDIES, json.dumps(remedies).encode()):
        said = _refusal(private, tmp_path)

    assert "G1" in said and "pilot" in said.lower()


# --- R1.6: remedy integrity ------------------------------------------------------------------

AMENDMENT = "docs/clean-tlog-preregistration-amendment-2.md"


def _commit(root, path, text) -> str:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    fx.git(root, "add", path)
    fx.git(root, "commit", "-qm", f"add {path}")
    return fx.git(root, "rev-parse", "HEAD")


def _remedy(commit):
    return {"kind": "owner_amendment", "bar": "S3", "commit": commit, "date": "2026-12-24"}


@pytest.fixture
def repo(tmp_path):
    fx.git(tmp_path, "init", "-q")
    _commit(tmp_path, "README.md", "x\n")
    return tmp_path


@pytest.fixture
def committed_remedy(repo):
    amendment = _commit(repo, AMENDMENT, "an amendment\n")
    _commit(repo, fx.REMEDIES, json.dumps([_remedy(amendment)]))
    assert clean_tlog_freeze.read_remedies(repo) == (_remedy(amendment),)
    return repo


def test_a_tracked_remedies_file_deleted_from_the_worktree_is_refused(committed_remedy):
    (committed_remedy / fx.REMEDIES).unlink()

    with pytest.raises(ValueError, match="remedies"):
        clean_tlog_freeze.read_remedies(committed_remedy)


def test_a_tracked_remedies_file_deleted_from_the_index_is_refused(committed_remedy):
    fx.git(committed_remedy, "rm", "-q", fx.REMEDIES)

    with pytest.raises(ValueError, match="remedies"):
        clean_tlog_freeze.read_remedies(committed_remedy)


def test_a_tracked_remedies_file_replaced_by_a_directory_is_refused(committed_remedy):
    path = committed_remedy / fx.REMEDIES
    path.unlink()
    path.mkdir()
    (path / "remedies.json").write_text("[]\n", encoding="utf-8")

    with pytest.raises(ValueError, match="remedies"):
        clean_tlog_freeze.read_remedies(committed_remedy)


def test_a_remedies_file_deleted_in_a_commit_means_no_remedies(committed_remedy):
    fx.git(committed_remedy, "rm", "-q", fx.REMEDIES)
    fx.git(committed_remedy, "commit", "-qm", "withdraw the remedies")

    assert clean_tlog_freeze.read_remedies(committed_remedy) == ()


def test_an_amendment_on_an_unmerged_sibling_branch_authorizes_nothing(repo):
    fx.git(repo, "checkout", "-q", "-b", "side")
    sibling = _commit(repo, AMENDMENT, "an amendment nobody merged\n")
    fx.git(repo, "checkout", "-q", "-")
    _commit(repo, fx.REMEDIES, json.dumps([_remedy(sibling)]))
    assert fx.git(repo, "rev-parse", "--verify", f"{sibling}^{{commit}}") == sibling

    with pytest.raises(ValueError, match=sibling):
        clean_tlog_freeze.read_remedies(repo)
