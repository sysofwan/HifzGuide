"""Sol's review round 3, R3.1 to R3.3 (#348, PR 3a), written before the code: ``brief.md`` "Sol r3"
(its rulings win) and ``reviewer-r3-findings.md``. Locked: later turns may add tests but never
weaken or rewrite these.

Contract this file pins
-----------------------
* **R3.1.** Every model's take-manifest items, joined on ``(site_id, intent, take_n)``, carry the
  WAV digest of the digest-checked KEPT take log, one to one, before any margin is joined. The
  reproduction is self-consistent: the manifest, the take-margins artifact (same digests, same
  order) and the site rows all agree with each other, and only the digests are wrong (two valid
  digests swapped, a digest the log never held, the digest of a take the owner discarded). The
  refusal is a ``ValueError`` naming ``wav_sha256``. The committed base and h448 take manifests do
  satisfy the rule (a plain data check on the committed inputs, so the rule is satisfiable).
* **R3.2.** Every confirm.1 manifest item's margin keys are exactly ``start_word .. start_word +
  words - 1`` (global word numbers), ``words`` being the frame list's. The reproduction relabels
  words in all four manifests, in every grade file and in the companion site rows alike, so the
  grades, the site rows and the manifests agree with each other and with the frame's key set;
  only the contiguity differs. The refusal is a ``ValueError`` naming ``frame``.
* **R3.3.** A named file whose path was added more than once in the history is refused, naming
  ``ancestor``: no choosing among additions. The reproduction deletes an arm's confirm.1 manifest
  after its adding commit and adds the path back with other bytes, the header naming the new
  bytes. The in-place replacement case of R2.5 stays as it is (``test_verdict_site_sol_r2.py``).
"""

from __future__ import annotations

import gzip
import json

import pytest

from training import verdict_readout_fixtures as fx
from training import verdict_readout_real_inputs as real
from training import verdict_readout_site_fixtures as sfx

TAKE_MODELS = ("base", "h448", "control", "labels_sukun")
CONFIRM = sfx.confirm_1_path


# --- R3.1: a take's digest belongs to its site, intent and take number ------------------------


def take_items():
    return sfx.Data().take_items


def drop_pair():
    """Two takes of the ``drop`` intent at different sites."""
    drops = [i for i, item in enumerate(take_items()) if item["intent"] == "drop"]
    return drops[0], drops[1]


def unkept_digest_of(index: int) -> str:
    """The digest of the take the owner discarded at item ``index``'s site and intent (the
    synthetic log's formula: the first take of that pair, the item holding the second)."""
    item = take_items()[index]
    name = item["site_id"].replace(":", "_")
    return sfx._sha(f"{name}:{item['intent']}:1")


def swap(first, second):
    def change(wavs):
        wavs[first], wavs[second] = wavs[second], wavs[first]

    return change


WAV_DEFECTS = {
    "two_drop_takes_swapped": swap(*drop_pair()),
    "correct_and_drop_of_one_site_swapped": swap(0, 1),
    "digest_the_log_never_held": lambda wavs: wavs.__setitem__(3, "ab" * 32),
    "digest_of_the_discarded_take": lambda wavs: wavs.__setitem__(0, unkept_digest_of(0)),
}


def with_wavs(model: str, change) -> dict:
    """``sfx.readout`` keyword arguments that give ``model``'s take manifest the digests ``change``
    leaves in the wav list, and its take-margins artifact the same list (margins untouched, still
    each take's own site word)."""
    wavs = [item["wav_sha256"] for item in take_items()]
    change(wavs)
    edits = {}

    def artifact(artifacts):
        artifacts[model]["wav_sha256"] = list(wavs)

    edits["take_margins_edit"] = artifact
    if model in ("base", "h448"):
        def frozen(inputs):  # the baselines' take manifests are frozen inputs
            name = f"deliberate_decodes_{model}"
            manifest = json.loads(gzip.decompress(inputs[name]))
            for item, wav in zip(manifest["items"], wavs):
                item["wav_sha256"] = wav
            inputs[name] = sfx._gz(json.dumps(manifest, sort_keys=True).encode("utf-8"))

        edits["input_edit"] = frozen
    else:
        def generated(kind, got_model, manifest):
            if (kind, got_model) == ("takes", model):
                manifest["items"] = [{**item, "wav_sha256": wav}
                                     for item, wav in zip(manifest["items"], wavs)]

        edits["producer_edit"] = generated
    return edits


@pytest.mark.parametrize("model", TAKE_MODELS)
@pytest.mark.parametrize("defect", WAV_DEFECTS)
def test_a_take_whose_digest_is_not_its_logged_one_is_refused(tmp_path, model, defect):
    with pytest.raises(ValueError, match="wav_sha256"):
        sfx.readout(tmp_path, **with_wavs(model, WAV_DEFECTS[defect]))


@pytest.mark.parametrize("model", ["base", "h448"])
def test_the_committed_baseline_take_manifests_hold_the_kept_logs_digests_one_to_one(model):
    kept = {(row["site_id"], row["intent"], row["take_n"]): row["sha256"]
            for row in real.jsonl("deliberate_take_log") if row["kept"]}
    items = json.loads(gzip.decompress(real.load_input(f"deliberate_decodes_{model}")))["items"]
    got = {(item["site_id"], item["intent"], item["take_n"]): item["wav_sha256"]
           for item in items}
    assert len(items) == len(got) == len(kept) == 350
    assert got == kept


# --- R3.2: the margin words are the contiguous window the frame declares ----------------------

CONFIRM_PREFIX = f"{fx.CONFIRM_1}:"
#: word -> relabelled word: an interior gap (2 becomes 11) and a gap before the last word.
GAPS = {"interior": {2: 11}, "before_the_last_word": {10: 12}}


def relabel(moves: dict[int, int]) -> dict:
    """``sfx.readout`` keyword arguments that relabel words in every place the readout reads one
    (all four confirm.1 manifests, every confirm.1 grade file, the companion site rows), so that
    they all agree with each other; the frame list still declares ten words from word 1."""
    def manifests(confirm_1):
        for manifest in confirm_1.values():
            for item in manifest["items"]:
                item["margins"] = {str(moves.get(int(word), int(word))): value
                                   for word, value in item["margins"].items()}

    def grades(rows_by_key):
        for key, rows in rows_by_key.items():
            if key[0] != fx.CONFIRM_1:
                continue
            for row in rows:
                row["word"] = moves.get(row["word"], row["word"])
            rows.sort(key=lambda row: (row["key"], row["word"]))

    def files(site_files):
        for site_file in site_files.values():
            for row in site_file.rows:
                if str(row.get("key", "")).startswith(CONFIRM_PREFIX) and "word" in row:
                    row["word"] = moves.get(row["word"], row["word"])

    return {"manifest_edit": manifests, "grade_edit": grades, "files_edit": files}


@pytest.mark.parametrize("gap", GAPS)
def test_margin_words_with_a_gap_that_grades_and_site_rows_share_are_refused(tmp_path, gap):
    with pytest.raises(ValueError, match="frame"):
        sfx.readout(tmp_path, **relabel(GAPS[gap]))


# --- R3.3: one addition per named path --------------------------------------------------------


@pytest.mark.parametrize("arm", sfx.ARMS)
def test_an_arm_manifest_deleted_and_added_back_with_other_bytes_is_refused(tmp_path, arm):
    with pytest.raises(ValueError, match="ancestor"):
        sfx.readout(tmp_path, readded=(CONFIRM(arm),))


@pytest.mark.parametrize("path", [CONFIRM("base"), CONFIRM("h448"), sfx.FRAME_LIST])
def test_a_baseline_or_the_frame_list_added_back_later_is_still_refused(tmp_path, path):
    with pytest.raises(ValueError, match="ancestor"):
        sfx.readout(tmp_path, readded=(path,))
