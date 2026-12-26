"""Reviewer r1's three findings on the PR 3b-i readout, as acceptance tests (#348).

Locked: later turns may add tests but never weaken or rewrite these.

**R1.1 is rejected, and this file pins the rejection.** The reviewer asked that every placed clip
keep at least one graded word for every model, else refuse. That would refuse every real run. On
fresh.look (4,779 kept clips, 2,798 of them gating; ``substitution_sizing/words.jsonl.gz``, strict)
h448 grades no word at all in 293 clips (172 of them gating) and base in 143 (71 gating): the app's
follow-along never reached them. The parent handles exactly that state ("an ungraded word carries
no flag") and reports graded-word coverage per model (prereg §8); a refusal here would be a rule
the signed text does not have. So a placed clip whose words are all ``graded: false`` in one
model's files, the records present in every grade file, must still read out. (The record-deleted
case is a different thing, and stays refused by the word-universe check:
``test_verdict_readout_frame.py::test_a_row_that_one_model_cannot_grade_is_refused``.)

**R1.2.** The 5% test is exact on the decimals in the pinned log's bytes. A JSON decoder that
rounds each token to a binary float first (``0.95000000000000001`` reads as ``0.95``) moves a drop
that is just below 5% onto exactly 5%. The cases below feed LITERAL JSONL through ``read_log`` and
``still_learning``: tokens a float rounds across the threshold, and drops that are exactly 5% in
decimal although float subtraction reads them below it.

**R1.3.** An arm's confirm.1 manifest must be named ``<arm>.confirm_1.json`` or
``<arm>.confirm_1.json.gz``, else the readout refuses. Its sidecar is then
``provenance.<arm>.confirm_1.json`` beside it. A reader that derives the sidecar from the
manifest's basename accepts ``archived_control.confirm_1.json`` with a sidecar of that name, and
accepts control's manifest under labels_sukun's name when labels_sukun's own sidecar (carrying the
same three digests) sits beside it, so each such world also commits the sidecar a basename-derived
reader would look for.
"""

from __future__ import annotations

import pytest

from training import verdict_arm_logs
from training import verdict_readout_fixtures as fx
from training import verdict_readout_site_fixtures as sfx

# --- R1.1: a clip no word of which one model grades still reads out ---------------------------


@pytest.mark.parametrize("model", fx.MODELS)
def test_a_placed_clip_that_a_model_grades_no_word_of_still_reads_out(tmp_path, model):
    victim = fx.items(fx.CONFIRM_1)[0]["key"]
    touched = []

    def ungrade(rows):
        for (set_name, file_model, *_), file_rows in rows.items():
            if set_name != fx.CONFIRM_1 or file_model != model:
                continue
            for row in file_rows:
                if row["key"] == victim:
                    row.update(
                        graded=False, flagged=False, causes=[], pairs=[], swaps=[], drops=[],
                        slots={"fatha": 0, "damma": 0, "kasra": 0},
                        drop_slots={"fatha": 0, "damma": 0, "kasra": 0})
                    touched.append(row["word"])

    out = sfx.readout(tmp_path, grade_edit=ungrade)
    assert touched, "the edit must reach the placed clip's records"
    assert out["rows"]["H1"]["status"] == "computed"
    assert out["rows"]["STILL_LEARNING"]["status"] == "computed"


# --- R1.2: the 5% test reads the log's decimals exactly --------------------------------------

STEPS, EVERY = fx.ARM_STEPS, fx.LOG_EVERY
EARLY, LATE = (STEPS - 6000, STEPS - 4500), (STEPS - 4500, STEPS - 3000)


def literal_log(early: str, late: str) -> bytes:
    """A ``metrics.jsonl`` whose ``kl_tlog`` tokens are the given decimal texts, byte for byte."""
    lines = []
    for step in range(EVERY, STEPS + 1, EVERY):
        token = early if EARLY[0] < step <= EARLY[1] else late if LATE[0] < step <= LATE[1] \
            else "2.0"
        lines.append(f'{{"haraka_agreement_tlog": 0.5, "haraka_frames_tlog": 100, '
                     f'"haraka_wrong_tlog": 0.2, "kl_tlog": {token}, "step": {step}, '
                     f'"total": 1.0}}')
    return ("\n".join(lines) + "\n").encode("utf-8")


#: (early token, late token, still falling?). The first four are below 5% in decimal although a
#: binary float reads the same tokens as exactly 5%; the last three are exactly 5% in decimal
#: although ``(float(early) - float(late)) / float(early)`` is below 0.05.
CASES = [
    ("1.0", "0.95000000000000001", False),
    ("0.99999999999999999", "0.95", False),
    ("1.00000000000000001", "0.95000000000000001", False),
    ("0.34999999999999999", "0.3325", False),
    ("0.7", "0.665", True),
    ("0.35", "0.3325", True),
    ("1.0", "0.95", True),
]


@pytest.mark.parametrize("early, late, falling", CASES)
def test_the_threshold_is_exact_on_the_literal_bytes_of_the_log(tmp_path, early, late, falling):
    with fx.checkout(tmp_path, arm_logs={"control": literal_log(early, late)}):
        rows = verdict_arm_logs.read_log("control")
        result = verdict_arm_logs.still_learning(rows, STEPS, EVERY)
    assert result["still_falling"] is falling


@pytest.mark.parametrize("early, late, falling", [CASES[0], CASES[1], CASES[4]])
def test_the_readout_applies_the_same_exact_test(tmp_path, early, late, falling):
    out = fx.readout(tmp_path, arm_logs={"control": literal_log(early, late)})
    arm = out["rows"]["STILL_LEARNING"]["value"]["arms"]["control"]
    assert arm["still_falling"] is falling


# --- R1.3: an arm's manifest is named for the arm ------------------------------------------------


def renamed(names: dict):
    """Patch the fixtures' confirm.1 manifest paths: ``names`` maps a model to its basename."""
    def path(model: str) -> str:
        return f"{sfx.MANIFEST_DIR}/{names.get(model, f'{model}.confirm_1.json')}"

    return path


@pytest.mark.parametrize("names", [
    {"control": "archived_control.confirm_1.json"},
    {"control": "control.confirm_1.json.bak"},
    {"control": "control_confirm_1.json"},
    {"control": "control.confirm_1.jsonl"},
    {"labels_sukun": "labels_sukun.confirm_2.json"},
    {"control": "labels_sukun.confirm_1.json", "labels_sukun": "control.confirm_1.json"},
], ids=["archived_prefix", "bak_suffix", "underscore", "jsonl", "confirm_2", "arms_swapped"])
def test_an_arm_manifest_not_named_for_its_arm_is_refused(tmp_path, monkeypatch, names):
    monkeypatch.setattr(sfx, "confirm_1_path", renamed(names))
    with pytest.raises(ValueError, match=r"confirm_1\.json"):
        sfx.readout(tmp_path, provenance_aliases=True)


@pytest.mark.parametrize("name", ["control.confirm_1.json", "control.confirm_1.json.gz"])
def test_both_canonical_spellings_are_accepted(tmp_path, monkeypatch, name):
    monkeypatch.setattr(sfx, "confirm_1_path", renamed({"control": name}))
    out = sfx.readout(tmp_path)
    assert out["rows"]["STILL_LEARNING"]["status"] == "computed"
