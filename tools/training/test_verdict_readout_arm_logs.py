"""STILL_LEARNING and HARAKA_AGREEMENT, from the arms' committed training logs (#348, PR 3b-i),
written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Every log here is synthetic (``verdict_readout_fixtures.arm_log_rows``); the real
``tools/training/arm_runs/<arm>/metrics.jsonl`` are never read by a test, only their digests.

Contract this file pins
-----------------------
**The log.** A *logged row* is a training row: it carries ``total`` (the logs also hold evaluation
rows with no ``total``, some inside the windows; they are ignored). Training rows carry ``step``,
``kl_tlog``, ``haraka_agreement_tlog`` (the share of haraka frames the student matched),
``haraka_wrong_tlog`` (the share it voiced as a different haraka) and ``haraka_frames_tlog`` (their
count).

**``training.verdict_arm_logs.still_learning(rows, registered_steps, log_every)``** (prereg §8,
"Still learning?"), S = ``registered_steps``: the unweighted mean of ``kl_tlog`` over the logged
rows of ``early = (S-6000, S-4500]`` and ``late = (S-4500, S-3000]``, in exact decimal arithmetic
(each JSON number read as its shortest decimal text); ``relative_drop = (early - late) / early``;
``still_falling`` iff the drop is 5% or more (exactly 5% counts). It returns ``{"early": E,
"late": E, "relative_drop": float, "still_falling": bool}`` with ``E = {"window": [lo, hi],
"rows": int, "mean": float}``. Every logged step of a window (multiples of ``log_every``) must
have a row with a finite number in ``kl_tlog`` (not a bool, null or string): a missing row, a
missing key or a non-finite value is a ``ValueError`` naming ``kl_tlog`` or ``step``.

**``haraka_agreement(rows, registered_steps)``**: frame-weighted shares, ``sum(share x frames) /
sum(frames)``, of match (``haraka_agreement_tlog``) and of a different haraka
(``haraka_wrong_tlog``). It returns ``{"headline": H, "trend": {"early": H, "late": H}, "note":
str}`` with ``H = {"window": [first, last], "rows", "frames", "match_share",
"different_share"}``. The headline runs from the first logged row that carries the keys to step
S; the trend windows are the two above, labelled ``trend``. A row with ``haraka_frames_tlog``
0 (its shares null) is skipped and not counted in ``rows``. After the first row that carries the
keys, a row missing a key, a non-finite share, or a null share on a row with frames is a
``ValueError`` naming ``haraka``. ``note`` states that the signed text names no window.

**The readout** (``verdict_readout.run``, with and without site files) computes ``STILL_LEARNING``
and ``HARAKA_AGREEMENT`` (status ``computed``; ``value["arms"][arm]`` holds the two functions'
results plus ``registered_steps``, the keeper's from the freeze record) from
``tools/training/arm_runs/<arm>/metrics.jsonl``, read as a committed, unmodified file whose SHA-256
is ``verdict_arm_logs.LOG_SHA256[arm]``; a log that is missing, uncommitted or other than its pin
is a ``ValueError`` naming ``metrics.jsonl``. A log the pure functions refuse refuses the run.
"""

from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import pytest

from training import verdict_arm_logs
from training import verdict_readout_fixtures as fx
from training import verdict_readout_site_fixtures as sfx

REPO = Path(__file__).resolve().parents[2]
#: The digests of the two committed logs (``test_freeze_gen_committed_inputs.KEEPER_DIGESTS``).
REAL_PINS = {
    "control": "719759eecbd69974a248c93e074aef0e50f1eb918d6609f470bfdb9f499a6ad7",
    "labels_sukun": "70ded3e6dd7073d9808b8b0cb8c5d7b9fd9158d8ae3e212b8ce6e25483938a6a",
}
S = 6100  # small enough to build quickly; the windows are (100, 1600] and (1600, 3100]
EARLY, LATE = (S - 6000, S - 4500), (S - 4500, S - 3000)


def rows_of(arm: str, steps: int = S) -> list[dict]:
    return fx.arm_log_rows(arm, steps=steps)


def training(rows: list[dict]) -> list[dict]:
    return [row for row in rows if "total" in row]


def drop_step(rows: list[dict], step: int) -> list[dict]:
    return [row for row in rows if not ("total" in row and row["step"] == step)]


def set_at(rows: list[dict], step: int, **fields) -> list[dict]:
    out = [dict(row) for row in rows]
    for row in out:
        if "total" in row and row["step"] == step:
            row.update(fields)
    return out


def exact(value) -> Fraction:
    return Fraction(str(value))


# --- STILL_LEARNING ----------------------------------------------------------------------------


def still(rows):
    return verdict_arm_logs.still_learning(rows, registered_steps=S, log_every=fx.LOG_EVERY)


def test_the_windows_are_the_two_1500_step_windows_before_the_cooldown():
    result = still(rows_of("control"))
    assert result["early"]["window"] == list(EARLY) and result["late"]["window"] == list(LATE)
    assert result["early"]["rows"] == result["late"]["rows"] == 150


@pytest.mark.parametrize("arm", fx.ARMS)
def test_the_means_are_the_unweighted_means_of_the_windows_rows(arm):
    result = still(rows_of(arm))
    early, late = fx.ARM_KL_MEANS[arm]
    assert result["early"]["mean"] == pytest.approx(float(early), abs=1e-12)
    assert result["late"]["mean"] == pytest.approx(float(late), abs=1e-12)
    assert result["relative_drop"] == pytest.approx(
        float((exact(early) - exact(late)) / exact(early)), abs=1e-12)


def test_a_drop_of_exactly_five_percent_is_still_falling_though_floats_read_it_below():
    """0.102 -> 0.0969 is exactly 5%; ``(0.102 - 0.0969) / 0.102 < 0.05`` in binary floats."""
    assert (0.102 - 0.0969) / 0.102 < 0.05
    assert still(rows_of("control"))["still_falling"] is True


def test_a_smaller_drop_is_not_still_falling():
    assert still(rows_of("labels_sukun"))["still_falling"] is False


def test_a_rising_kl_is_not_still_falling_and_the_drop_is_negative():
    rows = [dict(row, kl_tlog=row["kl_tlog"] * 2) if "total" in row and row["step"] > LATE[0]
            and row["step"] <= LATE[1] else row for row in rows_of("labels_sukun")]
    result = still(rows)
    assert result["still_falling"] is False and result["relative_drop"] < 0


def test_the_rows_outside_the_windows_and_the_evaluation_rows_do_not_count():
    rows = rows_of("control")
    noise = [{"step": step, "overall_agreement": 0.1} for step in (EARLY[0] + 1, LATE[1])]
    shifted = [dict(row, kl_tlog=99.0) if "total" in row and not EARLY[0] < row["step"] <= LATE[1]
               else row for row in rows]
    assert still(shifted + noise) == still(rows)


@pytest.mark.parametrize("step", [EARLY[0] + 10, EARLY[1], LATE[0] + 10, LATE[1]])
def test_a_missing_logged_row_in_a_window_is_refused(step):
    with pytest.raises(ValueError, match="kl_tlog|step"):
        still(drop_step(rows_of("control"), step))


def test_a_row_without_the_key_is_refused():
    rows = rows_of("control")
    row = next(r for r in rows if r.get("step") == EARLY[0] + 20 and "total" in r)
    row.pop("kl_tlog")
    with pytest.raises(ValueError, match="kl_tlog"):
        still(rows)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, None, "0.1", True],
                         ids=["nan", "inf", "-inf", "null", "string", "bool"])
def test_a_value_that_is_not_a_finite_number_is_refused(bad):
    with pytest.raises(ValueError, match="kl_tlog"):
        still(set_at(rows_of("control"), LATE[0] + 30, kl_tlog=bad))


# --- HARAKA_AGREEMENT --------------------------------------------------------------------------


def haraka(rows):
    return verdict_arm_logs.haraka_agreement(rows, registered_steps=S)


def weighted(arm: str, low: int, high: int, *, skip=()) -> dict:
    """The expected shares, by construction of the synthetic log, in exact fractions."""
    steps = [s for s in range(fx.LOG_EVERY, S + 1, fx.LOG_EVERY)
             if low < s <= high and s not in skip]
    frames = sum(fx.haraka_frames(s) for s in steps)
    return {"rows": len(steps), "frames": frames,
            "match_share": sum(exact(fx.haraka_match(s, arm)) * fx.haraka_frames(s)
                               for s in steps) / frames,
            "different_share": sum(exact(fx.haraka_different(s, arm)) * fx.haraka_frames(s)
                                   for s in steps) / frames}


def assert_block(block: dict, want: dict) -> None:
    assert block["rows"] == want["rows"] and block["frames"] == want["frames"]
    assert block["match_share"] == pytest.approx(float(want["match_share"]), abs=1e-12)
    assert block["different_share"] == pytest.approx(float(want["different_share"]), abs=1e-12)


@pytest.mark.parametrize("arm", fx.ARMS)
def test_the_headline_is_every_logged_row_to_the_registered_steps(arm):
    result = haraka(rows_of(arm))
    assert result["headline"]["window"] == [fx.LOG_EVERY, S]
    assert_block(result["headline"], weighted(arm, 0, S))


@pytest.mark.parametrize("arm", fx.ARMS)
def test_the_trend_is_the_two_still_learning_windows(arm):
    result = haraka(rows_of(arm))
    for name, (low, high) in (("early", EARLY), ("late", LATE)):
        assert result["trend"][name]["window"] == [low, high]
        assert_block(result["trend"][name], weighted(arm, low, high))


def test_the_shares_are_weighted_by_frames_not_averaged():
    result = haraka(rows_of("control"))["headline"]
    steps = range(fx.LOG_EVERY, S + 1, fx.LOG_EVERY)
    plain = sum(fx.haraka_match(s, "control") for s in steps) / len(steps)
    assert result["match_share"] != pytest.approx(plain, abs=1e-9)


def test_the_output_says_the_signed_text_names_no_window():
    assert "names no window" in haraka(rows_of("control"))["note"].lower()


def test_rows_before_the_first_one_with_the_keys_are_not_part_of_the_headline():
    rows = rows_of("control")
    for row in training(rows)[:5]:
        for key in ("haraka_agreement_tlog", "haraka_wrong_tlog", "haraka_frames_tlog"):
            row.pop(key)
    result = haraka(rows)["headline"]
    assert result["window"] == [60, S]
    assert_block(result, weighted("control", 50, S))


def test_a_row_with_no_haraka_frames_is_skipped_and_not_counted():
    rows = set_at(rows_of("control"), 200, haraka_frames_tlog=0, haraka_agreement_tlog=None,
                  haraka_wrong_tlog=None)
    result = haraka(rows)
    assert_block(result["headline"], weighted("control", 0, S, skip={200}))
    assert_block(result["trend"]["early"], weighted("control", *EARLY, skip={200}))


@pytest.mark.parametrize("key", ["haraka_agreement_tlog", "haraka_wrong_tlog", "haraka_frames_tlog"])
def test_a_row_missing_a_key_after_the_first_is_refused(key):
    rows = rows_of("control")
    next(r for r in rows if r.get("step") == 500 and "total" in r).pop(key)
    with pytest.raises(ValueError, match="haraka"):
        haraka(rows)


@pytest.mark.parametrize("bad", [math.nan, math.inf, None], ids=["nan", "inf", "null"])
def test_a_share_that_is_not_finite_on_a_row_with_frames_is_refused(bad):
    with pytest.raises(ValueError, match="haraka"):
        haraka(set_at(rows_of("control"), 500, haraka_agreement_tlog=bad))


# --- the pins ----------------------------------------------------------------------------------


def test_the_logs_are_pinned_by_their_committed_digests():
    assert dict(verdict_arm_logs.LOG_SHA256) == REAL_PINS


@pytest.mark.parametrize("arm", fx.ARMS)
def test_the_committed_logs_hash_to_their_pins_and_no_value_is_read(arm):
    path = REPO / "tools" / "training" / "arm_runs" / arm / "metrics.jsonl"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == REAL_PINS[arm]


# --- through the readout -----------------------------------------------------------------------


@pytest.fixture(scope="module")
def bare(tmp_path_factory):
    return fx.readout(tmp_path_factory.mktemp("bare_logs"))


@pytest.fixture(scope="module")
def sited(tmp_path_factory):
    return sfx.readout(tmp_path_factory.mktemp("sited_logs"))


@pytest.mark.parametrize("run", ["bare", "sited"])
def test_both_lines_are_computed_with_and_without_site_files(request, run):
    out = request.getfixturevalue(run)
    for row_id in ("STILL_LEARNING", "HARAKA_AGREEMENT"):
        assert out["rows"][row_id]["status"] == "computed", row_id


@pytest.mark.parametrize("run", ["bare", "sited"])
@pytest.mark.parametrize("arm", fx.ARMS)
def test_each_arm_reads_its_own_log_to_its_registered_steps(request, run, arm):
    out = request.getfixturevalue(run)
    rows = fx.arm_log_rows(arm)
    expected = verdict_arm_logs.still_learning(
        rows, registered_steps=fx.ARM_STEPS, log_every=fx.LOG_EVERY)
    learning = out["rows"]["STILL_LEARNING"]["value"]["arms"][arm]
    assert learning["registered_steps"] == fx.ARM_STEPS
    assert learning["still_falling"] is expected["still_falling"]
    assert learning["relative_drop"] == pytest.approx(expected["relative_drop"], abs=1e-12)
    assert learning["early"]["window"] == [fx.ARM_STEPS - 6000, fx.ARM_STEPS - 4500]
    agreement = out["rows"]["HARAKA_AGREEMENT"]["value"]["arms"][arm]
    assert agreement["registered_steps"] == fx.ARM_STEPS
    assert agreement["headline"]["window"] == [fx.LOG_EVERY, fx.ARM_STEPS]
    assert "names no window" in agreement["note"].lower()


def test_the_two_arms_logs_are_not_mixed_up(bare):
    arms = bare["rows"]["STILL_LEARNING"]["value"]["arms"]
    assert arms["control"]["still_falling"] is True
    assert arms["labels_sukun"]["still_falling"] is False


def test_the_output_stays_strict_json(sited):
    json.dumps(sited, allow_nan=False)


def altered(arm: str) -> bytes:
    return fx.jsonl_bytes(fx.arm_log_rows(arm)) + b'{"step": 1, "note": "added"}\n'


@pytest.mark.parametrize("arm", fx.ARMS)
def test_a_log_that_is_not_its_pinned_digest_is_refused(tmp_path, arm):
    with pytest.raises(ValueError, match="metrics.jsonl"):
        fx.readout(tmp_path, arm_logs={arm: altered(arm)},
                   arm_log_pins={arm: hashlib.sha256(fx.arm_log(arm)).hexdigest()})


@pytest.mark.parametrize("arm", fx.ARMS)
def test_a_log_that_is_not_committed_is_refused(tmp_path, arm):
    with pytest.raises(ValueError, match="metrics.jsonl"):
        fx.readout(tmp_path, arm_logs={arm: None})


@pytest.mark.parametrize("arm", fx.ARMS)
def test_a_log_edited_after_its_commit_is_refused_even_when_its_digest_is_the_pin(tmp_path, arm):
    with pytest.raises(ValueError, match="metrics.jsonl"):
        fx.readout(tmp_path, arm_log_uncommitted=(arm,))


def window_gap(arm: str) -> bytes:
    return fx.jsonl_bytes(drop_step(fx.arm_log_rows(arm), fx.ARM_STEPS - 5000))


def test_a_log_with_a_missing_window_row_refuses_the_run(tmp_path):
    with pytest.raises(ValueError, match="kl_tlog|step"):
        fx.readout(tmp_path, arm_logs={"control": window_gap("control")})
