"""Sol r1 R1.3 and R1.6: the signed exclusions and the one signed stop (#410, first PR), locked.

Both are rulings about ``produce_confirm_1`` and ``carve_confirm_1`` on fresh.confirm.1 (the
fixtures are ``test_verdict_decode_confirm.py``'s; the real freeze record supplies
``ungradable.rule`` = ``no_ayah``, ``55:17``, ``90:8-10``, ``106:1-4``).

* **R1.3.** After the carve and before any audio is streamed, an otherwise-kept row whose
  ``assigned_label`` is a named ayah is left out, with the matching rule entry as its reason
  (``55:17``, ``90:8-10`` or ``106:1-4``). A row the carve already left out keeps the carve's
  reason, whatever its ayah. The named rows never count toward the 2%. The frame list's reasons
  are therefore ``SKIP_REASONS`` plus those entries. A nearby ayah that is not named
  (``90:11``, ``106:5``, ``55:18``) is decoded as usual.
* **R1.6.** The old share stops (``ParityStop`` in the carve, the 2%-of-frame stop in
  ``Frame.without``) stay for fresh.look. confirm.1 has one stop, the signed gating budget over
  the combined exclusions (carve reasons plus ``frames_short``): refusals of exempt or
  reported-only rows never trip a share stop, and two refusals that fit the budget one by one
  stop the run together.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from tadabur import tlog_pool
from training import confirm_decode
from training.confidence_dial_fresh import FRAMES_SHORT, SKIP_REASONS, item_key
from training.test_verdict_decode_confirm import (
    FILES,
    Run,
    _clips,
    _placement,
    _row,
)

RULE_REASONS = {"55:17", "90:8-10", "106:1-4"}


@pytest.fixture(autouse=True)
def fake_audio(monkeypatch):
    monkeypatch.setattr(tlog_pool, "default_audio",
                        lambda data: np.frombuffer(data, dtype=np.float32))


@pytest.fixture
def run(tmp_path, monkeypatch) -> Run:
    return Run(tmp_path, monkeypatch)


def _world(run: Run, *, total: int = 100, gating: int = 50, labels=None) -> None:
    """``total`` rows, the first ``gating`` of them gating, labelled ``1:1`` unless ``labels``."""
    labels = labels or {}
    run.rows = [_row(n, clip, stratum="gating" if n < gating else "reported:unclean",
                     label=labels.get(n, "1:1")) for n, clip in enumerate(_clips(total))]
    run.unphraseable, run.undecoded = set(), set()


def _parity_on(*ayat: tuple[int, int]):
    return lambda surah, ayah, reference: (3, 3) if (surah, ayah) in ayat else (3, 2)


def _reasons(run: Run) -> dict[int, str]:
    by_key = {row["key"]: row for row in run.frame_list()}
    return {row["row"]: by_key[item_key(row)].get("reason") for row in run.rows
            if "reason" in by_key[item_key(row)]}


def _decoded_rows(run: Run) -> set[int]:
    seen: set[int] = set()
    for decoder in run.decoders.values():
        inner = decoder.span_log_posteriors

        def record(spans, inner=inner):
            seen.update(int(samples[0]) for samples in spans)
            return inner(spans)

        decoder.span_log_posteriors = record
    return seen


# --- R1.3 -----------------------------------------------------------------------------------------
NAMED = {5: "55:17", 6: "90:9", 7: "106:3"}
KEPT_NEARBY = {8: "90:11", 9: "106:5", 10: "55:18"}


def test_a_phraseable_named_ayah_is_left_out_under_its_rule_entry_before_any_decode(run):
    _world(run, labels={**NAMED, **KEPT_NEARBY})
    decoded = _decoded_rows(run)
    run.produce()
    assert _reasons(run) == {5: "55:17", 6: "90:8-10", 7: "106:1-4"}
    assert decoded.isdisjoint(NAMED) and set(KEPT_NEARBY) <= decoded
    for model in ("base", "h448"):
        keys = {item["key"] for item in run.manifest(model)["items"]}
        assert not keys & {item_key(run.rows[n]) for n in NAMED}
        assert {item_key(run.rows[n]) for n in KEPT_NEARBY} <= keys


def test_the_frame_lists_reasons_are_the_skip_reasons_and_the_rule_entries(run):
    _world(run, labels=NAMED)
    run.produce()
    reasons = set(_reasons(run).values())
    assert reasons == RULE_REASONS
    assert reasons <= set(SKIP_REASONS) | RULE_REASONS
    assert all(entry in run.record["ungradable"]["rule"] for entry in RULE_REASONS)


def test_a_row_the_carve_already_left_out_keeps_the_carves_reason(run):
    _world(run, labels={5: "55:17", 60: "106:1", 61: "55:17"})
    run.rows[61] = {**run.rows[61], "straddles": True}
    run.undecoded = {60}
    run.produce()
    assert _reasons(run) == {5: "55:17", 60: "not_decoded", 61: "straddles"}


def test_named_ayat_rows_never_count_toward_the_two_percent(run):
    """Fifty gating rows allow one counted row: three named ones and one unphraseable pass."""
    _world(run, labels=NAMED)
    run.unphraseable = {0}
    run.produce()
    assert run.written() == FILES


# --- R1.6 -----------------------------------------------------------------------------------------
def test_a_gating_word_parity_refusal_on_a_named_ayah_is_not_a_share_stop(run):
    """One of 48 phraseable rows is above the old 2% parity stop; the signed budget counts 0."""
    _world(run, total=49, gating=49, labels={0: "55:17"})
    run.produce(muraja_placement=_parity_on((55, 17)))
    assert _reasons(run) == {0: "word_parity"}


def test_the_carve_only_command_has_the_same_single_stop(run):
    _world(run, total=49, gating=49, labels={0: "55:17"})
    arguments = {**run.carve_arguments(), "muraja_placement": _parity_on((55, 17))}
    frame = confirm_decode.carve_confirm_1(run.rows, **arguments)
    assert [(left.reason, item_key(left.row)) for left in frame.left_out] == [
        ("word_parity", item_key(run.rows[0]))]


def test_reported_only_word_parity_refusals_above_two_percent_are_not_a_stop(run):
    _world(run, labels={50: "2:2", 51: "2:2", 52: "2:2"})
    run.produce(muraja_placement=_parity_on((2, 2)))
    assert _reasons(run) == {50: "word_parity", 51: "word_parity", 52: "word_parity"}


def test_reported_only_frames_short_above_two_percent_are_not_a_stop(run):
    _world(run)
    for row in (60, 61, 62):
        run.decoders["h448"].refuse(row)
    run.produce()
    assert _reasons(run) == {60: FRAMES_SHORT, 61: FRAMES_SHORT, 62: FRAMES_SHORT}
    for model in ("base", "h448"):
        keys = {item["key"] for item in run.manifest(model)["items"]}
        assert not keys & {item_key(run.rows[n]) for n in (60, 61, 62)}


def test_exclusions_that_fit_the_budget_one_by_one_stop_the_run_together(run):
    """Fifty gating rows allow one: a carve refusal and a decode refusal are two."""
    _world(run)
    run.unphraseable = {0}
    run.decoders["h448"].refuse(1)
    with pytest.raises(confirm_decode.GatingBudgetStop):
        run.produce()
    assert run.written() == set()


def test_the_stop_is_the_signed_one_not_parity_stop(run):
    from training.confidence_dial_fresh import ParityStop

    _world(run, total=49, gating=49, labels={0: "1:7", 1: "1:7"})
    with pytest.raises(confirm_decode.GatingBudgetStop) as stop:
        run.produce(muraja_placement=_parity_on((1, 7)))
    assert not isinstance(stop.value, ParityStop)
    assert json.dumps(run.record["ungradable"]["rule"])  # the rule is the freeze's own
