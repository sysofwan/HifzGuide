"""The readout is strict JSON, and H4 `worse` does not wait for the net rate (#348, PR 2, Sol r1
findings R1.4 and R1.5), written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins (``verdict_readout.run(run_dir)``)
----------------------------------------------------------
**R1.4.** The public result passes ``json.dumps(result, allow_nan=False)``, whatever the data.
An interval end the statistics leave unbounded (an undefined replicate takes the adverse endpoint,
prereg §7) is published as ``None`` with a status: every dict that has ``lower`` and ``upper``
(an interval, a ``gap_closed``, a dial or displayed entry, anywhere in ``rows``) also has
``lower_status`` and ``upper_status``, each ``"bounded"`` (a finite number) or ``"unbounded"``
(``None``). A point with no defined value is ``None``. Verdicts and outcomes are decided on the
internal infinities, not on the nulls: an unbounded upper end fails a bar that needs ``upper <=
margin``, an unbounded lower end fails G3. Finite bounds keep their current values.

**R1.5.** H4 ``outcome`` is decided in this order: ``improved`` / ``traded_for_empty_slots`` when
wrong_vowel's upper < 0 (by net's point, which must then exist), ``worse`` when its lower > 0
whether or not the net rate is defined, else ``inconclusive``. The net rate matters only when
wrong_vowel's upper < 0.
"""

from __future__ import annotations

import copy
import json
import math

import pytest

from training import verdict_readout_fixtures as fx
from training import verdict_readout_oracle as o

CONFIRM = fx.CONFIRM_1
STATUSES = {"bounded", "unbounded"}


def intervals(node, path="result"):
    """Every ``(path, dict)`` below ``node`` that holds both a ``lower`` and an ``upper``."""
    if isinstance(node, dict):
        if "lower" in node and "upper" in node:
            yield path, node
        for key, child in node.items():
            yield from intervals(child, f"{path}.{key}")
    elif isinstance(node, list):
        for index, child in enumerate(node):
            yield from intervals(child, f"{path}[{index}]")


def assert_strict_json(out):
    json.dumps(out, allow_nan=False)
    found = 0
    for path, interval in intervals(out):
        found += 1
        for end in ("lower", "upper"):
            status = interval.get(f"{end}_status")
            assert status in STATUSES, f"{path}.{end}_status"
            if status == "bounded":
                assert isinstance(interval[end], float) and math.isfinite(interval[end]), path
            else:
                assert interval[end] is None, path
    assert found > 30


def edit_confirm(change):
    def edit(rows):
        for key, file_rows in rows.items():
            if key[0] == CONFIRM:
                for row in file_rows:
                    change(row)
    return edit


def no_tah(row):
    row["letters"] = {"ب": 1}
    row["pairs"] = []


def tah_in_surah_1_only(row):
    if row["cluster"] != 1:
        no_tah(row)


def base_equals_h448(rows):
    for key in list(rows):
        if key[1] == "base":
            rows[key] = copy.deepcopy(rows[(key[0], "h448", *key[2:])])


def labels_sukun_without_net_rate(rows):
    """Wrong vowels on every graded word of the ship file; no slots, drops or swaps at all in
    the stripped files that H4's net rate and G3 read, so their denominators are zero."""
    for key, file_rows in rows.items():
        if key[:2] != (CONFIRM, "labels_sukun"):
            continue
        for row in file_rows:
            if not row["graded"]:
                continue
            if key[4] == "checks":
                row["swaps"] = [["fatha", "damma", 0]]
            else:
                row.update(swaps=[], drops=[], slots=dict.fromkeys(o.HARAKAS, 0),
                           drop_slots=dict.fromkeys(o.HARAKAS, 0))


@pytest.fixture(scope="module")
def default(tmp_path_factory):
    return fx.readout(tmp_path_factory.mktemp("json-default"))


@pytest.fixture(scope="module")
def no_tah_anywhere(tmp_path_factory):
    return fx.readout(tmp_path_factory.mktemp("json-no-tah"), edit=edit_confirm(no_tah))


@pytest.fixture(scope="module")
def tah_in_one_surah(tmp_path_factory):
    return fx.readout(tmp_path_factory.mktemp("json-one-surah"),
                      edit=edit_confirm(tah_in_surah_1_only))


@pytest.fixture(scope="module")
def no_net_rate(tmp_path_factory):
    return fx.readout(tmp_path_factory.mktemp("json-no-net"), edit=labels_sukun_without_net_rate)


def g8(out, arm="control"):
    return out["rows"]["G8"]["value"]["candidates"][arm]


# --- R1.4 ------------------------------------------------------------------------------------


def test_the_default_readout_is_strict_json_with_a_status_on_every_interval(default):
    assert_strict_json(default)
    for _, interval in intervals(default):
        assert interval["lower_status"] == interval["upper_status"] == "bounded"


def test_finite_bounds_keep_the_values_the_oracle_gives(default):
    h448 = o.gating(fx.all_rows()[(CONFIRM, "h448", "strict", "off", "checks")])
    control = o.gating(fx.all_rows()[(CONFIRM, "control", "strict", "off", "checks")])
    point, lower, upper = o.flag_ratio(o.universe_of(h448), control, h448)
    got = default["rows"]["H1"]["value"]["candidates"]["control"]
    assert (got["point"], got["lower"], got["upper"]) == pytest.approx((point, lower, upper))


def test_a_set_with_no_tah_word_publishes_null_ends_and_fails_g8_on_the_internal_infinity(
        no_tah_anywhere):
    assert_strict_json(no_tah_anywhere)
    for arm in fx.ARMS:
        got = g8(no_tah_anywhere, arm)
        assert got["point"] is None
        assert (got["lower"], got["upper"]) == (None, None)
        assert (got["lower_status"], got["upper_status"]) == ("unbounded", "unbounded")
        assert no_tah_anywhere["verdicts"][arm]["G8"] == "fail"
        assert no_tah_anywhere["rows"]["H5"]["value"]["candidates"][arm]["outcome"] == "inconclusive"


def test_a_defined_point_with_unbounded_ends_is_published_with_its_point(tah_in_one_surah):
    assert_strict_json(tah_in_one_surah)
    for arm in fx.ARMS:
        got = g8(tah_in_one_surah, arm)
        assert isinstance(got["point"], float) and math.isfinite(got["point"])
        assert (got["lower"], got["upper"]) == (None, None)
        assert (got["lower_status"], got["upper_status"]) == ("unbounded", "unbounded")
        assert tah_in_one_surah["verdicts"][arm]["G8"] == "fail"
        assert tah_in_one_surah["rows"]["H5"]["value"]["candidates"][arm]["outcome"] == \
            "inconclusive"


def test_a_gap_that_is_undefined_is_strict_json_too(tmp_path):
    out = fx.readout(tmp_path, edit=base_equals_h448)
    assert_strict_json(out)
    for arm in fx.ARMS:
        gap = out["rows"]["H4"]["value"]["candidates"][arm]["gap_closed"]
        assert gap["point"] is None
        assert (gap["lower_status"], gap["upper_status"]) == ("unbounded", "unbounded")


# --- R1.5 ------------------------------------------------------------------------------------


def test_the_net_rate_has_no_point_when_the_stripped_stream_holds_no_slots(no_net_rate):
    got = no_net_rate["rows"]["H4"]["value"]["candidates"]["labels_sukun"]
    assert got["net"]["point"] is None
    assert got["wrong_vowel"]["lower"] > 0


def test_h4_is_worse_when_wrong_vowels_rise_though_the_net_rate_is_undefined(no_net_rate):
    got = no_net_rate["rows"]["H4"]["value"]["candidates"]["labels_sukun"]
    assert got["outcome"] == "worse"
    assert no_net_rate["verdicts"]["labels_sukun"]["G9"] == "fail"


def test_the_other_arm_is_untouched_by_the_labels_sukun_edit(no_net_rate):
    assert no_net_rate["rows"]["H4"]["value"]["candidates"]["control"]["outcome"] == "improved"


def test_g3_fails_on_its_internal_lower_infinity_while_publishing_a_null(no_net_rate):
    got = no_net_rate["rows"]["G3"]["value"]["candidates"]["labels_sukun"]
    assert got["lower"] is None and got["lower_status"] == "unbounded"
    assert no_net_rate["verdicts"]["labels_sukun"]["G3"] == "fail"


def test_the_undefined_net_readout_is_strict_json(no_net_rate):
    assert_strict_json(no_net_rate)
