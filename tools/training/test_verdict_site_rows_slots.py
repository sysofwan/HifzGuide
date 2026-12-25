"""S1, S2, S3 and TAU_S_REPORTED, read from the ``panel`` and ``sukun_slots`` site files
(#348, PR 3a), written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
Inputs: the frozen ``truth_panel_draw`` (``items`` with ``item_id`` and ``strata``; ``strata``
with each stratum's HT ``weight``) and ``truth_panel_verdicts`` (``site_id``, ``heard``), the
``panel`` files (one row per panel item and model) and the ``sukun_slots`` files (one row per
mushaf-sukun-bearing slot of confirm.1 gating, identical keys in every model).

* **S1** (prereg §5.3; harness engine): population = panel items whose owner-heard mark is a
  haraka (fatha, damma, kasra) and where base's OR h448's ``panel`` row has ``harness_dropped``.
  It must have ``freeze.s1.population_n`` items (``ValueError`` naming ``s1`` otherwise).
  ``candidates.labels_sukun`` = ``{count, population_n, ceiling_items, demoted, verdict,
  ht_weighted_rate, wilson}``: ``count`` = population items where labels_sukun's
  ``harness_heard_at_site`` is ``"sukun"``; ``ceiling_items`` and ``demoted`` from the record;
  ``verdict`` is ``pass`` iff count ≤ ceiling, but ``reported`` whenever the record demotes S1;
  ``ht_weighted_rate`` = Σ weight·hit ÷ Σ weight over the population (weight = the item's first
  stratum's draw weight); ``wilson`` = ``counterfactual_eval.wilson_interval(count, population_n)``
  as a list. control and the h448 dial rows are ``{verdict: "not_applicable"}``.
* **S3** (prereg §5.3; site_outcomes engine): labels_sukun only. Rows with ``s3_slot`` and
  ``base_heard`` None; ``seen`` vs not; sukun = ``committed == "sukun"``. ``point`` = seen sukun
  rate − unseen sukun rate in POINTS, with ``lower``/``upper`` on one ``SetDraw`` over the
  confirm.1 surahs (cluster = ``surah``); ``seen_slots``, ``unseen_slots``, ``seen_rate_pts``,
  ``unseen_rate_pts``; ``margin_pts`` = 5.0; ``verdict`` = ``pass`` iff the POINT ≤ 5, ``reported``
  when the record demotes S3. control / h448 dial rows ``not_applicable``. ``sukun_slots`` files of
  two models that disagree on a slot's ``base_heard`` are a ``ValueError`` naming ``base_heard``.
* **S2** (reported): ``model`` = ``labels_sukun``; ``harness`` = ``{status: "not observable",
  value: None}`` (a correct sukun gives the harness no error to read); ``decode_level`` =
  ``{p_sukun_given_base_haraka, p_sukun_given_base_none, ratio}`` over the ``s3_slot`` rows (base
  heard a haraka vs nothing), ratio = the first over the second.
* **TAU_S_REPORTED**: ``tau_s["0.1"]`` and ``["0.9"]`` = ``{H1: {point, lower, upper}, S1: {count},
  S3: {point}, S4: {count}}`` computed exactly like the registered rows from the variant files
  (``tau_s_words``, ``panel``, ``sukun_slots``, ``takes`` at ``tau_s=0.1`` / ``tau_s=0.9``).
  H1 at τ_s is the registered H1's own ratio (strict flags, graded words, per-surah sums on one
  ``SetDraw`` over the confirm.1 surahs) of labels_sukun's ``tau_s_words`` over h448's ordinary
  strict grade rows (flag off, ``checks``). The ``tau_s_words`` rows must be exactly labels_sukun's
  strict flag-on confirm.1 gating grade words (``ValueError`` naming ``tau_s_words`` otherwise).
  Reported only: no verdict anywhere in the value, and no H1 line under ``not_reported``.
* ``verdicts[arm]`` carries S1 and S3 (``not_applicable`` for control).
"""

from __future__ import annotations

import json

import pytest

from training import counterfactual_eval
from training import verdict_readout_fixtures as fx
from training import verdict_readout_oracle as o
from training import verdict_readout_site_fixtures as sfx
from training import verdict_sites

DATA = sfx.Data()
REC = sfx.record(DATA)
PANEL = {m: {r["site_id"]: r for r in DATA.rows("panel", m)} for m in sfx.MODELS}
HEARD = {r["site_id"]: r["heard"] for r in sfx.panel_verdicts()}
DRAW = sfx.panel_draw()
WEIGHT = {i["item_id"]: DRAW["strata"][i["strata"][0]]["weight"] for i in DRAW["items"]}
UNIVERSE = sorted({item["cluster"] for item in sfx.gating_items()})


def population(panel=PANEL):
    return sorted(i for i, heard in HEARD.items() if heard in sfx.HARAKAS
                  and (panel["base"][i]["harness_dropped"] or panel["h448"][i]["harness_dropped"]))


@pytest.fixture(scope="module")
def readout(tmp_path_factory):
    return sfx.readout(tmp_path_factory.mktemp("slots"))


def test_s1_counts_harness_sukun_over_the_registered_population(readout):
    got = readout["rows"]["S1"]["value"]["candidates"]["labels_sukun"]
    pop = population()
    hits = [i for i in pop if PANEL["labels_sukun"][i]["harness_heard_at_site"] == "sukun"]
    assert len(pop) == got["population_n"] == REC["s1"]["population_n"] >= 20
    assert got["count"] == len(hits) == got["ceiling_items"] == REC["s1"]["ceiling_items"]
    assert got["demoted"] is False and got["verdict"] == "pass"
    assert got["ht_weighted_rate"] == pytest.approx(
        sum(WEIGHT[i] for i in hits) / sum(WEIGHT[i] for i in pop))
    assert got["wilson"] == pytest.approx(
        list(counterfactual_eval.wilson_interval(len(hits), len(pop))))
    assert readout["verdicts"]["labels_sukun"]["S1"] == "pass"


def test_s1_fails_one_item_over_its_ceiling(tmp_path):
    out = sfx.readout(tmp_path, knobs={"s1_extra_hits": 1})
    got = out["rows"]["S1"]["value"]["candidates"]["labels_sukun"]
    assert got["count"] == got["ceiling_items"] + 1 and got["verdict"] == "fail"
    assert out["verdicts"]["labels_sukun"]["S1"] == "fail"


def test_a_sukun_outside_the_population_never_moves_s1(tmp_path, readout):
    pop = set(population())

    def add(files):
        for row in files[verdict_sites.SiteKey("panel", "labels_sukun", "")].rows:
            if row["site_id"] not in pop:
                row["harness_heard_at_site"] = "sukun"

    out = sfx.readout(tmp_path, files_edit=add)
    assert out["rows"]["S1"]["value"] == readout["rows"]["S1"]["value"]


def test_a_demoted_s1_is_reported_and_blocks_nothing(tmp_path):
    # The record follows the data: a sparse panel has fewer than 20 items.
    out = sfx.readout(tmp_path, knobs={"panel_dense": False, "s1_extra_hits": 1})
    got = out["rows"]["S1"]["value"]["candidates"]["labels_sukun"]
    assert got["population_n"] < 20 and got["demoted"] is True
    assert got["count"] > got["ceiling_items"] == 0
    assert got["verdict"] == "reported"
    assert out["verdicts"]["labels_sukun"]["S1"] == "reported"


def test_a_population_the_freeze_did_not_count_is_refused(tmp_path):
    def other(rec):
        rec["s1"] = {"population_n": 100, "ceiling_items": 10, "demoted": False,
                     "engine": "harness"}

    with pytest.raises(ValueError, match="s1"):
        sfx.readout(tmp_path, rec_edit=other)


def test_s1_s3_and_s4_do_not_apply_to_models_without_a_sukun_class(readout):
    for row_id in ("S1", "S3", "S4"):
        value = readout["rows"][row_id]["value"]
        assert value["candidates"]["control"] == {"verdict": "not_applicable"}
        assert readout["verdicts"]["control"][row_id] == "not_applicable"
        for tau in sfx.TAUS:
            assert value["h448_dial"][str(tau)] == {"verdict": "not_applicable"}


def s3_terms(rows):
    pool = [r for r in rows if r["s3_slot"] and r["base_heard"] is None]
    seen = [r for r in pool if r["seen"]]
    unseen = [r for r in pool if not r["seen"]]
    return seen, unseen


def s3_expected(rows):
    seen, unseen = s3_terms(rows)

    def count(group, per):
        out: dict = {}
        for r in group:
            out[r["surah"]] = out.get(r["surah"], 0.0) + per(r)
        return out

    hit = lambda r: float(r["committed"] == "sukun")  # noqa: E731
    one = lambda r: 1.0  # noqa: E731
    sn, sd, un, ud = count(seen, hit), count(seen, one), count(unseen, hit), count(unseen, one)
    seen_rate, unseen_rate = sum(sn.values()) / len(seen), sum(un.values()) / len(unseen)
    reps = 100 * (o.ratio_replicates(UNIVERSE, sn, sd) - o.ratio_replicates(UNIVERSE, un, ud))
    return (100 * (seen_rate - unseen_rate), *o.bounds(reps)), (len(seen), len(unseen),
                                                                100 * seen_rate, 100 * unseen_rate)


def test_s3_is_the_seen_minus_unseen_sukun_rate_where_base_heard_nothing(readout):
    got = readout["rows"]["S3"]["value"]["candidates"]["labels_sukun"]
    (point, lower, upper), (seen, unseen, seen_rate, unseen_rate) = s3_expected(
        DATA.rows("sukun_slots", "labels_sukun"))
    assert got["point"] == pytest.approx(point, abs=1e-9)
    assert got["lower"] == pytest.approx(lower, abs=1e-9)
    assert got["upper"] == pytest.approx(upper, abs=1e-9)
    assert (got["seen_slots"], got["unseen_slots"]) == (seen, unseen)
    assert got["seen_rate_pts"] == pytest.approx(seen_rate)
    assert got["unseen_rate_pts"] == pytest.approx(unseen_rate)
    assert got["margin_pts"] == 5.0 and got["demoted"] is False
    assert got["verdict"] == "pass" and readout["verdicts"]["labels_sukun"]["S3"] == "pass"


def test_s3_fails_on_its_point_not_on_its_interval(tmp_path):
    out = sfx.readout(tmp_path, knobs={"seen_every": 2})
    got = out["rows"]["S3"]["value"]["candidates"]["labels_sukun"]
    assert got["point"] > 5.0 and got["verdict"] == "fail"
    assert out["verdicts"]["labels_sukun"]["S3"] == "fail"


def test_a_demoted_s3_is_reported(tmp_path):
    def demote(rec):
        rec["s3"] = {**rec["s3"], "unseen_slots": 51, "look_count": 27, "demoted": True}

    out = sfx.readout(tmp_path, knobs={"seen_every": 2}, rec_edit=demote)
    got = out["rows"]["S3"]["value"]["candidates"]["labels_sukun"]
    assert got["point"] > 5.0 and got["demoted"] is True and got["verdict"] == "reported"


def test_a_slot_that_base_heard_a_haraka_at_or_outside_s3_never_moves_s3(tmp_path, readout):
    rows = DATA.rows("sukun_slots", "labels_sukun")
    target = next(r for r in rows if r["base_heard"] is not None and r["s3_slot"]
                  and r["committed"] != "sukun")
    other = next(r for r in rows if not r["s3_slot"] and r["base_heard"] is None)

    def flip(files):
        for row in files[verdict_sites.SiteKey("sukun_slots", "labels_sukun", "")].rows:
            if (row["key"], row["word"]) in {(target["key"], target["word"]),
                                              (other["key"], other["word"])}:
                row["committed"] = "sukun"

    out = sfx.readout(tmp_path, files_edit=flip)
    assert out["rows"]["S3"]["value"] == readout["rows"]["S3"]["value"]
    before = readout["rows"]["S2"]["value"]["decode_level"]["p_sukun_given_base_haraka"]
    assert out["rows"]["S2"]["value"]["decode_level"]["p_sukun_given_base_haraka"] > before


def test_s2_reports_the_decode_level_value_and_says_the_harness_cannot_see_it(readout):
    row = readout["rows"]["S2"]
    assert row["status"] == "computed" and row["role"] == "reported"
    value = row["value"]
    assert value["model"] == "labels_sukun"
    assert value["harness"] == {"status": "not observable", "value": None}
    pool = [r for r in DATA.rows("sukun_slots", "labels_sukun") if r["s3_slot"]]
    heard = [r for r in pool if r["base_heard"] in sfx.HARAKAS]
    none = [r for r in pool if r["base_heard"] is None]
    given_haraka = sum(r["committed"] == "sukun" for r in heard) / len(heard)
    given_none = sum(r["committed"] == "sukun" for r in none) / len(none)
    assert value["decode_level"]["p_sukun_given_base_haraka"] == pytest.approx(given_haraka)
    assert value["decode_level"]["p_sukun_given_base_none"] == pytest.approx(given_none)
    assert value["decode_level"]["ratio"] == pytest.approx(given_haraka / given_none)
    assert "S2" not in readout["verdicts"]["control"]


def test_slot_files_that_disagree_on_what_base_heard_are_refused(tmp_path):
    def disagree(files):
        row = files[verdict_sites.SiteKey("sukun_slots", "control", "")].rows[0]
        row["base_heard"] = "kasra" if row["base_heard"] != "kasra" else None

    with pytest.raises(ValueError, match="base_heard"):
        sfx.readout(tmp_path, files_edit=disagree)


@pytest.mark.parametrize("variant", sfx.VARIANTS)
def test_tau_s_rows_repeat_the_sukun_lines_on_the_variant_decodes(readout, variant):
    got = readout["rows"]["TAU_S_REPORTED"]["value"]["tau_s"][variant.split("=")[1]]
    panel = {r["site_id"]: r for r in DATA.rows("panel", "labels_sukun", variant)}
    pop = population()
    assert got["S1"]["count"] == sum(panel[i]["harness_heard_at_site"] == "sukun" for i in pop)
    takes = DATA.rows("takes", "labels_sukun", variant)
    assert got["S4"]["count"] == sum(
        1 for r in takes if r["stratum"] == "mid_word" and r["intent"] == "correct"
        and r["harness_heard_at_site"] == "sukun")
    (point, _, _), _ = s3_expected(DATA.rows("sukun_slots", "labels_sukun", variant))
    assert got["S3"]["point"] == pytest.approx(point, abs=1e-9)
    assert "verdict" not in json.dumps(got)


H448_STRICT = o.gating(fx.make_rows(fx.CONFIRM_1, "h448", "strict", "off", "checks"))


@pytest.mark.parametrize("variant", sfx.VARIANTS)
def test_tau_s_h1_is_the_registered_flag_ratio_on_the_variants_words(readout, variant):
    words = [{"cluster": r["surah"], "graded": r["graded"], "flagged": r["flagged"]}
             for r in DATA.rows("tau_s_words", "labels_sukun", variant)]
    point, lower, upper = o.flag_ratio(o.universe_of(H448_STRICT), words, H448_STRICT)
    got = readout["rows"]["TAU_S_REPORTED"]["value"]["tau_s"][variant.split("=")[1]]["H1"]
    assert (got["point"], got["lower"], got["upper"]) == pytest.approx(
        (point, lower, upper), abs=1e-9)
    assert "verdict" not in got


def test_the_two_tau_s_h1_values_differ_and_h1_is_no_longer_withheld(readout):
    value = readout["rows"]["TAU_S_REPORTED"]["value"]
    assert value["tau_s"]["0.1"]["H1"]["point"] != value["tau_s"]["0.9"]["H1"]["point"]
    assert "H1" not in value.get("not_reported", {})


def test_tau_s_words_that_are_not_the_strict_flag_on_gating_words_are_refused(tmp_path):
    key = verdict_sites.SiteKey("tau_s_words", "labels_sukun", "tau_s=0.1")

    def lost(files):
        files[key].rows.pop()

    with pytest.raises(ValueError, match="tau_s_words"):
        sfx.readout(tmp_path, files_edit=lost)

    def renamed(files):
        files[key].rows[0]["word"] += 100

    with pytest.raises(ValueError, match="tau_s_words"):
        sfx.readout(tmp_path / "b", files_edit=renamed)


def test_tau_s_rows_differ_from_the_registered_decode_and_name_what_they_skip(readout):
    row = readout["rows"]["TAU_S_REPORTED"]
    assert row["status"] == "computed" and row["role"] == "reported"
    value = row["value"]
    assert set(value["tau_s"]) == {"0.1", "0.9"}
    assert value["tau_s"]["0.1"]["S1"] != value["tau_s"]["0.9"]["S1"]
    assert set(value["tau_s"]["0.1"]) == {"H1", "S1", "S3", "S4"}
