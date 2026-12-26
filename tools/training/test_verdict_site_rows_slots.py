"""S1, S2, S3 and TAU_S_REPORTED (#348, PR 3a), written before the code. Re-locked 2026-12-26 for
architect r30 / principal r16 and Sol's findings R1.1, R1.3, R1.4 (r30 §7 items 4, 6 and 7).

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
Inputs: the frozen ``truth_panel_draw`` (``items`` with ``item_id`` and ``strata``; ``strata``
with each stratum's HT ``weight``) and ``truth_panel_verdicts`` (``site_id``, ``heard``), the
``panel`` files (one row per panel item and model). The sukun slots are NOT a site file any more:
the readout builds them from each model's committed confirm.1 decode manifest
(``verdict_readout_world``): slots keyed ``(key, ref_index)``, the freeze's own S3 loop, ``seen``
from the frozen ``label_set_seen_ayat`` (read with ``freeze_calc.read_seen_ayat`` against the
label set manifest's digest, ``ValueError`` naming ``seen`` otherwise), the pool from BASE's
committed confirm.1 ``checks`` (aligned, committed nothing), the arm's own decode only deciding
whether it committed a sukun. labels_sukun's reported ``tau_s`` decodes are its manifest's
``checks_reported_tau_s``.

* **S1** (prereg §5.3; harness engine): population = panel items whose owner-heard mark is a
  haraka (fatha, damma, kasra) and where base's OR h448's strict grade drops the prescribed
  mark. The readout DERIVES that population from the frozen inputs (the panel draw, worklist and
  verdicts, base's start words, and the sizing rows: ``clean_tlog_freeze._panel_sites`` and the
  rule of ``freeze_calc.s1_population``) and refuses (``ValueError`` naming ``harness_dropped``)
  when base's or h448's ``panel`` files disagree with it on any item; each model's ``panel`` set
  (main and variants) must be exactly the draw's items (``ValueError`` naming ``panel``). It must
  have ``freeze.s1.population_n`` items (``ValueError`` naming ``s1`` otherwise).
  ``candidates.labels_sukun`` = ``{count, population_n, ceiling_items, demoted, verdict,
  ht_weighted_rate, wilson}``: ``count`` = population items where labels_sukun's
  ``harness_heard_at_site`` is ``"sukun"``; ``ceiling_items`` and ``demoted`` from the record;
  ``verdict`` is ``pass`` iff count ≤ ceiling, but ``reported`` whenever the record demotes S1;
  ``ht_weighted_rate`` = Σ weight·hit ÷ Σ weight over the population (weight = the item's first
  stratum's draw weight); ``wilson`` = ``counterfactual_eval.wilson_interval(count, population_n)``
  as a list. control and the h448 dial rows are ``{verdict: "not_applicable"}``.
* **S3** (prereg §5.3; site_outcomes engine): labels_sukun only. Pool = slots base committed
  nothing at; ``seen`` vs not; sukun = labels_sukun's ``committed == "sukun"``. ``point`` = seen
  sukun rate − unseen sukun rate in POINTS, with ``lower``/``upper`` on one ``SetDraw`` over the
  confirm.1 surahs (cluster = the frame's ``surah``); ``seen_slots``, ``unseen_slots``,
  ``seen_rate_pts``, ``unseen_rate_pts``; ``margin_pts`` = 5.0; ``verdict`` = ``pass`` iff the
  POINT ≤ 5 (exactly: ``test_verdict_site_findings.py`` R1.10), ``reported`` when the record
  demotes S3. control / h448 dial rows ``not_applicable``.
* **S2** (reported): ``model`` = ``labels_sukun``; ``harness`` = ``{status: "not observable",
  value: None}``; ``decode_level`` = ``{p_sukun_given_base_haraka, p_sukun_given_base_none,
  ratio}`` over the base-aligned slots (base heard a haraka vs nothing), ratio = the first over
  the second.
* **TAU_S_REPORTED**: ``tau_s["0.1"]`` and ``["0.9"]`` = ``{H1: {point, lower, upper}, S1: {count},
  S3: {point}, S4: {count}}`` computed exactly like the registered rows from the variant files
  (``tau_s_words``, ``panel``, ``takes`` at ``tau_s=0.1`` / ``tau_s=0.9``) and the manifest's
  ``checks_reported_tau_s``. H1 at τ_s is the registered H1's own ratio (strict flags, graded
  words, per-surah sums on one ``SetDraw`` over the confirm.1 surahs) of labels_sukun's
  ``tau_s_words`` over h448's ordinary strict grade rows. The ``tau_s_words`` rows must be exactly
  labels_sukun's strict flag-on confirm.1 gating (key, word) set (``ValueError`` naming
  ``tau_s_words`` otherwise); their ``graded`` and ``flagged`` are the variant's own (R1.4: a
  variant that grades a word the ordinary decode does not is legitimate). Reported only: no
  verdict anywhere in the value, and no H1 line under ``not_reported``.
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


WORLD = DATA.world


def by_surah(slots, per=lambda slot: 1.0):
    out: dict = {}
    for slot in slots:
        out[slot["surah"]] = out.get(slot["surah"], 0.0) + per(slot)
    return out


def s3_expected(world=WORLD, variant=""):
    """(point, lower, upper) and the counts of S3 by construction (``World.s3``): the sukun rate
    of seen pool slots minus the unseen rate, in points, on one draw over the confirm.1 surahs."""
    s3 = world.s3(variant)
    seen, unseen = s3["seen"], s3["unseen"]
    sn, sd = by_surah(seen["hits"]), by_surah(seen["slots"])
    un, ud = by_surah(unseen["hits"]), by_surah(unseen["slots"])
    seen_rate = len(seen["hits"]) / len(seen["slots"])
    unseen_rate = len(unseen["hits"]) / len(unseen["slots"])
    reps = 100 * (o.ratio_replicates(UNIVERSE, sn, sd) - o.ratio_replicates(UNIVERSE, un, ud))
    return (100 * (seen_rate - unseen_rate), *o.bounds(reps)), (
        len(seen["slots"]), len(unseen["slots"]), 100 * seen_rate, 100 * unseen_rate)


def test_s3_is_the_seen_minus_unseen_sukun_rate_where_base_heard_nothing(readout):
    """The slots come from the confirm.1 decode manifests, not from any site file."""
    got = readout["rows"]["S3"]["value"]["candidates"]["labels_sukun"]
    (point, lower, upper), (seen, unseen, seen_rate, unseen_rate) = s3_expected()
    assert got["point"] == pytest.approx(point, abs=1e-9)
    assert got["lower"] == pytest.approx(lower, abs=1e-9)
    assert got["upper"] == pytest.approx(upper, abs=1e-9)
    assert (got["seen_slots"], got["unseen_slots"]) == (seen, unseen)
    assert got["seen_rate_pts"] == pytest.approx(seen_rate)
    assert got["unseen_rate_pts"] == pytest.approx(unseen_rate)
    assert got["margin_pts"] == 5.0 and got["demoted"] is False
    assert got["verdict"] == "pass" and readout["verdicts"]["labels_sukun"]["S3"] == "pass"


def test_s3_fails_on_its_point_not_on_its_interval(tmp_path):
    knobs = {"world": {"seen_every": 2, "unseen_every": 9}}
    out = sfx.readout(tmp_path, knobs=knobs)
    got = out["rows"]["S3"]["value"]["candidates"]["labels_sukun"]
    assert got["point"] > 5.0 and got["verdict"] == "fail"
    assert got["point"] == pytest.approx(s3_expected(sfx.Data(knobs).world)[0][0], abs=1e-9)
    assert out["verdicts"]["labels_sukun"]["S3"] == "fail"


def test_a_demoted_s3_is_reported(tmp_path):
    def demote(rec):
        rec["s3"] = {**rec["s3"], "unseen_slots": 51, "look_count": 27, "demoted": True}

    out = sfx.readout(tmp_path, knobs={"world": {"seen_every": 2, "unseen_every": 9}},
                      rec_edit=demote)
    got = out["rows"]["S3"]["value"]["candidates"]["labels_sukun"]
    assert got["point"] > 5.0 and got["demoted"] is True and got["verdict"] == "reported"


def test_two_carriers_of_one_word_in_one_case_are_two_slots_not_a_duplicate(readout):
    """R1.1: slots are keyed (key, ref_index). A word with two mid-word carriers used to be a
    duplicate (key, word) row; the readout counts both, as the freeze's own loop does."""
    twin = {(s["key"], s["word"], s["case"]) for s in WORLD.slots
            if sum(1 for t in WORLD.slots
                   if (t["key"], t["word"], t["case"]) == (s["key"], s["word"], s["case"])) > 1}
    assert twin, "the world must hold a word with two carriers of one case"
    got = readout["rows"]["S3"]["value"]["candidates"]["labels_sukun"]
    pool = [s for s in WORLD.slots if s["base_heard"] is None]
    assert got["seen_slots"] + got["unseen_slots"] == len(pool)
    assert len({(s["key"], s["index"]) for s in WORLD.slots}) == len(WORLD.slots)


def test_the_s3_pool_is_the_bases_whatever_the_arm_decoded(tmp_path, readout):
    """R1.3: base's committed None and alignment decide who is in the pool; the arm's decode only
    decides whether it committed a sukun there."""
    other = sfx.readout(tmp_path, knobs={"world": {"seen_every": 3, "unseen_every": 2}})
    mine = readout["rows"]["S3"]["value"]["candidates"]["labels_sukun"]
    got = other["rows"]["S3"]["value"]["candidates"]["labels_sukun"]
    assert (got["seen_slots"], got["unseen_slots"]) == (mine["seen_slots"], mine["unseen_slots"])
    assert got["seen_rate_pts"] != mine["seen_rate_pts"]


def test_seen_comes_from_the_frozen_seen_ayat_list_and_a_foreign_list_is_refused(tmp_path):
    """R1.3: ``seen`` is the frozen ``label_set_seen_ayat``, never a column of an arm's file."""
    knobs = {"world": {"seen_positions": (0, 1, 2)}}
    out = sfx.readout(tmp_path / "a", knobs=knobs)
    got = out["rows"]["S3"]["value"]["candidates"]["labels_sukun"]
    (point, _, _), (seen, unseen, _, _) = s3_expected(sfx.Data(knobs).world)
    assert (got["seen_slots"], got["unseen_slots"]) == (seen, unseen)
    assert got["point"] == pytest.approx(point, abs=1e-9)

    def foreign(inputs):
        payload = json.loads(inputs["label_set_seen_ayat"])
        payload["label_set_manifest_sha256"] = "00" * 32
        inputs["label_set_seen_ayat"] = json.dumps(payload).encode("utf-8")

    with pytest.raises(ValueError, match="seen"):
        sfx.readout(tmp_path / "b", input_edit=foreign)


def test_s2_reports_the_decode_level_value_and_says_the_harness_cannot_see_it(readout):
    row = readout["rows"]["S2"]
    assert row["status"] == "computed" and row["role"] == "reported"
    value = row["value"]
    assert value["model"] == "labels_sukun"
    assert value["harness"] == {"status": "not observable", "value": None}
    heard = [s for s in WORLD.slots if s["base_heard"] in sfx.HARAKAS]
    none = [s for s in WORLD.slots if s["base_heard"] is None]
    given_haraka = sum(WORLD.committed(s, "labels_sukun") == "sukun" for s in heard) / len(heard)
    given_none = sum(WORLD.committed(s, "labels_sukun") == "sukun" for s in none) / len(none)
    assert value["decode_level"]["p_sukun_given_base_haraka"] == pytest.approx(given_haraka)
    assert value["decode_level"]["p_sukun_given_base_none"] == pytest.approx(given_none)
    assert value["decode_level"]["ratio"] == pytest.approx(given_haraka / given_none)
    assert "S2" not in readout["verdicts"]["control"]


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
    (point, _, _), _ = s3_expected(variant=variant)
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


def test_tau_s_h1_uses_the_variants_own_graded_and_flagged_even_when_it_changes_coverage(tmp_path):
    """R1.4: the word universe is invariant, whether a word is graded or flagged is not. The old
    path refused a variant that graded a word the ordinary flag-on decode did not."""
    variant = "tau_s=0.1"
    key = verdict_sites.SiteKey("tau_s_words", "labels_sukun", variant)
    ordinary = {(r["key"], r["word"]): r for r in o.gating(
        fx.make_rows(fx.CONFIRM_1, "labels_sukun", "strict", "on", "checks"))}
    changed = {}

    def widen(files):
        for row in files[key].rows:
            if not row["graded"] and (row["key"], row["word"]) in ordinary:
                row["graded"], row["flagged"] = True, True
                changed[(row["key"], row["word"])] = dict(row)
                return

    out = sfx.readout(tmp_path, files_edit=widen)
    assert changed, "the fixture must hold an ungraded word to grade"
    words = [{"cluster": r["surah"], "graded": r["graded"], "flagged": r["flagged"]}
             for r in DATA.rows("tau_s_words", "labels_sukun", variant)]
    first = next(w for w, r in zip(words, DATA.rows("tau_s_words", "labels_sukun", variant))
                 if (r["key"], r["word"]) in changed)
    first.update(graded=True, flagged=True)
    point, lower, upper = o.flag_ratio(o.universe_of(H448_STRICT), words, H448_STRICT)
    got = out["rows"]["TAU_S_REPORTED"]["value"]["tau_s"]["0.1"]["H1"]
    assert (got["point"], got["lower"], got["upper"]) == pytest.approx(
        (point, lower, upper), abs=1e-9)


@pytest.mark.parametrize("model", ["base", "h448"])
def test_a_panel_file_that_disagrees_with_the_sizing_rows_on_a_dropped_mark_is_refused(
        tmp_path, model):
    """r30 §7 item 4: the S1 population is derived from the frozen inputs, and base's and h448's
    ``harness_dropped`` must agree with it on every population item."""
    target = population()[0]

    def flip(files):
        for row in files[verdict_sites.SiteKey("panel", model, "")].rows:
            if row["site_id"] == target:
                row["harness_dropped"] = not row["harness_dropped"]

    with pytest.raises(ValueError, match="harness_dropped"):
        sfx.readout(tmp_path, files_edit=flip)


@pytest.mark.parametrize("variant", ["", "tau_s=0.1"])
def test_a_panel_file_that_is_not_the_draws_items_is_refused(tmp_path, variant):
    """r30 §7 item 6: every model's panel set (main and variants) is the frozen draw's items."""
    key = verdict_sites.SiteKey("panel", "labels_sukun", variant)

    def lost(files):
        files[key].rows.pop()

    with pytest.raises(ValueError, match="panel"):
        sfx.readout(tmp_path, files_edit=lost)

    def foreign(files):
        files[key].rows[0]["site_id"] = "p999"

    with pytest.raises(ValueError, match="panel"):
        sfx.readout(tmp_path / "b", files_edit=foreign)
