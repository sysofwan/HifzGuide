"""G2, X1, S4 and FINAL_WASL, read from the #341 ``takes`` site files (#348, PR 3a), written
before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
Inputs: the frozen ``deliberate_sites`` (one row per site, in file order, with ``site_id`` and
``stratum`` ``mid_word`` or ``final_wasl``) and the ``takes`` files (one row per kept take: both
intents of every site, every model). The registered mid-word sites are the first
``freeze.g2.n_mid_word`` ``mid_word`` rows of the site list (here all 100). A ``takes`` file that
does not hold exactly the kept ``correct`` and ``drop`` take of every site of the list
(including the ``final_wasl`` ones) is a ``ValueError`` naming ``takes``.

* **G2** (prereg §5.2, A4): per site, (drop take flagged) − (correct take flagged), strict, where a
  take is flagged iff ``graded and flagged`` (an UNGRADED take is NOT flagged and its site stays in:
  all registered sites count, for every model); a dial row also needs ``margin > tau`` on that
  take. The mean over the sites in POINTS, candidate − h448 (h448 undialed), one ``SetDraw`` over
  the mid-word site ids (cluster = site). ``candidates[arm]`` = ``{point, lower, upper, margin_pts,
  verdict}`` (the record's ``g2.margin_pts``; ``pass`` iff lower ≥ margin_pts); ``dial[model]
  [str(tau)]`` for h448, control, labels_sukun (with ``verdict``). ``models[model]`` =
  ``{sites, net_catch_pts, drop_catch_sites, balanced_drop_catch_sites, tashkeel_catch_sites,
  ungraded}``: the mean in points, the sites whose drop take is flagged strict / flagged in
  ``flagged_balanced`` (and graded) / flagged strict with ``tashkeel_at_site``, and ``ungraded`` =
  ``{correct, drop}`` counts of ungraded mid-word takes. ``without_rerecorded`` =
  ``{sites_excluded: [the two re-recorded sites, sorted], candidates: {arm: {point, lower, upper}}}``:
  the same difference without ``mid_word:84:5:4`` and ``mid_word:75:38:28`` (same draw, those two
  sites contribute nothing); a reported line that never feeds a verdict.
* **X1** (prereg §5.3): over the mid-word DROP takes, ``count`` = takes with ``followed_text``;
  ``candidates[arm]`` = ``{count, h448_count, k, unaligned, verdict}``: ``k`` from ``freeze.x1.k``,
  ``unaligned`` = drop takes whose ``carrier_aligned`` is false (shown beside the result), ``pass``
  iff count ≤ h448_count + k. ``models[model]`` = ``{followed_text, unaligned}``.
  ``h448_dial[str(tau)]`` is h448 compared with itself, computed by the same path (count equal to
  h448_count, ``pass``); ``invariant_across_dial`` is true.
* **S4** (prereg §5.3; r29/r15): labels_sukun only. ``count`` = mid-word CORRECT takes whose
  ``harness_heard_at_site`` is ``"sukun"`` (the decode-level ``committed`` never counts);
  ``ceiling`` = ``freeze.s4.ceiling_sites``; ``pass`` iff count ≤ ceiling. Beside it:
  ``harness_blind_sites`` (correct mid-word takes with ``harness_blind``), ``decode_level_sukun``
  (correct mid-word takes with ``committed == "sukun"``) and ``sites``. control, h448 and the
  h448 dial rows are ``{verdict: "not_applicable"}``.
* **FINAL_WASL** (reported, no verdict): per model over the ``final_wasl`` sites,
  ``{sites, drop_flagged, correct_flagged}`` (graded and flagged, strict).
* ``verdicts[arm]`` carries G2, X1 and S4 (``not_applicable`` for control).
"""

from __future__ import annotations

import pytest

from training import verdict_readout_site_fixtures as sfx
from training import verdict_readout_site_oracle as so
from training import verdict_sites

DATA = sfx.Data()
REC = sfx.record(DATA)
ROWS = {m: DATA.rows("takes", m) for m in sfx.MODELS}
MID = sorted({r["site_id"] for r in ROWS["h448"] if r["stratum"] == "mid_word"})
BY_SITE = {m: so.by_site(ROWS[m]) for m in sfx.MODELS}
MARGIN = REC["g2"]["margin_pts"]


@pytest.fixture(scope="module")
def readout(tmp_path_factory):
    return sfx.readout(tmp_path_factory.mktemp("takes"))


def close(got, expected):
    assert got["point"] == pytest.approx(expected[0], abs=1e-9)
    assert got["lower"] == pytest.approx(expected[1], abs=1e-9)
    assert got["upper"] == pytest.approx(expected[2], abs=1e-9)


def net_diff(model, tau=None, *, skip=()):
    cand = {s: v for s, v in so.site_net(BY_SITE[model], tau).items() if s not in skip}
    base = {s: v for s, v in so.site_net(BY_SITE["h448"]).items() if s not in skip}
    return so.net_difference(MID, cand, base)


@pytest.mark.parametrize("arm", sfx.ARMS)
def test_g2_is_the_net_catch_difference_over_all_registered_sites(readout, arm):
    got = readout["rows"]["G2"]["value"]["candidates"][arm]
    close(got, net_diff(arm))
    assert got["margin_pts"] == MARGIN
    assert got["verdict"] == ("pass" if got["lower"] >= MARGIN else "fail")
    assert readout["verdicts"][arm]["G2"] == got["verdict"]


def test_the_arms_split_on_g2(readout):
    assert readout["verdicts"]["control"]["G2"] == "pass"
    assert readout["verdicts"]["labels_sukun"]["G2"] == "fail"


@pytest.mark.parametrize("model", sfx.DIAL_MODELS)
@pytest.mark.parametrize("tau", sfx.TAUS)
def test_g2_dial_rows_keep_only_takes_above_tau(readout, model, tau):
    got = readout["rows"]["G2"]["value"]["dial"][model][str(tau)]
    close(got, net_diff(model, tau))
    assert got["verdict"] == ("pass" if got["lower"] >= MARGIN else "fail")


def test_g2_can_only_worsen_with_tau_and_the_dial_flips_a_verdict(readout):
    dial = readout["rows"]["G2"]["value"]["dial"]
    for model in sfx.DIAL_MODELS:
        points = [dial[model][str(tau)]["point"] for tau in sfx.TAUS]
        assert points == sorted(points, reverse=True)
    assert {dial["control"][str(tau)]["verdict"] for tau in sfx.TAUS} == {"pass", "fail"}


@pytest.mark.parametrize("model", sfx.MODELS)
def test_each_models_own_counts_are_reported(readout, model):
    got = readout["rows"]["G2"]["value"]["models"][model]
    mid = [r for r in ROWS[model] if r["stratum"] == "mid_word"]
    drops = [r for r in mid if r["intent"] == "drop"]
    net = so.site_net(BY_SITE[model])
    assert got["sites"] == len(MID) == 100
    assert got["net_catch_pts"] == pytest.approx(100 * sum(net.values()) / len(net))
    assert got["drop_catch_sites"] == sum(1 for r in drops if r["graded"] and r["flagged"])
    assert got["balanced_drop_catch_sites"] == sum(
        1 for r in drops if r["graded"] and r["flagged_balanced"])
    assert got["tashkeel_catch_sites"] == sum(
        1 for r in drops if r["graded"] and r["flagged"] and r["tashkeel_at_site"])
    assert got["ungraded"] == {
        "correct": sum(1 for r in mid if r["intent"] == "correct" and not r["graded"]),
        "drop": sum(1 for r in drops if not r["graded"])}
    assert got["ungraded"]["drop"] > 0


def test_an_ungraded_drop_take_is_not_flagged_and_its_site_stays_in(tmp_path):
    victim = next(r["site_id"] for r in ROWS["labels_sukun"]
                  if r["stratum"] == "mid_word" and r["intent"] == "drop"
                  and r["graded"] and r["flagged"])

    def abstain(files):
        for row in files[verdict_sites.SiteKey("takes", "labels_sukun", "")].rows:
            if row["site_id"] == victim and row["intent"] == "drop":
                row["graded"], row["flagged"], row["flagged_balanced"] = False, False, False

    out = sfx.readout(tmp_path, files_edit=abstain)
    edited = {s: dict(v) for s, v in BY_SITE["labels_sukun"].items()}
    edited[victim]["drop"] = {**edited[victim]["drop"], "graded": False, "flagged": False}
    cand = so.site_net(edited)
    base = so.site_net(BY_SITE["h448"])
    close(out["rows"]["G2"]["value"]["candidates"]["labels_sukun"], so.net_difference(MID, cand, base))
    assert out["rows"]["G2"]["value"]["models"]["labels_sukun"]["sites"] == 100


def test_the_two_rerecorded_sites_can_be_left_out_as_a_reported_line_only(readout):
    line = readout["rows"]["G2"]["value"]["without_rerecorded"]
    assert line["sites_excluded"] == sorted(sfx.REMADE)
    assert set(sfx.REMADE) <= set(MID)
    for arm in sfx.ARMS:
        close(line["candidates"][arm], net_diff(arm, skip=sfx.REMADE))
        assert "verdict" not in line["candidates"][arm]
    full = readout["rows"]["G2"]["value"]["candidates"]
    assert any(line["candidates"][a]["point"] != full[a]["point"] for a in sfx.ARMS)


def test_the_verdict_uses_every_registered_site_even_when_the_excluded_line_differs(tmp_path):
    def worsen(files):
        for row in files[verdict_sites.SiteKey("takes", "control", "")].rows:
            if row["site_id"] in sfx.REMADE and row["intent"] == "drop":
                row["flagged"] = False

    out = sfx.readout(tmp_path, files_edit=worsen)
    close(out["rows"]["G2"]["value"]["candidates"]["control"], _control_without_catch())


def _control_without_catch():
    edited = {s: {i: dict(r) for i, r in v.items()} for s, v in BY_SITE["control"].items()}
    for site in sfx.REMADE:
        edited[site]["drop"]["flagged"] = False
    return so.net_difference(MID, so.site_net(edited), so.site_net(BY_SITE["h448"]))


def test_final_wasl_sites_are_reported_apart_and_never_enter_g2(readout, tmp_path):
    row = readout["rows"]["FINAL_WASL"]
    assert row["status"] == "computed" and row["role"] == "reported"
    for model in sfx.MODELS:
        final = [r for r in ROWS[model] if r["stratum"] == "final_wasl"]
        assert row["value"]["models"][model] == {
            "sites": sfx.N_FINAL,
            "drop_flagged": sum(1 for r in final if r["intent"] == "drop" and r["graded"]
                                and r["flagged"]),
            "correct_flagged": sum(1 for r in final if r["intent"] == "correct" and r["graded"]
                                   and r["flagged"])}

    def flip(files):
        for model in sfx.MODELS:
            for r in files[verdict_sites.SiteKey("takes", model, "")].rows:
                if r["stratum"] == "final_wasl":
                    r["flagged"], r["followed_text"] = not r["flagged"], not r["followed_text"]

    moved = sfx.readout(tmp_path, files_edit=flip)
    for row_id in ("G2", "X1", "S4"):
        assert moved["rows"][row_id]["value"] == readout["rows"][row_id]["value"]
    assert moved["rows"]["FINAL_WASL"]["value"] != row["value"]


@pytest.mark.parametrize("arm", sfx.ARMS)
def test_x1_counts_followed_text_and_shows_the_unaligned_count_beside_it(readout, arm):
    got = readout["rows"]["X1"]["value"]["candidates"][arm]
    drops = {m: [r for r in ROWS[m] if r["stratum"] == "mid_word" and r["intent"] == "drop"]
             for m in sfx.MODELS}
    k = REC["x1"]["k"]
    assert got["k"] == k == 3
    assert got["count"] == sum(r["followed_text"] for r in drops[arm])
    assert got["h448_count"] == sum(r["followed_text"] for r in drops["h448"])
    assert got["unaligned"] == sum(1 for r in drops[arm] if not r["carrier_aligned"]) > 0
    assert got["verdict"] == ("pass" if got["count"] <= got["h448_count"] + k else "fail")
    models = readout["rows"]["X1"]["value"]["models"][arm]
    assert models == {"followed_text": got["count"], "unaligned": got["unaligned"]}
    assert readout["verdicts"][arm]["X1"] == got["verdict"]


def test_x1_fails_a_candidate_more_than_k_above_h448(tmp_path):
    def follow(files):
        for row in files[verdict_sites.SiteKey("takes", "control", "")].rows:
            if row["intent"] == "drop":
                row["followed_text"] = True

    out = sfx.readout(tmp_path, files_edit=follow)
    got = out["rows"]["X1"]["value"]["candidates"]["control"]
    assert got["count"] == 100 and got["verdict"] == "fail"
    assert out["verdicts"]["control"]["X1"] == "fail"
    assert out["verdicts"]["labels_sukun"]["X1"] == "pass"


def test_x1_h448_dial_rows_are_computed_self_comparisons(readout):
    value = readout["rows"]["X1"]["value"]
    assert value["invariant_across_dial"] is True
    for tau in sfx.TAUS:
        got = value["h448_dial"][str(tau)]
        assert got["count"] == got["h448_count"] == value["models"]["h448"]["followed_text"]
        assert got["unaligned"] == value["models"]["h448"]["unaligned"]
        assert got["verdict"] == "pass"


def test_s4_counts_the_harness_heard_sukun_and_not_the_decode(readout):
    got = readout["rows"]["S4"]["value"]["candidates"]["labels_sukun"]
    correct = [r for r in ROWS["labels_sukun"]
               if r["stratum"] == "mid_word" and r["intent"] == "correct"]
    assert got["count"] == sum(r["harness_heard_at_site"] == "sukun" for r in correct) == 5
    assert got["ceiling"] == REC["s4"]["ceiling_sites"] == 5
    assert got["verdict"] == "pass"
    assert got["decode_level_sukun"] == sum(r["committed"] == "sukun" for r in correct)
    assert got["decode_level_sukun"] > got["ceiling"]
    assert got["harness_blind_sites"] == sum(r["harness_blind"] for r in correct)
    assert got["sites"] == 100


def test_s4_fails_one_site_over_the_ceiling(tmp_path):
    out = sfx.readout(tmp_path, knobs={"s4_hits": 6})
    got = out["rows"]["S4"]["value"]["candidates"]["labels_sukun"]
    assert got["count"] == 6 and got["verdict"] == "fail"
    assert out["verdicts"]["labels_sukun"]["S4"] == "fail"


def test_s4_is_not_applicable_to_models_without_a_sukun_class(readout):
    value = readout["rows"]["S4"]["value"]
    assert value["candidates"]["control"] == {"verdict": "not_applicable"}
    assert readout["verdicts"]["control"]["S4"] == "not_applicable"
    for tau in sfx.TAUS:
        assert value["h448_dial"][str(tau)] == {"verdict": "not_applicable"}


def test_the_takes_must_cover_exactly_the_site_list(tmp_path):
    def drop_one(files):
        rows = files[verdict_sites.SiteKey("takes", "control", "")].rows
        rows.remove(next(r for r in rows if r["stratum"] == "final_wasl"))

    with pytest.raises(ValueError, match="takes"):
        sfx.readout(tmp_path, files_edit=drop_one)

    def stray(files):
        rows = files[verdict_sites.SiteKey("takes", "h448", "")].rows
        rows.append({**rows[0], "site_id": "mid_word:9:9:9"})

    with pytest.raises(ValueError, match="takes"):
        sfx.readout(tmp_path / "b", files_edit=stray)
