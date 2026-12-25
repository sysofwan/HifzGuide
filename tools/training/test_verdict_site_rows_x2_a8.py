"""X2, A8 and PLANTS (#348, PR 3a), written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
* **X2** (prereg §5.3; principal r15 §1): ``x2`` files hold every ambiguous-skeleton reference word
  of confirm.1 gating, the SAME ``(key, word)`` set for every model (``ValueError`` naming ``x2``
  otherwise); a word the model never ``reached`` scores wrong (``correct`` true on an unreached
  word is a ``ValueError`` naming ``reached``). Accuracy = Σcorrect ÷ all words, in points;
  ``candidates[arm]`` = ``{point, lower, upper, ceiling_pts, both_reached_diff_pts, verdict}``:
  candidate − h448 on one ``SetDraw`` over the confirm.1 surahs; ``pass`` iff ``point <=
  verdict_readout.X2_CEILING_PTS`` (the signed +1.0, read from that one named place at run time).
  ``both_reached_diff_pts`` is the same difference over the words both models reached (reported).
  ``models[m]`` = ``{words, accuracy_pts, coverage_pts, own_reached_accuracy_pts}``;
  ``context_prior_accuracy_pts`` = the text-only prior's accuracy on the same words; ``priors_sha256``
  (one value for the whole run, else a ``ValueError`` naming ``priors_sha256``); ``h448_dial[tau]`` =
  h448 against itself, computed (point 0.0, ``pass``); ``invariant_across_dial`` true.
* **A8** (amendment A8; reported, never a decision). Inputs: the frozen ``ship_a_worklist`` (site,
  ``source``, ``stratum``, ``prescribed``, ``shard``, ``audio_sha256``), ``listening_verdicts``
  (``site_id``, ``heard``) and ``ship_a_sites`` (``h448_committed``). The lists come from the
  worklist and the verdicts: shaddah sites (``mark == "shaddah"``): heard == prescribed ->
  ``shaddah_as_prescribed`` else ``shaddah_not_prescribed``; others: heard == prescribed ->
  ``mushaf_letter`` else ``letter_swap``. Each list's sorted ids' SHA-256 and its site count must be
  the record's (``ValueError`` naming ``a8``). The selector: ``source == "p35_fixture"`` -> ``p35``;
  stratum starting ``new_audit:`` and ending ``:base_partner`` -> ``base_only``; stratum starting
  ``ship_a`` with ``:h448_`` in it -> ``h448_drawn``; anything else a ``ValueError`` naming
  ``selector``. Per model and site: F = committed is not None and differs from the prescribed
  mark; A = committed equals what the owner heard. Value: ``lists[name]`` = ``{sites, models:
  {model: {F, A}}, discordant: {F|A: {control_only, labels_sukun_only}}}``; ``by_selector
  [selector][model]`` and ``shards_0_19[model]`` = ``{sites, F, A}`` (shard < 20);
  ``h448_check`` = ``{checked, mismatches}`` (sites in ``ship_a_sites`` whose h448 ``committed`` is
  compared with ``h448_committed``; ``checked`` must equal the record's ``a8.h448_check_sites``,
  else ``ValueError`` naming ``h448_check_sites``); ``unchecked_sites`` = ``{sites: [sorted ids
  with no committed h448 result], note: "h448 not checked against a committed result"}``.
  A h448 mismatch, or a ``clip_sha256`` that is not the worklist's ``audio_sha256``, makes the row
  ``not_yet_available`` with a reason naming ``h448`` / ``checksum``. A8 is in no ``verdicts``.
* **PLANTS** (reported, per model, never pooled): ``models[m]["pairs"][pair_id]`` = ``{plant:
  {flagged, margin}, decoy: {flagged, margin}, margin_delta}`` (margin_delta = plant − decoy) and
  ``models[m]["flag_moved"]`` = pairs whose plant is flagged and graded and whose decoy is not
  flagged (an ungraded side is not flagged).
"""

from __future__ import annotations

import pytest

from training import verdict_readout
from training import verdict_readout_oracle as o
from training import verdict_readout_site_fixtures as sfx
from training import verdict_sites

DATA = sfx.Data()
UNIVERSE = sorted({item["cluster"] for item in sfx.gating_items()})
X2 = {m: DATA.rows("x2", m) for m in sfx.MODELS}


@pytest.fixture(scope="module")
def readout(tmp_path_factory):
    return sfx.readout(tmp_path_factory.mktemp("x2a8"))


def by_cluster(rows, value):
    out: dict = {}
    for r in rows:
        out[r["surah"]] = out.get(r["surah"], 0.0) + value(r)
    return out


def accuracy_difference(cand, base):
    num_c, den_c = by_cluster(cand, lambda r: float(r["correct"])), by_cluster(cand, lambda r: 1.0)
    num_h, den_h = by_cluster(base, lambda r: float(r["correct"])), by_cluster(base, lambda r: 1.0)
    point = 100 * (sum(num_c.values()) / len(cand) - sum(num_h.values()) / len(base))
    reps = 100 * (o.ratio_replicates(UNIVERSE, num_c, den_c) - o.ratio_replicates(UNIVERSE, num_h, den_h))
    return (point, *o.bounds(reps))


@pytest.mark.parametrize("arm", sfx.ARMS)
def test_x2_is_the_accuracy_difference_on_every_ambiguous_word(readout, arm):
    got = readout["rows"]["X2"]["value"]["candidates"][arm]
    point, lower, upper = accuracy_difference(X2[arm], X2["h448"])
    assert (got["point"], got["lower"], got["upper"]) == pytest.approx((point, lower, upper), abs=1e-9)
    assert got["ceiling_pts"] == verdict_readout.X2_CEILING_PTS == 1.0
    assert got["verdict"] == ("pass" if point <= 1.0 else "fail")
    assert readout["verdicts"][arm]["X2"] == got["verdict"]


def test_the_arms_split_on_x2_and_the_ceiling_is_read_from_its_one_named_place(
        readout, tmp_path, monkeypatch):
    assert readout["verdicts"]["control"]["X2"] == "pass"
    assert readout["verdicts"]["labels_sukun"]["X2"] == "fail"
    monkeypatch.setattr(verdict_readout, "X2_CEILING_PTS", 100.0)
    owner_amended = sfx.readout(tmp_path)
    assert owner_amended["verdicts"]["labels_sukun"]["X2"] == "pass"
    assert owner_amended["rows"]["X2"]["value"]["candidates"]["labels_sukun"]["ceiling_pts"] == 100.0


def test_x2_reports_each_models_own_accuracy_coverage_and_the_prior(readout):
    value = readout["rows"]["X2"]["value"]
    for model in sfx.MODELS:
        rows = X2[model]
        reached = [r for r in rows if r["reached"]]
        assert value["models"][model] == pytest.approx({
            "words": len(rows),
            "accuracy_pts": 100 * sum(r["correct"] for r in rows) / len(rows),
            "coverage_pts": 100 * len(reached) / len(rows),
            "own_reached_accuracy_pts": 100 * sum(r["correct"] for r in reached) / len(reached)})
    assert value["context_prior_accuracy_pts"] == pytest.approx(
        100 * sum(r["context_prior_correct"] for r in X2["h448"]) / len(X2["h448"]))
    assert value["priors_sha256"] == sfx.PRIORS_SHA256
    for arm in sfx.ARMS:
        both = [(c, h) for c, h in zip(X2[arm], X2["h448"]) if c["reached"] and h["reached"]]
        expected = 100 * (sum(c["correct"] for c, _ in both) / len(both)
                          - sum(h["correct"] for _, h in both) / len(both))
        assert value["candidates"][arm]["both_reached_diff_pts"] == pytest.approx(expected)


def test_a_word_a_model_never_reached_scores_wrong_even_when_it_is_the_only_miss(tmp_path):
    victim = next(r for r in X2["control"] if r["reached"] and r["correct"])

    def abstain(files):
        for row in files[verdict_sites.SiteKey("x2", "control", "")].rows:
            if (row["key"], row["word"]) == (victim["key"], victim["word"]):
                row["reached"], row["correct"] = False, False

    out = sfx.readout(tmp_path, files_edit=abstain)
    edited = [dict(r, reached=False, correct=False) if (r["key"], r["word"]) == (
        victim["key"], victim["word"]) else r for r in X2["control"]]
    got = out["rows"]["X2"]["value"]["candidates"]["control"]
    assert got["point"] == pytest.approx(accuracy_difference(edited, X2["h448"])[0])
    assert out["rows"]["X2"]["value"]["models"]["control"]["words"] == len(X2["control"])


def test_x2_h448_dial_rows_are_computed_self_comparisons(readout):
    value = readout["rows"]["X2"]["value"]
    assert value["invariant_across_dial"] is True
    for tau in sfx.TAUS:
        got = value["h448_dial"][str(tau)]
        assert got["point"] == got["lower"] == got["upper"] == 0.0
        assert got["verdict"] == "pass"


def test_x2_refuses_inconsistent_inputs(tmp_path):
    key = verdict_sites.SiteKey("x2", "control", "")

    def lost(files):
        files[key].rows.pop()

    with pytest.raises(ValueError, match="x2"):
        sfx.readout(tmp_path, files_edit=lost)

    def impossible(files):
        row = next(r for r in files[key].rows if not r["reached"])
        row["correct"] = True

    with pytest.raises(ValueError, match="reached"):
        sfx.readout(tmp_path / "b", files_edit=impossible)

    def other_priors(files):
        files[key].rows[0]["priors_sha256"] = "6" * 64

    with pytest.raises(ValueError, match="priors_sha256"):
        sfx.readout(tmp_path / "c", files_edit=other_priors)


# --- A8 -------------------------------------------------------------------------------------

WORK = {r["site_id"]: r for r in sfx.a8_worklist()}
HEARD = {r["site_id"]: r["heard"] for r in sfx.a8_verdicts()}
SHIP = {m: {r["site_id"]: r for r in DATA.rows("ship_a", m)} for m in sfx.MODELS}


def outcome(model, site):
    committed = SHIP[model][site]["committed"]
    return (committed is not None and committed != WORK[site]["prescribed"],
            committed is not None and committed == HEARD[site])


def selector(site):
    row = WORK[site]
    if row["source"] == "p35_fixture":
        return "p35"
    return "base_only" if row["stratum"].endswith(":base_partner") else "h448_drawn"


def tally(sites, model):
    return {"sites": len(sites), "F": sum(outcome(model, s)[0] for s in sites),
            "A": sum(outcome(model, s)[1] for s in sites)}


def test_a8_counts_f_and_a_per_list_and_model(readout):
    row = readout["rows"]["A8"]
    assert row["status"] == "computed" and row["role"] == "reported"
    for name, ids in sfx.A8_LISTS.items():
        sites = [sfx.a8_site_id(i) for i in ids]
        got = row["value"]["lists"][name]
        assert got["sites"] == len(sites)
        for model in sfx.MODELS:
            assert got["models"][model] == {"F": tally(sites, model)["F"],
                                            "A": tally(sites, model)["A"]}
        for index, label in enumerate(("F", "A")):
            control = {s for s in sites if outcome("control", s)[index]}
            labels = {s for s in sites if outcome("labels_sukun", s)[index]}
            assert got["discordant"][label] == {"control_only": len(control - labels),
                                                "labels_sukun_only": len(labels - control)}


def test_a8_shows_the_counts_by_selector_and_apart_for_shards_0_to_19(readout):
    value = readout["rows"]["A8"]["value"]
    every = list(WORK)
    for name in ("h448_drawn", "base_only", "p35"):
        sites = [s for s in every if selector(s) == name]
        assert sites
        for model in sfx.MODELS:
            assert value["by_selector"][name][model] == tally(sites, model)
    early = [s for s in every if WORK[s]["shard"] < 20]
    assert 0 < len(early) < len(every)
    for model in sfx.MODELS:
        assert value["shards_0_19"][model] == tally(early, model)


def test_a8_checks_h448_on_the_committed_sites_and_sets_the_rest_apart(readout):
    value = readout["rows"]["A8"]["value"]
    assert value["h448_check"] == {"checked": 16, "mismatches": 0}
    assert value["unchecked_sites"] == {
        "sites": sorted(sfx.a8_site_id(i) for i in sfx.P35 + sfx.BASE_ONLY),
        "note": "h448 not checked against a committed result"}


def test_a8_feeds_no_decision(readout):
    for arm in sfx.ARMS:
        assert "A8" not in readout["verdicts"][arm]


def test_a_h448_decode_that_does_not_reproduce_its_committed_result_withholds_the_line(tmp_path):
    def differ(files):
        row = files[verdict_sites.SiteKey("ship_a", "h448", "")].rows[0]
        row["committed"] = "x" if row["committed"] != "x" else "y"

    out = sfx.readout(tmp_path, files_edit=differ)
    row = out["rows"]["A8"]
    assert row["status"] == "not_yet_available" and "h448" in row["reason"]
    assert out["rows"]["G1"]["status"] == "computed"


def test_a_clip_that_cannot_be_restaged_with_its_committed_checksum_withholds_the_line(tmp_path):
    def restaged(files):
        files[verdict_sites.SiteKey("ship_a", "control", "")].rows[0]["clip_sha256"] = "0" * 64

    out = sfx.readout(tmp_path, files_edit=restaged)
    row = out["rows"]["A8"]
    assert row["status"] == "not_yet_available" and "checksum" in row["reason"]


def test_a_site_with_no_selector_is_refused(tmp_path):
    def strange(inputs):
        rows = inputs["ship_a_worklist"].decode().splitlines()
        rows[5] = rows[5].replace("ship_a:h448_partner", "mystery:stratum")
        inputs["ship_a_worklist"] = ("\n".join(rows) + "\n").encode()

    with pytest.raises(ValueError, match="selector"):
        sfx.readout(tmp_path, input_edit=strange)


def test_lists_that_are_not_the_freezes_are_refused(tmp_path):
    def regroup(inputs):
        inputs["listening_verdicts"] = inputs["listening_verdicts"].replace(
            '"heard": "ط"'.encode(), '"heard": "ق"'.encode(), 1)

    with pytest.raises(ValueError, match="a8"):
        sfx.readout(tmp_path, input_edit=regroup)


def test_a_check_population_that_is_not_the_freezes_is_refused(tmp_path):
    def fewer(inputs):
        inputs["ship_a_sites"] = b"\n".join(inputs["ship_a_sites"].split(b"\n")[1:])

    with pytest.raises(ValueError, match="h448_check_sites"):
        sfx.readout(tmp_path, input_edit=fewer)


def test_a_missing_ship_a_site_is_refused(tmp_path):
    def lost(files):
        files[verdict_sites.SiteKey("ship_a", "base", "")].rows.pop()

    with pytest.raises(ValueError, match="ship_a"):
        sfx.readout(tmp_path, files_edit=lost)


# --- PLANTS ---------------------------------------------------------------------------------


def test_plants_report_each_pair_per_model_without_pooling(readout):
    row = readout["rows"]["PLANTS"]
    assert row["status"] == "computed" and row["role"] == "reported"
    for model in sfx.MODELS:
        pairs = {}
        for r in DATA.rows("plants", model):
            pairs.setdefault(r["pair_id"], {})[r["role"]] = r
        moved = 0
        for pair_id, sides in pairs.items():
            plant, decoy = sides["plant"], sides["decoy"]
            assert row["value"]["models"][model]["pairs"][pair_id] == {
                "plant": {"flagged": plant["graded"] and plant["flagged"], "margin": plant["margin"]},
                "decoy": {"flagged": decoy["graded"] and decoy["flagged"], "margin": decoy["margin"]},
                "margin_delta": plant["margin"] - decoy["margin"]}
            moved += (plant["graded"] and plant["flagged"]
                      and not (decoy["graded"] and decoy["flagged"]))
        assert row["value"]["models"][model]["flag_moved"] == moved
    assert len(row["value"]["models"]["h448"]["pairs"]) == 7
