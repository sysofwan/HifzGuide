"""X2, A8 and PLANTS (#348, PR 3a), written before the code. X2 re-locked 2026-12-26 for
architect r30 / principal r16 and Sol's findings R1.2 and R1.11.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
* **X2** (prereg §5.3; principal r15 §1; OWNER 2026-12-25: the comparator is BASE, not h448). There
  is NO ``x2`` site file: the readout scores every model's committed confirm.1 decode manifest with
  ``x2_sizing``'s own code (``quran_window_reference`` + ``reference_sites`` over the frame's
  items, ``minimal_pairs.decoded_words`` over ``decoding.committed_text``), on the registered
  universe: every vowel-bearing word of a gating item whose skeleton is in the ambiguity set of
  the committed text prior ``tools/training/x2/text_prior.json.gz`` (R1.2: the universe is that
  set, never "what the files share"). A word a model's decode never reached scores wrong. The
  artifact's ``rows_sha256`` must equal the frozen ``x2_text_prior_references`` stub's
  (``ValueError`` naming ``rows_sha256``) and ``quran-transcript`` must be 0.5.2 (``ValueError``
  naming ``quran-transcript``). labels_sukun is scored on ``checks_sukun_stripped``; its
  ``checks`` value is reported beside it. Accuracy = Σcorrect ÷ all words, in points. The decision
  is candidate − BASE: ``verdict_readout.X2_COMPARATOR`` (``"base"``) and
  ``verdict_readout.X2_CEILING_PTS`` (``1.0``) are the one named place for the comparator and the
  signed ceiling, read at run time.
  ``candidates[arm]`` = ``{comparator, point, lower, upper, ceiling_pts, both_reached_diff_pts,
  verdict, vs_base, vs_h448}``: the first six are candidate − comparator on one ``SetDraw`` over
  the confirm.1 surahs (``both_reached_diff_pts`` over the words both reached, reported), ``pass``
  iff ``point <= ceiling`` (exactly, R1.10); ``vs_base`` and ``vs_h448`` are each ``{point, lower,
  upper, both_reached_diff_pts}`` and carry NO verdict (the candidate − h448 difference is
  reported only). ``models[m]`` = ``{words, accuracy_pts, coverage_pts, own_reached_accuracy_pts,
  both_reached}``; ``context_prior_accuracy_pts``; ``priors_rows_sha256`` (the artifact's
  ``rows_sha256``; ``priors_sha256`` is the artifact's bytes, Sol r2 R2.3); ``h448_dial[tau]`` = h448 against the comparator, computed (``{point, lower,
  upper, ceiling_pts, verdict}``, never hardcoded: base as comparator gives h448 its own
  difference, h448 as comparator gives 0.0); ``invariant_across_dial`` true.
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

import importlib.metadata
import json

import pytest

from training import verdict_readout
from training import verdict_readout_oracle as o
from training import verdict_readout_site_fixtures as sfx
from training import verdict_readout_world as world
from training import verdict_sites
from training import x2_text_prior

DATA = sfx.Data()
WORLD = DATA.world
UNIVERSE = sorted({item["cluster"] for item in sfx.gating_items()})
ARTIFACT = x2_text_prior.read_artifact()
PRIORS = x2_text_prior.priors(ARTIFACT)
H448_HIGH = {"world": {"x2_correct": world.X2_H448_ABOVE_BASE}}
BASE_HIGH = {"world": {"x2_correct": world.X2_BASE_ABOVE_H448}}


def x2_rows(world_=WORLD, model="base", stream="checks"):
    """What the real scorer sees, by construction: one row per ambiguous word of the frame."""
    right = world_.correct_words(model, stream) - ({world_.knobs["cut"]} if world_.knobs["cut"]
                                                   else set())
    return [{"surah": int(key.split(":")[1]), "key": key, "word": word,
             "correct": (key, word) in right, "reached": world_.reached((key, word))}
            for key, word in world_.words]


def scored(world_=WORLD):
    """The streams X2 scores: labels_sukun's is the stripped one."""
    return {m: x2_rows(world_, m, "checks_sukun_stripped" if m == "labels_sukun" else "checks")
            for m in sfx.MODELS}


@pytest.fixture(scope="module")
def readout(tmp_path_factory):
    return sfx.readout(tmp_path_factory.mktemp("x2a8"))


@pytest.fixture(scope="module")
def readout_h448_high(tmp_path_factory):
    return sfx.readout(tmp_path_factory.mktemp("x2high"), knobs=H448_HIGH)


def by_cluster(rows, value):
    out: dict = {}
    for r in rows:
        out[r["surah"]] = out.get(r["surah"], 0.0) + value(r)
    return out


def accuracy_difference(cand, ref):
    num_c, den_c = by_cluster(cand, lambda r: float(r["correct"])), by_cluster(cand, lambda r: 1.0)
    num_h, den_h = by_cluster(ref, lambda r: float(r["correct"])), by_cluster(ref, lambda r: 1.0)
    point = 100 * (sum(num_c.values()) / len(cand) - sum(num_h.values()) / len(ref))
    reps = 100 * (o.ratio_replicates(UNIVERSE, num_c, den_c) - o.ratio_replicates(UNIVERSE, num_h, den_h))
    return (point, *o.bounds(reps))


def both_reached_difference(cand, ref):
    both = [(c, h) for c, h in zip(cand, ref) if c["reached"] and h["reached"]]
    return 100 * (sum(c["correct"] for c, _ in both) / len(both)
                  - sum(h["correct"] for _, h in both) / len(both))


def leaves(node):
    if isinstance(node, dict):
        return [leaf for value in node.values() for leaf in leaves(value)]
    return [node]


def x2_value(out):
    return out["rows"]["X2"]["value"]


def interval(got):
    return (got["point"], got["lower"], got["upper"])


SCORED = scored()


def test_the_registered_universe_is_the_texts_ambiguous_words_and_the_models_differ():
    sites = WORLD.x2_sites()
    assert len(sites) == len(WORLD.words) == world.X2_WORDS
    assert all(site.skeleton in PRIORS.ambiguous_skeletons for site in sites.values())
    assert len({sum(r["correct"] for r in rows) for rows in SCORED.values()}) == 3


@pytest.mark.parametrize("arm", sfx.ARMS)
def test_x2_is_the_candidate_minus_base_accuracy_on_every_ambiguous_word(readout, arm):
    got = x2_value(readout)["candidates"][arm]
    expected = accuracy_difference(SCORED[arm], SCORED["base"])
    assert interval(got) == pytest.approx(expected, abs=1e-9)
    assert interval(got["vs_base"]) == pytest.approx(expected, abs=1e-9)
    assert got["comparator"] == verdict_readout.X2_COMPARATOR == "base"
    assert got["ceiling_pts"] == verdict_readout.X2_CEILING_PTS == 1.0
    assert got["both_reached_diff_pts"] == pytest.approx(
        both_reached_difference(SCORED[arm], SCORED["base"]))
    assert got["verdict"] == ("pass" if expected[0] <= 1.0 else "fail")
    assert readout["verdicts"][arm]["X2"] == got["verdict"]


def test_labels_sukun_is_scored_on_its_stripped_stream_and_the_checks_value_sits_beside_it(
        readout):
    """r30 §3 (r16 §2.3): a sukun the model commits is an extra mark in the vowel span the scorer
    reads, so X2 reads ``checks_sukun_stripped``; the ``checks`` accuracy is reported too."""
    value = x2_value(readout)
    stripped = 100 * sum(r["correct"] for r in SCORED["labels_sukun"]) / world.X2_WORDS
    checks = 100 * sum(r["correct"] for r in x2_rows(WORLD, "labels_sukun", "checks")
                       ) / world.X2_WORDS
    assert value["models"]["labels_sukun"]["accuracy_pts"] == pytest.approx(stripped)
    assert stripped != checks
    assert readout["verdicts"]["labels_sukun"]["X2"] == "fail"  # +4 pts on the stripped stream
    assert checks in leaves(value["models"]["labels_sukun"])


@pytest.mark.parametrize("arm", sfx.ARMS)
def test_the_h448_difference_is_reported_beside_the_verdict_and_decides_nothing(readout, arm):
    got = x2_value(readout)["candidates"][arm]["vs_h448"]
    assert interval(got) == pytest.approx(accuracy_difference(SCORED[arm], SCORED["h448"]), abs=1e-9)
    assert got["both_reached_diff_pts"] == pytest.approx(
        both_reached_difference(SCORED[arm], SCORED["h448"]))
    assert "verdict" not in got
    assert "ceiling_pts" not in got


def test_the_two_comparators_give_opposite_verdicts_and_only_base_decides(
        readout, readout_h448_high):
    # base more accurate than h448: control is level with base (pass) yet 10 pts over h448.
    control = x2_value(readout)["candidates"]["control"]
    assert control["verdict"] == "pass" and control["vs_h448"]["point"] > 1.0
    assert readout["verdicts"]["control"]["X2"] == "pass"
    # h448 more accurate than base: control is 5 pts over base (fail) yet under h448.
    control = x2_value(readout_h448_high)["candidates"]["control"]
    assert control["verdict"] == "fail" and control["vs_h448"]["point"] <= 1.0
    assert readout_h448_high["verdicts"]["control"]["X2"] == "fail"
    assert readout["verdicts"]["labels_sukun"]["X2"] == "fail"


def test_the_comparator_and_the_ceiling_are_each_read_from_their_one_named_place(
        readout, tmp_path, monkeypatch):
    assert readout["verdicts"]["control"]["X2"] == "pass"
    assert readout["verdicts"]["labels_sukun"]["X2"] == "fail"
    monkeypatch.setattr(verdict_readout, "X2_CEILING_PTS", 100.0)
    owner_amended = sfx.readout(tmp_path / "ceiling")
    assert owner_amended["verdicts"]["labels_sukun"]["X2"] == "pass"
    assert x2_value(owner_amended)["candidates"]["labels_sukun"]["ceiling_pts"] == 100.0
    monkeypatch.setattr(verdict_readout, "X2_CEILING_PTS", 1.0)
    monkeypatch.setattr(verdict_readout, "X2_COMPARATOR", "h448")
    old_comparator = sfx.readout(tmp_path / "comparator")
    value = x2_value(old_comparator)
    assert value["candidates"]["control"]["comparator"] == "h448"
    assert interval(value["candidates"]["control"]) == pytest.approx(
        accuracy_difference(SCORED["control"], SCORED["h448"]), abs=1e-9)
    assert old_comparator["verdicts"]["control"]["X2"] == "fail"
    assert interval(value["h448_dial"]["2"]) == (0.0, 0.0, 0.0)


def test_x2_reports_each_models_own_accuracy_coverage_and_the_prior(readout):
    value = x2_value(readout)
    for model in sfx.MODELS:
        rows = SCORED[model]
        reached = [r for r in rows if r["reached"]]
        got = dict(value["models"][model])
        keys = {"words", "accuracy_pts", "coverage_pts", "own_reached_accuracy_pts",
                "both_reached"}  # both_reached: pinned by test_verdict_site_untidy_inputs
        expected = {
            "words": len(rows),
            "accuracy_pts": 100 * sum(r["correct"] for r in rows) / len(rows),
            "coverage_pts": 100 * len(reached) / len(rows),
            "own_reached_accuracy_pts": 100 * sum(r["correct"] for r in reached) / len(reached)}
        if model == "labels_sukun":  # r7: its `checks` accuracy sits beside the stripped one
            keys.add("accuracy_checks_stream")
            checks = x2_rows(WORLD, model, "checks")
            expected["accuracy_checks_stream"] = (
                100 * sum(r["correct"] for r in checks) / len(checks))
        assert set(got) == keys
        got.pop("both_reached")
        assert got == pytest.approx(expected)
    sites = WORLD.x2_sites()
    assert value["context_prior_accuracy_pts"] == pytest.approx(100 * sum(
        PRIORS.guess_context(site) == site.reference_vowels for site in sites.values())
        / len(sites))
    assert value["priors_rows_sha256"] == ARTIFACT["rows_sha256"]  # Sol r2 R2.3: the rows digest


def test_a_word_every_decode_skips_stays_in_every_denominator_and_scores_wrong(tmp_path):
    """R1.2: the universe is the registered ambiguous-word set, not the words the files share.
    Cutting the first ambiguous word from all four decodes leaves 100 words, each model one word
    less accurate, and coverage at 99%."""
    knobs = {"world": {"cut": WORLD.words[0]}}
    out = x2_value(sfx.readout(tmp_path, knobs=knobs))
    cut = sfx.Data(knobs).world
    rows = scored(cut)
    for model in sfx.MODELS:
        got = out["models"][model]
        assert got["words"] == world.X2_WORDS
        assert got["coverage_pts"] == pytest.approx(99.0)
        assert got["accuracy_pts"] == pytest.approx(
            100 * sum(r["correct"] for r in rows[model]) / world.X2_WORDS)
    assert interval(out["candidates"]["control"]) == pytest.approx(
        accuracy_difference(rows["control"], rows["base"]), abs=1e-9)


def test_x2_h448_dial_rows_are_h448_against_base_computed_never_hardcoded(
        readout, readout_h448_high):
    for out, knobs, verdict in ((readout, {}, "pass"), (readout_h448_high, H448_HIGH, "fail")):
        value = x2_value(out)
        rows = scored(sfx.Data(knobs).world)
        assert value["invariant_across_dial"] is True
        expected = accuracy_difference(rows["h448"], rows["base"])
        for tau in sfx.TAUS:
            got = value["h448_dial"][str(tau)]
            assert interval(got) == pytest.approx(expected, abs=1e-9)
            assert got["ceiling_pts"] == 1.0
            assert got["verdict"] == verdict


def test_a_priors_artifact_that_is_not_the_frozen_ones_is_refused(tmp_path):
    """R1.2: the committed text prior is bound to the frozen ``x2_text_prior_references`` stub."""
    def other(inputs):
        stub = json.loads(inputs["x2_text_prior_references"])
        stub["rows_sha256"] = "6" * 64
        inputs["x2_text_prior_references"] = json.dumps(stub, sort_keys=True).encode("utf-8")

    with pytest.raises(ValueError, match="rows_sha256"):
        sfx.readout(tmp_path, input_edit=other)


def test_a_phonetizer_other_than_the_frozen_one_is_refused(tmp_path, monkeypatch):
    real = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, "version",
                        lambda name: "0.5.3" if name == "quran-transcript" else real(name))
    with pytest.raises(ValueError, match="quran-transcript"):
        sfx.readout(tmp_path)


def test_a_manifest_missing_a_gating_item_of_the_frame_is_refused_by_x2_too(tmp_path):
    def drop(manifests):
        manifests["control"]["items"].pop(0)

    with pytest.raises(ValueError, match="frame"):
        sfx.readout(tmp_path, manifest_edit=drop)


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
