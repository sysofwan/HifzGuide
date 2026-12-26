"""Every population the verdict readout takes without a model, derived from the REAL committed
inputs the freeze record names and matched to the record (#348, PR 3a), written before the fix.

Locked: later turns may add tests but never weaken or rewrite these.

Selfcheck r1 found the readout raising on the committed inputs (A8's lists, its 443 check sites, its
breakdowns, the #341 site list) because the synthetic fixtures were tidier than the real files. These
tests close that gap. They read only base/h448 inputs: ``verdict_readout_real_inputs.load_input``
refuses the confirm.1 manifest and every arm file, so a readout that needed one fails loudly.

* The first group derives each population with the signed procedures (``freeze_a8``,
  ``freeze_calc``, the freeze generator's own panel reader) and matches it to the record's counts
  and digests. They read no readout code: they say what the readout must reproduce.
* The second group runs ``verdict_site_rows.compute`` with the REAL record and the REAL frozen
  inputs, over synthetic site files that hold exactly the populations above, and asks the readout
  for the same numbers. ``compute`` raises (a ``ValueError``) where the readout cannot read the
  real inputs; each test fails with that error until it can.
* The seen-ayat / S3 look count is a slow re-derivation of a frozen result (it decodes nothing but
  re-grades the committed base look decode), so it is in the slow tier.
"""

from __future__ import annotations

import json

import pytest

from training import freeze_calc
from training import verdict_readout_real_inputs as real

RECORD = real.RECORD
A8_LISTS = tuple(RECORD["a8"]["lists"])


# --- the populations, from the committed files ------------------------------------------------


@pytest.fixture(scope="module")
def a8():
    return real.a8_kept()


def test_a8_kept_sites_and_lists_are_the_records(a8):
    kept, members = a8
    for name in A8_LISTS:
        ids = [row["site_id"] for row in members[name]]
        assert len(ids) == RECORD["a8"]["lists"][name]["sites"], name
        assert real.freeze_a8.a8_digest(ids) == RECORD["a8"]["lists"][name]["sha256"], name
        assert len({row["audio_filename"] for row in members[name]}) == (
            RECORD["a8"]["lists"][name]["clips"]), name
    assert len(kept) == sum(entry["sites"] for entry in RECORD["a8"]["lists"].values())


def test_the_h448_check_sites_are_the_kept_sites_with_a_committed_h448_result(a8):
    kept, _ = a8
    committed = {row["site_id"]: row["h448_committed"] for row in real.jsonl("ship_a_sites")}
    checked = [row for row in kept if committed.get(row["site_id"]) is not None]
    assert len(checked) == RECORD["a8"]["h448_check_sites"]
    assert len(real.jsonl("ship_a_sites")) > len(kept)  # the file holds far more than the lists
    assert len(real.jsonl("ship_a_worklist")) > len(kept)  # and so does the worklist


def test_the_registered_take_sites_are_the_first_n_mid_word_and_every_final_wasl_site():
    registered = real.registered_take_sites()
    mid = [row for row in registered if row["stratum"] == "mid_word"]
    final = [row for row in registered if row["stratum"] == "final_wasl"]
    listed = real.jsonl("deliberate_sites")
    assert len(mid) == RECORD["g2"]["n_mid_word"] == RECORD["s4"]["n"]
    assert len([row for row in listed if row["stratum"] == "mid_word"]) > len(mid)
    assert [row["site_id"] for row in mid] == [
        row["site_id"] for row in listed if row["stratum"] == "mid_word"][:len(mid)]
    assert len(final) == len([row for row in listed if row["stratum"] == "final_wasl"])
    log = freeze_calc.kept_take_intents(freeze_calc.read_take_log(real.path_of(
        "deliberate_take_log")))
    whole = {site for site, intents in log.items() if {"correct", "drop"} <= intents}
    assert {row["site_id"] for row in registered} == whole


def test_the_s1_panel_population_is_the_records():
    draw, heard, dropped = real.panel_inputs()
    harakas = ("fatha", "damma", "kasra")
    population = [item["item_id"] for item in draw["items"]
                  if heard.get(item["item_id"]) in harakas
                  and (dropped["base"][item["item_id"]] or dropped["h448"][item["item_id"]])]
    assert len(population) == RECORD["s1"]["population_n"]
    assert RECORD["s1"]["ceiling_items"] == (RECORD["s1"]["population_n"] * 10) // 100
    assert any(item.get("prescribed") is None for item in draw["items"])  # the word items


def test_the_g1_key_and_verdicts_join_to_the_records_mistake_count():
    key = real.jsonl("look_mistake_key")
    verdicts = {row["id"]: row["verdict"] for row in real.jsonl("look_mistake_verdicts")}
    assert set(verdicts) <= {row["id"] for row in key}
    cells = {f"base_flagged:{cell}" for cell in RECORD["g1"]["cells"]}
    mistakes = [row for row in key if row["stratum"] in cells and verdicts.get(row["id"]) == "mistake"]
    assert len(mistakes) == RECORD["g1"]["n"]
    assert {"unclear", "different text"} <= set(verdicts.values())  # not just correct / mistake


def test_the_admitted_plant_pairs_are_seven_pairs_of_the_committed_plant_file():
    pairs = real.admitted_plant_pairs()
    rows = real.jsonl("plant_pairs")
    assert len(pairs) == 7
    assert set(pairs) <= {row["pair_id"] for row in rows}
    assert {row["role"] for row in rows} == {"edit", "decoy"}  # the file's own role names


@pytest.mark.slow
def test_the_seen_ayat_and_the_base_look_decode_give_the_records_s3_look_count():
    """Re-derives the freeze's S3 look count: the committed seen-ayat list against the base look
    decode's prescribed sukun slots (no model runs; it grades the committed decode again)."""
    import gzip as gz

    from tadabur import substitution_sizing
    from training import clean_tlog_freeze
    from training import decoding
    from training import muraja_policy

    dial = json.loads(gz.decompress(real.load_input("dial_manifest_base_look")))
    text = muraja_policy.MurajaText(real.path_of("quran_db"))
    graded: dict[str, set[int]] = {}
    for row in substitution_sizing.read_words(real.path_of("substitution_sizing_words")):
        if row.get("model") == "base" and row.get("scoring") == "strict" and row.get("graded"):
            graded.setdefault(row["key"], set()).add(row["word"])
    seen = freeze_calc.read_seen_ayat(
        real.path_of("label_set_seen_ayat"),
        label_set_manifest_sha256=RECORD["inputs"]["label_set_manifest"]["sha256"])
    slots = []
    for item in dial["items"]:
        if not item.get("gating"):
            continue
        words = graded.get(item["key"], set())
        surah, ayah = int(item["surah"]), int(item["ayah"])
        slots.extend(freeze_calc.s3_slots(
            item, decoding.committed_text(item["checks"]), text.phonemes(surah, ayah),
            graded_words=words,
            waqf_words=clean_tlog_freeze._waqf_words(text, surah, ayah, words)))
    assert freeze_calc.s3_unseen_count(slots, seen) == RECORD["s3"]["look_count"]


# --- the readout, on the real inputs ----------------------------------------------------------


@pytest.fixture(scope="module")
def computed():
    try:
        return real.compute()
    except Exception as error:  # noqa: BLE001 - re-raised by each test that reads it
        return error


def read(computed):
    if isinstance(computed, Exception):
        raise computed
    return computed


NEEDS_CONFIRM_1 = ("S2", "S3", "X2", "TAU_S_REPORTED")


def test_the_readout_computes_every_site_row_it_can_on_the_committed_inputs(computed):
    """The confirm.1 decode manifests do not exist yet (nobody opens them): the four rows built
    from them are named unavailable with the reason; everything else is computed."""
    values, unavailable = read(computed)
    assert set(unavailable) == set(NEEDS_CONFIRM_1)
    assert all("confirm.1" in reason for reason in unavailable.values())
    assert {"G1", "G2", "X1", "S1", "S4", "A8", "FINAL_WASL", "NONE_STRATUM",
            "TASHKEEL_CELL", "PLANTS", "PER_MARK"} <= set(values)
    assert not set(NEEDS_CONFIRM_1) & set(values)


def test_base_and_h448_must_agree_with_the_sizing_rows_on_the_real_s1_population(computed):
    """r30 §7 item 4, on the committed panel: flipping ``harness_dropped`` of a population item in
    base's panel file is refused, naming it."""
    read(computed)
    draw, heard, dropped = real.panel_inputs()
    population = sorted(i for i, flag in dropped["base"].items()
                        if flag and heard.get(i) in ("fatha", "damma", "kasra"))
    assert population
    sites = real.site_files()
    key = real.verdict_sites.SiteKey("panel", "base", "")
    rows = [dict(row, harness_dropped=(not row["harness_dropped"])
                 if row["site_id"] == population[0] else row["harness_dropped"])
            for row in sites.rows(key)]
    forged = real.verdict_sites.Sites(
        {**sites._rows, key: tuple(rows)}, sites._manifests)
    with pytest.raises(ValueError, match="harness_dropped"):
        real.compute(sites=forged)


def test_a8_on_the_committed_inputs_has_the_records_lists_and_check_sites(computed, a8):
    kept, members = a8
    value = read(computed)[0]["A8"]
    for name in A8_LISTS:
        assert value["lists"][name]["sites"] == RECORD["a8"]["lists"][name]["sites"], name
    assert value["h448_check"] == {"checked": RECORD["a8"]["h448_check_sites"], "mismatches": 0}
    assert len(value["unchecked_sites"]["sites"]) == (
        len(kept) - RECORD["a8"]["h448_check_sites"])


def test_a8_breakdowns_on_the_committed_inputs_tally_the_kept_sites_once(computed, a8):
    kept, _ = a8
    value = read(computed)[0]["A8"]
    early = sum(1 for row in kept if row["shard"] < 20)
    for model in ("base", "h448", "control", "labels_sukun"):
        assert sum(value["by_selector"][selector][model]["sites"]
                   for selector in value["by_selector"]) == len(kept), model
        assert value["shards_0_19"][model]["sites"] == early, model


def test_the_takes_rows_on_the_committed_inputs_cover_the_registered_sites(computed):
    values = read(computed)[0]
    registered = real.registered_take_sites()
    mid = sum(1 for row in registered if row["stratum"] == "mid_word")
    final = sum(1 for row in registered if row["stratum"] == "final_wasl")
    for model in ("base", "h448", "control", "labels_sukun"):
        assert values["G2"]["models"][model]["sites"] == mid == RECORD["g2"]["n_mid_word"]
        assert values["FINAL_WASL"]["models"][model]["sites"] == final
    assert values["S4"]["candidates"]["labels_sukun"]["ceiling"] == RECORD["s4"]["ceiling_sites"]
    assert values["S4"]["candidates"]["labels_sukun"]["sites"] == RECORD["s4"]["n"]


def test_s1_on_the_committed_panel_has_the_records_population_and_is_reported(computed):
    value = read(computed)[0]["S1"]["candidates"]["labels_sukun"]
    assert value["population_n"] == RECORD["s1"]["population_n"]
    assert value["ceiling_items"] == RECORD["s1"]["ceiling_items"]
    assert value["verdict"] == "reported"


def test_g1_on_the_committed_key_counts_the_records_mistakes_for_every_model(computed):
    values = read(computed)[0]
    key = real.jsonl("look_mistake_key")
    verdicts = {row["id"]: row["verdict"] for row in real.jsonl("look_mistake_verdicts")}
    for model, entry in values["G1"]["models"].items():
        assert entry["mistakes"] == RECORD["g1"]["n"], model
    for row_id, stratum in (("TASHKEEL_CELL", "base_flagged:tashkeel"), ("NONE_STRATUM", "none")):
        answered = sum(1 for row in key if row["stratum"] == stratum and row["id"] in verdicts)
        for model, entry in values[row_id]["models"].items():
            assert entry["answered"] == answered, (row_id, model)


def test_plants_on_the_committed_pairs_report_the_seven_admitted_ones(computed):
    value = read(computed)[0]["PLANTS"]
    for model in ("base", "h448", "control", "labels_sukun"):
        assert sorted(value["models"][model]["pairs"]) == real.admitted_plant_pairs(), model


def string_keys(node, path="values") -> list[str]:
    bad = []
    if isinstance(node, dict):
        for key, value in node.items():
            if not isinstance(key, str):
                bad.append(f"{path}.{key!r}")
            bad += string_keys(value, f"{path}.{key}")
    elif isinstance(node, list):
        for index, value in enumerate(node):
            bad += string_keys(value, f"{path}[{index}]")
    return bad


def test_the_readout_on_the_committed_inputs_is_strict_json_with_string_keys(computed):
    values = read(computed)[0]
    assert string_keys(values) == []
    json.loads(json.dumps(values, sort_keys=True, allow_nan=False))
