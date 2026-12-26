"""Selfcheck r2's findings S2.1 to S2.5 (#348, PR 3a), written before the code: ``brief.md``
"Selfcheck r2" and ``selfcheck-r2-findings.md``.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
* **S2.1 (blocker): S2, S3 and the PER_MARK sukun/shaddah slots are the freeze's, on the WHOLE
  ayah.** ``MurajaText(quran_db).phonemes(surah, ayah)`` and its whole-ayah word offsets give the
  candidate sites (``sukun_reference.sukun_sites``), whole-ayah ``ref_index`` keys the slots, and
  the graded and waqf word numbers are the GLOBAL ones (no ``start_word`` shift), exactly as
  ``clean_tlog_freeze`` calls ``freeze_calc.s3_slots``. The per-mark cells keep the sites whose
  global word the frame places. ``x2_sizing.quran_window_reference`` is for X2 only. Two tests:
  a synthetic world whose whole-ayah text is the REAL ``ayahs.phonemes`` (``whole_ayah`` knob of
  ``verdict_readout_world``), which differs from the window in 26 of its 30 items so the window
  path gives other cells (a window end that is not an ayah end, phonetization at the window
  edges); and a parity test on the committed base look decode, whose items start at words above
  1. The seam both name is ``training.verdict_rows_slots._compute_slots(grades, record,
  load_input, confirm_1) -> (slots, cells)``: each slot is ``{key, ref_index, surah, ayah,
  base_heard, labels_committed, variants, seen}``, ``cells[model][case]`` the per-mark cell.
* **S2.2: takes ``prescribed`` is the frozen reference's.** The digest-checked
  ``deliberate_take_references`` (``site_id`` -> ``prescribed``) decides; a takes row, even one
  whose two takes agree, that prescribes ANOTHER VALID haraka is a ``ValueError`` naming
  ``prescribed``.
* **S2.3: every non-frozen decode manifest's producer is checked.** The arms' look, panel and
  takes manifests and all four ``plants`` manifests must carry the model's identity and the
  freeze's fingerprint for their decode set (``ValueError`` naming ``identity`` / ``fingerprint``),
  with the T2 ``tau_s`` rules (labels_sukun carries ``tau_s`` and ``reported_tau_s``, the others
  neither: ``ValueError`` naming ``tau_s``).
* **S2.4: the slow S3 parity runs ``s3_slot_records``**: its count of unseen pool slots is the
  record's ``look_count`` (1,528), the ``s3_section`` projection with the frozen fresh gating
  counts is the record's ``unseen_slots`` (2,932), and dropping ``ref_index`` from each record gives
  ``s3_slots``' record. (This one may already pass on the current code: it pins the freeze side.)
* **S2.5: PER_PAIR's sub-lines are registered.** ``verdict_registry.SUBLINES["PER_PAIR"]`` holds
  ``models``, ``catch_label`` and ``unavailable``; ``check_sublines`` names ``PER_PAIR.<line>`` for
  a missing one and, when the row has site files, a model's missing ``catch`` line.
"""

from __future__ import annotations

import copy
import gzip
import json
from bisect import bisect_right

import pytest

from tadabur import sukun_reference
from training import clean_tlog_freeze
from training import decoding
from training import freeze_calc
from training import muraja_policy
from training import site_outcomes
from training import verdict_readout_real_inputs as real
from training import verdict_readout_site_fixtures as sfx
from training import verdict_readout_world as world_module
from training import verdict_registry
from training import verdict_rows_slots
from training import verdict_sites
from training.verdict_grades import GradeKey

from training.test_verdict_site_bindings import truth_site

RECORD = real.RECORD
KNOBS = {"world": {"whole_ayah": True}}
MODELS = sfx.MODELS


# --- S2.1, the synthetic world ----------------------------------------------------------------


class NoWaqfSign:
    """``MurajaText`` as far as ``_waqf_words`` reads it: the world's printed words carry no
    waqf sign, so a word is a waqf word only when it is the last graded one."""

    def printed(self, *_):
        return ""


def whole_slots(data):
    """The freeze's S3 slots of the world's gating items on the WHOLE-AYAH phonemes: ``(key,
    ref_index, heard, labels committed, seen)`` for each slot, by ``s3_slot_records``."""
    world = data.world
    graded = world_module.graded_words()
    seen = set(data.world_seen())
    out = []
    for item in world.items:
        if not item["gating"]:
            continue
        key = item["key"]
        words = graded.get(key, set())
        whole = world_module.whole_reference_of(key)
        records = freeze_calc.s3_slot_records(
            {"key": key, "surah": item["cluster"], "ayah": item["ayah"], "gating": True},
            decoding.committed_text(world_module.checks_of(world.decode(key, "base"))), whole,
            graded_words=words,
            waqf_words=clean_tlog_freeze._waqf_words(NoWaqfSign(), 0, 0, words),
            offsets=world_module.whole_offsets_of(key))
        if not records:
            continue
        truth = [freeze_calc._sukun_truth_site(f"{key}#{r['ref_index']}", whole, r["ref_index"])
                 for r in records]
        labels = site_outcomes.item_outcomes(
            truth, decoding.committed_text(world_module.checks_of(world.decode(key, "labels_sukun"))))
        out += [(key, r["ref_index"], r["heard"], labels[t.site_id].committed,
                 f"{item['cluster']}:{item['ayah']}" in seen) for r, t in zip(records, truth)]
    return out


@pytest.fixture(scope="module")
def data():
    return sfx.Data(KNOBS)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """The readout of the whole-ayah world, with the slot computation's result captured."""
    captured = []
    original = verdict_rows_slots._compute_slots

    def spy(*args, **kwargs):
        captured.append(original(*args, **kwargs))
        return captured[-1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(verdict_rows_slots, "_compute_slots", spy)
        out = sfx.readout(tmp_path_factory.mktemp("whole_ayah"), knobs=KNOBS)
    return out, captured


def test_the_world_tells_the_whole_ayah_from_the_window(data):
    """The test world must discriminate: the whole-ayah text is not the window in most items,
    and the S3 slots' carrier indices differ between the two."""
    different = [i["key"] for i in data.world.items
                 if world_module.whole_reference_of(i["key"]) != world_module.reference_of(
                     i["key"])[0]]
    assert len(different) >= 20
    window_ids = set()
    for item in data.world.items:
        if item["gating"]:
            reference, offsets = world_module.reference_of(item["key"])
            window_ids |= {(item["key"], s.index) for s in sukun_reference.sukun_sites(
                reference, offsets) if s.case in sukun_reference.GRADED_CASES}
    assert {(key, index) for key, index, *_ in whole_slots(data)} != window_ids


def test_the_slots_are_keyed_by_the_whole_ayahs_ref_index(run, data):
    _, captured = run
    slots, _ = captured[0]
    got = sorted((s["key"], s["ref_index"], s["base_heard"], s["labels_committed"], s["seen"])
                 for s in slots)
    assert got == sorted(whole_slots(data), key=lambda row: row[:2])


def test_s3_and_s2_are_read_from_the_whole_ayah_slots(run, data):
    out, _ = run
    pool = [row for row in whole_slots(data) if row[2] is None]
    seen = [row for row in pool if row[4]]
    unseen = [row for row in pool if not row[4]]
    got = out["rows"]["S3"]["value"]["candidates"]["labels_sukun"]
    assert (got["seen_slots"], got["unseen_slots"]) == (len(seen), len(unseen))
    assert got["seen_rate_pts"] == pytest.approx(
        100 * sum(row[3] == "sukun" for row in seen) / len(seen))
    assert got["unseen_rate_pts"] == pytest.approx(
        100 * sum(row[3] == "sukun" for row in unseen) / len(unseen))
    heard = [row for row in whole_slots(data) if row[2] is not None]
    decode_level = out["rows"]["S2"]["value"]["decode_level"]
    assert decode_level["p_sukun_given_base_none"] == pytest.approx(
        sum(row[3] == "sukun" for row in pool) / len(pool))
    assert decode_level["p_sukun_given_base_haraka"] == pytest.approx(
        sum(row[3] == "sukun" for row in heard) / len(heard))


# --- S2.1, the committed base look decode -----------------------------------------------------


class RealGrades:
    """The base strict graded words of the committed sizing rows, as ``grades.rows`` serves them."""

    def __init__(self, graded):
        self._rows = [{"key": key, "word": word, "gating": True, "graded": True}
                      for key, words in graded.items() for word in sorted(words)]

    def rows(self, key):
        assert key == GradeKey("fresh_confirm_1", "base", "strict", "off", "checks")
        return self._rows


def base_look():
    """The committed base fresh.look decode, its gating items, and the base strict graded words."""
    from tadabur import substitution_sizing

    dial = json.loads(gzip.decompress(real.load_input("dial_manifest_base_look")))
    graded: dict[str, set[int]] = {}
    for row in substitution_sizing.read_words(real.path_of("substitution_sizing_words")):
        if row.get("model") == "base" and row.get("scoring") == "strict" and row.get("graded"):
            graded.setdefault(row["key"], set()).add(row["word"])
    return [item for item in dial["items"] if item.get("gating")], graded


@pytest.mark.slow
def test_the_slot_path_on_the_committed_look_decode_is_the_freezes_whole_ayah_path():
    """A stride through the committed base look decode (the items start at words above 1 too),
    fed to the readout's slot computation as if it were the confirm.1 frame: its slot ids and its
    base cells are the freeze loop's on ``MurajaText.phonemes``, not the window's."""
    gating, graded = base_look()
    items = gating[::7]
    assert any(int(item["start_word"]) > 1 for item in items)
    taus = {str(tau): None for tau in RECORD["tau_s"]["reported"]}
    confirm_1 = {
        "frame": {i["key"]: {"key": i["key"], "surah": i["surah"], "ayah": i["ayah"],
                             "start_word": i["start_word"], "margins": dict(i["margins"]),
                             "gating": True} for i in items},
        "items": {model: {i["key"]: {"checks": i["checks"],
                                     "checks_reported_tau_s": [
                                         {"tau_s": float(t), "checks": i["checks"]}
                                         for t in taus]}
                          for i in items} for model in MODELS}}
    slots, cells = verdict_rows_slots._compute_slots(
        RealGrades(graded), RECORD, real.load_input, confirm_1)

    text = muraja_policy.MurajaText(real.path_of("quran_db"))
    want_slots, want_cells = [], {}
    for item in items:
        surah, ayah, key = int(item["surah"]), int(item["ayah"]), item["key"]
        words = graded.get(key, set())
        whole = text.phonemes(surah, ayah)
        offsets = [0]
        for word in whole.split(" ")[:-1]:
            offsets.append(offsets[-1] + len(word) + 1)
        offsets.append(len(whole))
        decode = decoding.committed_text(item["checks"])
        want_slots += [(key, r["ref_index"], r["heard"]) for r in freeze_calc.s3_slot_records(
            item, decode, whole, graded_words=words,
            waqf_words=clean_tlog_freeze._waqf_words(text, surah, ayah, words))]
        placed = {int(word) for word in item["margins"]}
        sites = [s for s in sukun_reference.sukun_sites(whole, offsets)
                 if bisect_right(offsets, s.index) in placed]
        truth = [truth_site(key, whole, s.index, s.case) for s in sites]
        outcomes = site_outcomes.item_outcomes(truth, decode) if truth else {}
        for site, row in zip(sites, truth):
            cell = want_cells.setdefault(site.case, {"slots": 0, "committed": 0, "correct": 0})
            cell["slots"] += 1
            cell["committed"] += outcomes[row.site_id].committed is not None
            cell["correct"] += outcomes[row.site_id].committed == row.prescribed
    assert want_slots
    assert sorted((s["key"], s["ref_index"], s["base_heard"]) for s in slots) == sorted(want_slots)
    for case, want in want_cells.items():
        assert {name: cells["base"][case][name] for name in want} == want, case
    assert set(cells["base"]) == set(want_cells)


# --- S2.4 -------------------------------------------------------------------------------------


@pytest.mark.slow
def test_the_freezes_s3_records_reproduce_the_look_count_the_unseen_slots_and_s3_slots():
    gating, graded = base_look()
    text = muraja_policy.MurajaText(real.path_of("quran_db"))
    seen = freeze_calc.read_seen_ayat(
        real.path_of("label_set_seen_ayat"),
        label_set_manifest_sha256=RECORD["inputs"]["label_set_manifest"]["sha256"])
    records = []
    for item in gating:
        surah, ayah = int(item["surah"]), int(item["ayah"])
        words = graded.get(item["key"], set())
        kwargs = {"graded_words": words,
                  "waqf_words": clean_tlog_freeze._waqf_words(text, surah, ayah, words)}
        decode, whole = decoding.committed_text(item["checks"]), text.phonemes(surah, ayah)
        got = freeze_calc.s3_slot_records(item, decode, whole, **kwargs)
        assert all("ref_index" in record for record in got)
        assert [{k: v for k, v in record.items() if k != "ref_index"} for record in got] == \
            freeze_calc.s3_slots(item, decode, whole, **kwargs)
        records += got
    look_count = freeze_calc.s3_unseen_count(records, seen)
    assert look_count == RECORD["s3"]["look_count"] == 1528
    look_gating, confirm_1_gating = freeze_calc.fresh_gating_counts(
        json.loads(real.load_input("fresh_meta")))
    assert freeze_calc.s3_section(
        look_count, look_gating=look_gating,
        confirm_1_gating=confirm_1_gating)["unseen_slots"] == RECORD["s3"]["unseen_slots"] == 2932


# --- S2.2 -------------------------------------------------------------------------------------


def test_a_takes_prescribed_mark_that_is_not_the_frozen_references_is_refused(tmp_path):
    """Both takes of one site carry another VALID haraka, so neither the format's enum nor the
    two-takes-agree check can refuse it: only the frozen ``deliberate_take_references`` can."""
    def mislabel(files):
        rows = files[verdict_sites.SiteKey("takes", "h448", "")].rows
        site = next(r["site_id"] for r in rows if r["stratum"] == "mid_word")
        mine = [r for r in rows if r["site_id"] == site]
        other = next(h for h in sfx.HARAKAS if h != mine[0]["prescribed"])
        assert len(mine) == 2
        for row in mine:
            row["prescribed"] = other

    with pytest.raises(ValueError, match="prescribed"):
        sfx.readout(tmp_path, files_edit=mislabel)


# --- S2.3 -------------------------------------------------------------------------------------

MANIFEST_CASES = [("look_words", "control"), ("takes", "labels_sukun"), ("plants", "base"),
                  ("plants", "h448"), ("plants", "control"), ("plants", "labels_sukun")]


def edit_producer(kind, model, change):
    def edit(got_kind, got_model, manifest):
        if (got_kind, got_model) == (kind, model):
            change(manifest["producer"])

    return edit


@pytest.mark.parametrize(("kind", "model"), MANIFEST_CASES)
def test_a_non_frozen_manifest_of_another_model_is_refused(tmp_path, kind, model):
    change = edit_producer(kind, model, lambda p: p.update(identity={"broken": True}))
    with pytest.raises(ValueError, match="identity"):
        sfx.readout(tmp_path, producer_edit=change)


@pytest.mark.parametrize(("kind", "model"), MANIFEST_CASES)
def test_a_non_frozen_manifest_of_another_engine_is_refused(tmp_path, kind, model):
    change = edit_producer(kind, model, lambda p: p["fingerprints"]["checks"].update(mode="wrong-engine"))
    with pytest.raises(ValueError, match="fingerprint"):
        sfx.readout(tmp_path, producer_edit=change)


@pytest.mark.parametrize(("kind", "model", "defect"), [
    ("look_words", "labels_sukun", "tau_s_missing"), ("plants", "labels_sukun", "tau_s_wrong"),
    ("takes", "control", "tau_s_stray"), ("plants", "control", "reported_stray")])
def test_a_non_frozen_manifest_binds_tau_s_like_the_confirm_1_ones(tmp_path, kind, model, defect):
    change = {
        "tau_s_missing": lambda p: p["fingerprints"]["checks"].pop("tau_s"),
        "tau_s_wrong": lambda p: p["fingerprints"]["checks"].update(tau_s=0.9),
        "tau_s_stray": lambda p: p["fingerprints"]["checks"].update(tau_s=0.5),
        "reported_stray": lambda p: p["fingerprints"]["checks"].update(reported_tau_s=[0.1, 0.9]),
    }[defect]
    with pytest.raises(ValueError, match="tau_s"):
        sfx.readout(tmp_path, producer_edit=edit_producer(kind, model, change))


# --- S2.5 -------------------------------------------------------------------------------------

PER_PAIR_LINES = ("models", "catch_label", "unavailable")


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    return {"sites": sfx.readout(tmp_path_factory.mktemp("sublines_sites")),
            "bare": sfx.readout(tmp_path_factory.mktemp("sublines_bare"), sites=False)}


def test_per_pairs_sublines_are_registered():
    assert set(PER_PAIR_LINES) <= set(verdict_registry.SUBLINES["PER_PAIR"])


@pytest.mark.parametrize("run_name", ["sites", "bare"])
def test_a_complete_per_pair_row_passes_the_subline_check(runs, run_name):
    verdict_registry.check_sublines(runs[run_name]["rows"])


@pytest.mark.parametrize("line", PER_PAIR_LINES)
def test_a_per_pair_row_missing_a_registered_subline_is_named(runs, line):
    rows = copy.deepcopy(runs["sites"]["rows"])
    del rows["PER_PAIR"]["value"][line]
    with pytest.raises(ValueError, match=f"PER_PAIR.{line}"):
        verdict_registry.check_sublines(rows)


@pytest.mark.parametrize("model", MODELS)
def test_a_per_pair_row_with_site_files_must_carry_each_models_catch_line(runs, model):
    rows = copy.deepcopy(runs["sites"]["rows"])
    del rows["PER_PAIR"]["value"]["models"][model]["catch"]
    with pytest.raises(ValueError, match="PER_PAIR.*catch"):
        verdict_registry.check_sublines(rows)
