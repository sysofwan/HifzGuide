"""Three bindings the readout owes the owner (#348, PR 3a), written before the code: the take
margins' artifact, Ship A's own decode settings, and the per-mark sukun/shaddah lines. Answers to
tester r6 (brief, 2026-12-26) on architect r30 §1 and §4.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
* **Take margins (Q1).** Every ``takes`` site file (each model, and each reported tau_s variant of
  labels_sukun) names a separate committed artifact, ``SiteFile.take_margins`` = ``{path, sha256}``
  (the fourth field of the namedtuple, ``None`` for the other kinds; ``sites.json`` entry key
  ``take_margins``). The readout opens it, hashes it (a missing file or bytes that are not the
  digest are a ``ValueError`` naming ``take_margins``) and requires its ``wav_sha256`` list (the
  wav digest of every kept take) to equal the take decode manifest's ``items[*].wav_sha256`` list,
  in order (``ValueError`` naming ``take_margins``). A takes file that names none is refused too.
  The take manifest is the frozen ``deliberate_decodes_{base,h448}`` (gzipped JSON) for the
  baselines and the committed ``{model}.deliberate_takes.json`` for the arms; either may be
  gzipped. Their items are the real format's: ``{key, site_id, intent, take_n, wav_sha256}``.
* **Ship A (Q4).** Beside the six-field fingerprint the site file carries, the Ship A decode
  manifest's ``producer`` holds ``segment_margin_s`` (0.5), ``block`` (0, the
  ``confirmed-stream-v2-flush`` commit block), ``sukun_stripped`` (true for labels_sukun only) and
  ``checkpoint_sha256`` (the model identity's ``sha256``; base is a hub revision and names none).
  The readout reads them from the manifest, never from the site file, and a missing or different
  value is a ``ValueError`` naming the field.
* **PER_MARK sukun and shaddah lines (Q5, r30 §1).** ``PER_MARK.value.confirm_1.correct_recitation
  [model]`` keeps ``sukun[case]`` for mid_word, wasl_final, sakt and waqf_final apart, and
  ``shaddah["geminate"]`` for the geminates, each ``{slots, committed, commit_rate, correct,
  accuracy}`` (rates ``None`` over an empty denominator). The slots are the readout's own: every
  ``sukun_reference.sukun_sites`` site of every gating item of each model's committed confirm.1
  ``checks`` stream (labels_sukun's ``checks``, not the stripped stream), committed = the
  ``site_outcomes`` commit, correct = a sukun (a geminate: ``held``). Cases with no site in the
  frame may be absent.
* **X2 (Q5).** labels_sukun's ``checks``-stream accuracy, reported beside the stripped one, is
  ``X2.value.models.labels_sukun.accuracy_checks_stream``, in points.
"""

from __future__ import annotations

from bisect import bisect_right

import pytest

from tadabur import sukun_reference
from tadabur.truth_sites import HELD, SHADDAH, SUKUN, TruthSite
from training import site_outcomes
from training import verdict_readout_site_fixtures as sfx
from training import verdict_sites

TAKES_MODELS = ("base", "control")  # a frozen-manifest baseline and a generated arm


# --- Q1: the take margins artifact ------------------------------------------------------------


def wrong_list(artifacts, model):
    artifacts[model]["wav_sha256"] = [*artifacts[model]["wav_sha256"][:-1], "ab" * 32]


@pytest.mark.parametrize("model", TAKES_MODELS)
@pytest.mark.parametrize("defect", ["bytes_changed", "not_committed", "wav_list_differs",
                                    "not_named"])
def test_a_takes_file_must_name_take_margins_that_cover_exactly_the_manifests_takes(
        tmp_path, model, defect):
    """Q1: the artifact is hashed, and its ``wav_sha256`` list must be the take manifest's."""
    path = sfx.take_margins_path(model)

    def unnamed(files):
        key = verdict_sites.SiteKey("takes", model, "")
        files[key] = files[key]._replace(take_margins=None)

    kwargs = {
        "bytes_changed": {"tamper": (path,)},
        "not_committed": {"remove": (path,)},
        "wav_list_differs": {"take_margins_edit": lambda a: wrong_list(a, model)},
        "not_named": {"files_edit": unnamed},
    }[defect]
    with pytest.raises(ValueError, match="take_margins"):
        sfx.readout(tmp_path, **kwargs)


# --- Q4: Ship A's own decode settings, read from its manifest ---------------------------------

SHIP_A_FIELDS = {
    "segment_margin_s": 1.0, "block": 1, "sukun_stripped": None, "checkpoint_sha256": "cd" * 32}


def ship_a_cases():
    for model in sfx.MODELS:
        for field, wrong in SHIP_A_FIELDS.items():
            if field == "checkpoint_sha256" and model == "base":
                continue
            if field == "sukun_stripped":
                wrong = model != "labels_sukun"
            for how in ("missing", "different"):
                yield pytest.param(model, field, how, wrong, id=f"{model}-{field}-{how}")


@pytest.mark.parametrize(("model", "field", "how", "wrong"), list(ship_a_cases()))
def test_ship_a_binds_its_decode_settings_from_the_manifest(tmp_path, model, field, how, wrong):
    """Q4 (r30 §4): the site file's fingerprint is unchanged and tidy; the manifest's value is
    what decides."""
    def edit(manifests):
        producer = manifests[model]["producer"]
        if how == "missing":
            del producer[field]
        else:
            producer[field] = wrong

    with pytest.raises(ValueError, match=field):
        sfx.readout(tmp_path, ship_a_edit=edit)


# --- Q5: the per-mark sukun and shaddah lines, from the slots the readout computes ------------

#: ``whole_ayah``: the readout's whole-ayah provider gives the real whole-ayah phonemes, which are
#: not the window X2 reads (selfcheck r2 S2.1): the slots are the freeze's, on the whole ayah.
WORLD_KNOBS = {"world": {"per_mark_extras": True, "whole_ayah": True}}
SUKUN_CASES = ("mid_word", "wasl_final", "sakt", "waqf_final")


def truth_site(key, reference, index, case):
    """A sukun site (a geminate: a shaddah site that prescribes ``held``) of one item."""
    geminate = case == sukun_reference.GEMINATE
    prescribed = HELD if geminate else SUKUN
    return TruthSite(
        site_id=f"{key}#{index}", source="fresh_look", assumes_competent_reciter=True,
        audio_filename="", shard=None, start_sample=0, end_sample=None, audio_sha256=None,
        surah_ayah="", reference=reference, reference_index=index,
        mark=SHADDAH if geminate else SUKUN, prescribed=prescribed, heard=prescribed,
        stratum="", stratum_population=1)


def rate(num, den):
    return None if den == 0 else num / den


def expected_cells(world, model):
    """Per case: the cell the spec gives, from the real engines over the model's ``checks``
    decode of every gating item (the manifest's text), on the WHOLE-AYAH phonemes and offsets,
    for the sites whose (global) word the frame places."""
    from training import verdict_readout_world as world_module

    placed = {int(word) for word in world_module.frame()[0]["margins"]}
    cells: dict[str, dict] = {}
    for item in world.items:
        if not item["gating"]:
            continue
        reference = world_module.whole_reference_of(item["key"])
        offsets = world_module.whole_offsets_of(item["key"])
        sites = [site for site in sukun_reference.sukun_sites(reference, offsets)
                 if bisect_right(offsets, site.index) in placed]
        truth = [truth_site(item["key"], reference, site.index, site.case) for site in sites]
        outcomes = site_outcomes.item_outcomes(truth, world.decode(item["key"], model))
        for site, truth_row in zip(sites, truth):
            outcome = outcomes[truth_row.site_id]
            # an unaligned carrier (outside the decoded window) is a slot that commits nothing
            cell = cells.setdefault(site.case, {"slots": 0, "committed": 0, "correct": 0})
            cell["slots"] += 1
            cell["committed"] += outcome.committed is not None
            cell["correct"] += outcome.committed == truth_row.prescribed
    return {case: {**cell, "commit_rate": rate(cell["committed"], cell["slots"]),
                   "accuracy": rate(cell["correct"], cell["committed"])}
            for case, cell in cells.items()}


@pytest.fixture(scope="module")
def readout(tmp_path_factory):
    return sfx.readout(tmp_path_factory.mktemp("bindings"), knobs=WORLD_KNOBS)


@pytest.fixture(scope="module")
def data():
    return sfx.Data(WORLD_KNOBS)


def same(got, expected):
    assert set(got) == set(expected)
    for name, value in expected.items():
        if value is None:
            assert got[name] is None, name
        else:
            assert got[name] == pytest.approx(value), name


@pytest.mark.parametrize("model", sfx.MODELS)
def test_per_mark_sukun_and_shaddah_lines_are_per_case_from_the_slots_the_readout_computes(
        readout, data, model):
    got = readout["rows"]["PER_MARK"]["value"]["confirm_1"]["correct_recitation"][model]
    expected = expected_cells(data.world, model)
    gem = expected.pop(sukun_reference.GEMINATE)
    for case, cell in expected.items():
        same(got["sukun"][case], cell)
    assert set(expected) <= set(got["sukun"]) <= set(SUKUN_CASES)
    same(got["shaddah"]["geminate"], gem)
    # The world must tell the cases and the geminate's two states apart, or the test proves nothing.
    assert {"mid_word", "wasl_final", "waqf_final"} <= set(expected)
    assert 0 < gem["correct"] < gem["committed"]
    assert all(0 < cell["slots"] for cell in expected.values())


def test_the_cases_are_told_apart_in_every_models_line(readout, data):
    lines = readout["rows"]["PER_MARK"]["value"]["confirm_1"]["correct_recitation"]
    sukun = lines["labels_sukun"]["sukun"]
    assert len({(c["slots"], c["committed"], c["correct"]) for c in sukun.values()}) > 1
    assert sukun["waqf_final"]["correct"] > 0  # waqf_final is its own line, not folded away
    assert lines["base"]["sukun"]["waqf_final"]["correct"] == 0  # base never commits a sukun


def test_labels_sukuns_checks_stream_accuracy_is_reported_beside_the_scored_one(readout):
    """Q5: the reported-beside value carries the name ``accuracy_checks_stream``."""
    model = readout["rows"]["X2"]["value"]["models"]["labels_sukun"]
    assert model["accuracy_checks_stream"] == pytest.approx(66.0)  # 66 of the 100 words
    assert model["accuracy_pts"] == pytest.approx(74.0)  # the stripped stream decides
