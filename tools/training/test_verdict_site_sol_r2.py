"""Sol's review round 2, R2.1 to R2.9 (#348, PR 3a), written before the code: ``brief.md`` "Sol r2"
(its rulings win) and ``reviewer-r2-findings.md``. R2.10 (X1 counted once per model) is a
no-behaviour refactor with no named seam, so it is not pinned.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
* **Producer shape (R2.1, R2.2, R2.4's fixtures).** Every synthetic manifest item has the keys and
  value types of the committed example of its kind: a confirm.1 item those of the committed base
  look item (``audio_samples``, ``audio_sha256``, ``labels``, ``margins`` of a model's own
  values), a take item those of ``deliberate_decodes_base``; labels_sukun's
  ``checks_reported_tau_s`` is ``decoding.app_check_streams``' ascending ``[{tau_s, checks}]``.
* **R2.1.** The four models' margin VALUES differ (each is measured from the model's own
  posteriors) and the frame check compares only their word keys, placement and gating; every
  model's own margins must be finite (``ValueError`` naming ``margin``).
* **R2.2.** ``checks_reported_tau_s`` is read as that list, indexed by the numeric ``tau_s``; a
  registered tau_s with no entry is a ``ValueError`` naming ``checks_reported_tau_s``.
* **R2.3.** ``X2.value.priors_sha256`` is the SHA-256 of the artifact's BYTES, which must be the
  signed ``c27d4873...bbc35`` (amendment 2 §B1; one named constant), and
  ``priors_rows_sha256`` is the artifact's training-row digest. An artifact whose bytes differ
  with the same ``rows_sha256`` is a ``ValueError`` naming ``priors_sha256``. The readout takes the
  artifact from ``x2_text_prior.ARTIFACT_PATH`` (read when the readout runs).
* **R2.4.** A word one model's decode misses but another's reaches is scored per model: a model's
  ``both_reached`` is its words reached by it AND by the comparator (base).
* **R2.5.** Every file the run names by ``{path, sha256}`` (decode manifests, take-margins
  artifacts, the frame list) is committed and unmodified (``freeze_guard``'s check; its messages say
  "commit"). Order rule: base's and h448's confirm.1 manifests AND the frame list are added by a
  proper ancestor of each arm manifest's adding commit, and their bytes at that commit's parent
  hash to the header's digest, else ``ValueError`` naming ``ancestor``; an arm manifest changed
  after its adding commit is refused too.
* **R2.6.** The take-margins artifact is ``{"wav_sha256": [...], "margins": [...]}``: parallel
  lists in the take manifest's item order, each margin a finite number, the margin of that take's
  site word. The readout joins it to ``(site_id, intent)`` through the manifest item and requires
  EXACT equality with the site row's ``margin``; missing, extra, non-finite or different values
  are a ``ValueError`` naming ``take_margins``.
* **R2.7.** A frame-list row is a placement or exactly ``{key, reason}``; the reason rows equal the
  run's checked confirm.1 ungradable declarations (same keys, same reasons), overlap no placement
  and appear in no manifest: ``ValueError`` naming ``frame``.
* **R2.8.** X2 reports ``unigram_prior_accuracy_pts``, ``context_prior_accuracy_pts`` and their
  maximum ``strongest_text_prior_accuracy_pts``; none enters a verdict.
* **R2.9.** The #379 ``blind_check.jsonl`` needs exactly one well-formed ``SHA256SUMS`` entry that
  matches it: a missing file, a missing entry or two entries are a ``ValueError`` naming
  ``blind_check`` or ``SHA256SUMS``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math

import pytest

from training import verdict_readout_fixtures as fx
from training import verdict_readout_real_inputs as real
from training import verdict_readout_site_fixtures as sfx
from training import verdict_readout_world as world_module
from training import verdict_sites
from training import x2_text_prior

MODELS = sfx.MODELS
CONFIRM = sfx.confirm_1_path
REFUSED = (ValueError, RuntimeError)  # freeze_guard's own check raises RuntimeError


# --- the producer's shape (R2.1, R2.2) --------------------------------------------------------


def types(item):
    return {name: type(value).__name__ for name, value in item.items()}


def real_look_item():
    items = json.loads(gzip.decompress(real.load_input("dial_manifest_base_look")))["items"]
    return items[0]


@pytest.mark.parametrize("model", MODELS)
def test_a_synthetic_confirm_1_item_has_the_committed_look_items_keys_and_types(model):
    got = world_module.World().manifest(model, {}, {})["items"][0]
    want = real_look_item()
    extra = {"checks_sukun_stripped", "checks_reported_tau_s"} if model == "labels_sukun" else set()
    assert set(got) - extra == set(want)
    assert {name: kind for name, kind in types(got).items() if name not in extra} == types(want)
    assert {type(value).__name__ for value in got["margins"].values()} == {"float"}
    assert set(got["checks"][0]) == set(want["checks"][0])


def test_labels_sukuns_reported_tau_s_streams_are_the_ascending_list_the_decoder_emits():
    item = world_module.World().manifest("labels_sukun", {}, {})["items"][0]
    reported = item["checks_reported_tau_s"]
    assert isinstance(reported, list) and [set(entry) for entry in reported] == [
        {"tau_s", "checks"}] * len(reported)
    taus = [entry["tau_s"] for entry in reported]
    assert taus == sorted(taus) and all(isinstance(tau, float) for tau in taus) and len(taus) == 2
    assert isinstance(item["checks_sukun_stripped"], list)


def test_a_synthetic_take_item_has_the_committed_take_items_keys_and_types():
    committed = json.loads(gzip.decompress(real.load_input("deliberate_decodes_base")))["items"][0]
    got = sfx.Data().take_items[0]
    assert set(got) == set(committed) and types(got) == types(committed)


def test_the_four_models_margin_values_differ_while_their_word_keys_are_one(tmp_path):
    """R2.1: a margin is the model's own measurement; the frame is the same words and placement."""
    manifests = {model: world_module.World().manifest(model, {}, {}) for model in MODELS}
    first = {model: manifests[model]["items"][0]["margins"] for model in MODELS}
    assert len({tuple(sorted(margins)) for margins in first.values()}) == 1
    assert len({tuple(margins.values()) for margins in first.values()}) == len(MODELS)
    out = sfx.readout(tmp_path)
    assert out["rows"]["S3"]["status"] == "computed" and out["rows"]["X2"]["status"] == "computed"


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_a_non_finite_margin_in_any_models_manifest_is_refused(tmp_path, bad):
    def spoil(manifests):
        manifests["control"]["items"][0]["margins"]["3"] = bad

    with pytest.raises(ValueError, match="margin"):
        sfx.readout(tmp_path, manifest_edit=spoil)


def test_a_registered_tau_s_without_an_entry_in_the_reported_list_is_refused(tmp_path):
    def drop_last(manifests):
        for item in manifests["labels_sukun"]["items"]:
            item["checks_reported_tau_s"] = item["checks_reported_tau_s"][:-1]

    with pytest.raises(ValueError, match="checks_reported_tau_s"):
        sfx.readout(tmp_path, manifest_edit=drop_last)


# --- R2.3: the signed artifact bytes ----------------------------------------------------------

SIGNED_ARTIFACT_SHA256 = "c27d487326e95c0b145204a043b6e677cbfff3815078f1e98e2162ac055bbc35"


def x2_value(out):
    return out["rows"]["X2"]["value"]


def test_x2_publishes_the_artifacts_bytes_digest_apart_from_its_training_rows_digest(tmp_path):
    value = x2_value(sfx.readout(tmp_path))
    assert value["priors_sha256"] == SIGNED_ARTIFACT_SHA256
    assert value["priors_sha256"] == hashlib.sha256(
        x2_text_prior.ARTIFACT_PATH.read_bytes()).hexdigest()
    assert value["priors_rows_sha256"] == x2_text_prior.read_artifact()["rows_sha256"]
    assert value["priors_rows_sha256"] != value["priors_sha256"]


@pytest.mark.parametrize("change", ["extra_field", "skeleton_dropped"])
def test_an_artifact_that_is_not_the_signed_bytes_is_refused_though_its_rows_digest_holds(
        tmp_path, monkeypatch, change):
    artifact = x2_text_prior.read_artifact()
    if change == "extra_field":
        artifact["note"] = "rebuilt"
    else:
        artifact["unigram"] = artifact["unigram"][1:]
    path = x2_text_prior.write_artifact(artifact, tmp_path / "text_prior.json.gz")
    assert artifact["rows_sha256"] == x2_text_prior.read_artifact()["rows_sha256"]
    monkeypatch.setattr(x2_text_prior, "ARTIFACT_PATH", path)
    monkeypatch.setattr(x2_text_prior.read_artifact, "__defaults__", (path,))
    with pytest.raises(ValueError, match="priors_sha256"):
        sfx.readout(tmp_path / "run")


# --- R2.4: per-model reach --------------------------------------------------------------------

WORDS = sfx.Data().world.words
CUTS = {"base": [WORDS[3]], "control": [WORDS[7]], "labels_sukun": [WORDS[11], WORDS[3]]}


@pytest.fixture(scope="module")
def cut_run(tmp_path_factory):
    knobs = {"world": {"model_cuts": CUTS}}
    return sfx.readout(tmp_path_factory.mktemp("model_cuts"), knobs=knobs), sfx.Data(knobs).world


def scored(world, model):
    stream = "checks_sukun_stripped" if model == "labels_sukun" else "checks"
    right = world.correct_words(model, stream)
    return {word: (word in right and word not in CUTS.get(model, ()),
                   word not in CUTS.get(model, ())) for word in world.words}


@pytest.mark.parametrize("model", MODELS)
def test_both_reached_is_the_words_the_model_and_the_comparator_each_reached(cut_run, model):
    out, world = cut_run
    own, base = scored(world, model), scored(world, "base")
    both = [word for word in world.words if own[word][1] and base[word][1]]
    got = x2_value(out)["models"][model]
    assert got["both_reached"] == pytest.approx({
        "words": len(both),
        "accuracy_pts": 100 * sum(own[word][0] for word in both) / len(both),
        "coverage_pts": 100 * len(both) / len(world.words)})
    reached = [word for word in world.words if own[word][1]]
    assert got["coverage_pts"] == pytest.approx(100 * len(reached) / len(world.words))
    assert got["own_reached_accuracy_pts"] == pytest.approx(
        100 * sum(own[word][0] for word in reached) / len(reached))


def test_a_model_that_reaches_what_the_comparator_missed_differs_from_its_own_reach(cut_run):
    out, _ = cut_run
    control = x2_value(out)["models"]["control"]
    assert control["both_reached"]["words"] == len(WORDS) - 2  # base missed one, control another
    assert control["coverage_pts"] == pytest.approx(100 * (len(WORDS) - 1) / len(WORDS))
    h448 = x2_value(out)["models"]["h448"]
    assert h448["both_reached"]["words"] == len(WORDS) - 1 and h448["coverage_pts"] == 100.0


@pytest.mark.parametrize("arm", sfx.ARMS)
def test_the_both_reached_difference_is_over_the_words_both_reached(cut_run, arm):
    out, world = cut_run
    own, base = scored(world, arm), scored(world, "base")
    both = [word for word in world.words if own[word][1] and base[word][1]]
    want = 100 * (sum(own[word][0] for word in both) - sum(base[word][0] for word in both)) / len(
        both)
    got = x2_value(out)["candidates"][arm]["both_reached_diff_pts"]
    assert got == pytest.approx(want)


# --- R2.8 -------------------------------------------------------------------------------------


def test_x2_reports_the_unigram_the_context_and_the_strongest_text_prior(tmp_path):
    from training import x2_text_prior as prior

    priors = prior.priors(prior.read_artifact())
    sites = list(sfx.Data().world.x2_sites().values())

    def accuracy(guess):
        return 100 * sum(guess(site) == site.reference_vowels for site in sites) / len(sites)

    unigram, context = accuracy(priors.guess_unigram), accuracy(priors.guess_context)
    value = x2_value(sfx.readout(tmp_path))
    assert value["unigram_prior_accuracy_pts"] == pytest.approx(unigram)
    assert value["context_prior_accuracy_pts"] == pytest.approx(context)
    assert value["strongest_text_prior_accuracy_pts"] == pytest.approx(max(unigram, context))


# --- R2.5: committed, unmodified, in the signed order -----------------------------------------

NAMED = {
    "plants": f"{sfx.MANIFEST_DIR}/control.plants.json",
    "ship_a": f"{sfx.MANIFEST_DIR}/control.ship_a.json",
    "take_margins": sfx.take_margins_path("control"),
    "frame_list": sfx.FRAME_LIST,
    "baseline": CONFIRM("h448"),
    "arm": CONFIRM("control"),
}


@pytest.mark.parametrize("name", NAMED)
def test_a_named_file_that_is_present_but_not_committed_is_refused(tmp_path, name):
    with pytest.raises(REFUSED, match="commit|ancestor"):
        sfx.readout(tmp_path, untracked=(NAMED[name],))


@pytest.mark.parametrize("name", NAMED)
def test_a_modified_tracked_file_with_the_header_resealed_is_refused(tmp_path, name):
    with pytest.raises(REFUSED, match="commit|ancestor"):
        sfx.readout(tmp_path, resealed=(NAMED[name],))


@pytest.mark.parametrize("name", ["baseline", "frame_list"])
def test_a_baseline_or_the_frame_list_replaced_after_the_arms_were_committed_is_refused(
        tmp_path, name):
    path = CONFIRM("base") if name == "baseline" else sfx.FRAME_LIST
    with pytest.raises(ValueError, match="ancestor"):
        sfx.readout(tmp_path, replaced=(path,))


def test_an_arm_manifest_replaced_after_its_adding_commit_is_refused(tmp_path):
    with pytest.raises(ValueError, match="ancestor|commit"):
        sfx.readout(tmp_path, replaced=(CONFIRM("labels_sukun"),))


def test_the_frame_list_must_be_committed_before_the_arms(tmp_path):
    with pytest.raises(ValueError, match="ancestor"):
        sfx.readout(tmp_path, order="frame_late")


# --- R2.6: the take margins are measurements --------------------------------------------------


def spoil(change):
    def edit(artifacts):
        change(artifacts["control"])

    return edit


ARTIFACT_DEFECTS = {
    "margin_differs": lambda a: a["margins"].__setitem__(0, a["margins"][0] + 1.0),
    "margins_missing": lambda a: a.pop("margins"),
    "margin_missing": lambda a: a["margins"].pop(),
    "margin_extra": lambda a: a["margins"].append(4.0),
    "margin_nan": lambda a: a["margins"].__setitem__(1, math.nan),
    "margin_inf": lambda a: a["margins"].__setitem__(1, math.inf),
}


@pytest.mark.parametrize("defect", ARTIFACT_DEFECTS)
def test_a_take_margins_artifact_that_is_not_the_site_rows_margins_is_refused(tmp_path, defect):
    with pytest.raises(ValueError, match="take_margins"):
        sfx.readout(tmp_path, take_margins_edit=spoil(ARTIFACT_DEFECTS[defect]))


@pytest.mark.parametrize("model", ["base", "labels_sukun"])
def test_a_site_row_margin_that_is_not_the_artifacts_is_refused(tmp_path, model):
    def shifted(files):
        files[verdict_sites.SiteKey("takes", model, "")].rows[0]["margin"] += 1.0

    with pytest.raises(ValueError, match="take_margins"):
        sfx.readout(tmp_path, files_edit=shifted)


# --- R2.7: signed exclusions in the frame list ------------------------------------------------

EXCLUDED = fx.UNGRADABLE_ITEMS["no_ayah"]


def with_exclusion(*, exclude=True, declare=True, list_it=True, reason="no_ayah", frame_row=None,
                   in_manifests=False, placed=False):
    """Keyword arguments for ``sfx.readout``: the frozen manifest holds one more item with no
    ayah, the grade run declares it ``no_ayah``, and the frame list says so as ``{key, reason}``."""
    def add_input(inputs):
        if exclude:
            inputs["fresh_confirm_1_manifest"] = fx.frozen_inputs(
                extra_items=[EXCLUDED])["fresh_confirm_1_manifest"]

    def declare_it(head):
        if declare:
            head["ungradable"].append({"set": fx.CONFIRM_1, "key": EXCLUDED["key"],
                                       "reason": "no_ayah"})

    def frame_edit(frame):
        if list_it:
            frame.append(frame_row if frame_row is not None else
                         {"key": EXCLUDED["key"], "reason": reason})
        if placed:
            frame.append({**frame[0], "key": EXCLUDED["key"]})

    def manifest_edit(manifests):
        if in_manifests:
            for manifest in manifests.values():
                manifest["items"].append({**manifest["items"][0], "key": EXCLUDED["key"]})

    return {"input_edit": add_input, "grade_header_edit": declare_it, "frame_edit": frame_edit,
            "manifest_edit": manifest_edit}


def test_a_frame_list_that_states_the_signed_exclusion_as_key_and_reason_reads_out(tmp_path):
    out = sfx.readout(tmp_path, **with_exclusion())
    assert out["rows"]["S3"]["status"] == "computed" and out["rows"]["X2"]["status"] == "computed"


@pytest.mark.parametrize("case", [
    {"list_it": False},                                       # declared, but not in the frame list
    {"exclude": False, "declare": False,                      # listed, but nobody declared it
     "frame_row": {"key": "fresh_confirm_1:9:9", "reason": "no_ayah"}},
    {"reason": "55:17"},                                      # another reason than the declared one
    {"frame_row": {"key": EXCLUDED["key"], "reason": "no_ayah", "gating": False}},  # not exactly
    {"in_manifests": True},                                   # a reason row inside a manifest
    {"placed": True},                                        # also a placement
], ids=["unlisted", "undeclared", "other_reason", "extra_field", "in_manifest", "overlaps"])
def test_the_frame_lists_reason_rows_must_be_exactly_the_declared_exclusions(tmp_path, case):
    with pytest.raises(ValueError, match="frame"):
        sfx.readout(tmp_path, **with_exclusion(**case))


# --- R2.9: the #379 blind-check digest is required --------------------------------------------

SUMS = f"{sfx.PLANT_DIR}/SHA256SUMS"


def blind_lines(files):
    return [line for line in files[SUMS].decode("utf-8").splitlines() if "blind_check" in line]


def without_blind_entry(files):
    files[SUMS] = "".join(line + "\n" for line in files[SUMS].decode("utf-8").splitlines()
                          if "blind_check" not in line).encode("utf-8")


def twice(files):
    files[SUMS] = files[SUMS] + (blind_lines(files)[0] + "\n").encode("utf-8")


def no_sums_file(files):
    del files[SUMS]


@pytest.mark.parametrize("edit", [without_blind_entry, twice, no_sums_file],
                         ids=["no_entry", "two_entries", "no_file"])
def test_the_blind_check_needs_exactly_one_matching_checksum_entry(tmp_path, edit):
    with pytest.raises(ValueError, match="blind_check|SHA256SUMS"):
        sfx.readout(tmp_path, checkout_edit=edit)
