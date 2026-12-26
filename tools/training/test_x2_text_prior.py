"""X2's text-prior artifact (#348), written before the code.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
``training.x2_text_prior`` builds the model-free artifact X2 reads its ambiguous skeletons and its
context prior from (pre-registration 5.3, X2):

* ``build(rows, use, reference_of_ayah)`` takes the ``tlog.training.v2`` rows, the frozen
  ``exposure.RowSetExposure`` stub and a provider ``reference_of_ayah("surah:ayah") ->
  (reference, offsets)`` (raising ``tadabur.truth_panel.UnphraseableRow`` for an ayah the
  phonetizer refuses). It refuses with ``ValueError`` unless the rows' count and
  ``tlog_pool.rows_digest`` are the stub's.
* Every row with a ``filename_label`` is one segment whose reference is that ayah's whole-ayah
  reference; a row without one adds nothing. The prior is ``minimal_pairs.text_prior`` over those
  segments, so an ayah's words count once per row that names it.
* The artifact is a JSON-able dict with ``rows_sha256``, ``rows``, ``labelled_rows``,
  ``unlabelled_rows``, ``unphraseable_ayat`` (sorted labels) and ``ambiguous_skeletons`` (sorted
  list); ``priors(artifact)`` gives back a ``minimal_pairs.TextPriors`` whose counters for every
  ambiguous skeleton are the built ones.
* ``write_artifact(artifact, path)`` (returns the path) / ``read_artifact(path)`` round-trip it as
  deterministic bytes: equal artifacts are equal bytes whatever the file is called.
* The committed artifact (``ARTIFACT_PATH``) is bound to the frozen stub
  ``tools/tadabur/exposure/tlog.training.v2.rows.json`` and rebuilds from the overlay byte for byte.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from tadabur import exposure, tlog_pool
from tadabur.truth_panel import UnphraseableRow
from training import x2_text_prior
from training.minimal_pairs import TextPriors

TOOLS = Path(__file__).resolve().parents[1]
STUB = TOOLS / "tadabur" / "exposure" / "tlog.training.v2.rows.json"

FATHA, DAMMA = "\u064e", "\u064f"
KT, BR, LM = "\u0643\u062a", "\u0628\u0631", "\u0644\u0645"


def _word(skeleton: str, vowel: str) -> str:
    return "".join(letter + vowel for letter in skeleton)


#: Two ayat sharing the ambiguous skeleton KT: "1:1" says it with fatha before BR, "1:2" with
#: damma before LM. BR is unambiguous.
AYAT = {
    "1:1": (_word(KT, FATHA) + _word(BR, DAMMA), [0, 4, 8]),
    "1:2": (_word(KT, DAMMA) + _word(LM, FATHA), [0, 4, 8]),
}


def _reference_of_ayah(label: str):
    if label == "1:3":
        raise UnphraseableRow("the phonetizer refuses 1:3")
    return AYAT[label]


def _rows(labels: list[str | None]) -> list[dict]:
    return [
        {"split": "clean", "shard_file": "clean-00000-of-00001", "row": index,
         "filename_label": label}
        for index, label in enumerate(labels)
    ]


def _use(rows: list[dict], *, count: int | None = None, digest: str | None = None):
    return exposure.RowSetExposure(
        "0" * 40, {"text": "toy", "code": "toy"},
        len(rows) if count is None else count,
        tlog_pool.rows_digest(rows) if digest is None else digest,
    )


# --- the generator's refusals and counts ----------------------------------------------------------


def test_the_generator_refuses_rows_that_do_not_hash_to_the_stubs_rows_sha256():
    rows = _rows(["1:1", "1:2", None])
    other = _rows(["1:1", "1:2", None, "1:1"])
    with pytest.raises(ValueError, match="rows_sha256"):
        x2_text_prior.build(rows, _use(rows, digest=tlog_pool.rows_digest(other)), _reference_of_ayah)


def test_the_generator_refuses_rows_whose_count_is_not_the_stubs():
    rows = _rows(["1:1", "1:2", None])
    with pytest.raises(ValueError, match="count"):
        x2_text_prior.build(rows, _use(rows, count=4), _reference_of_ayah)


def test_the_artifact_is_bound_to_the_stub_and_states_both_row_counts():
    rows = _rows(["1:1", "1:1", "1:1", "1:2", None, None])
    use = _use(rows)

    artifact = x2_text_prior.build(rows, use, _reference_of_ayah)

    assert artifact["rows_sha256"] == use.rows_sha256
    assert (artifact["rows"], artifact["labelled_rows"], artifact["unlabelled_rows"]) == (6, 4, 2)


def test_an_unphraseable_ayah_is_listed_and_adds_nothing_rather_than_failing_the_build():
    rows = _rows(["1:1", "1:3", "1:3", "1:2"])

    artifact = x2_text_prior.build(rows, _use(rows), _reference_of_ayah)

    assert artifact["unphraseable_ayat"] == ["1:3"]
    assert artifact["labelled_rows"] == 4
    assert artifact["ambiguous_skeletons"] == [KT]


# --- the prior itself -----------------------------------------------------------------------------


def test_the_prior_counts_an_ayahs_words_once_per_row_that_names_it():
    rows = _rows(["1:1", "1:1", "1:1", "1:2", None, None])

    prior = x2_text_prior.priors(x2_text_prior.build(rows, _use(rows), _reference_of_ayah))

    assert isinstance(prior, TextPriors)
    assert prior.unigram[KT] == Counter({FATHA * 2: 3, DAMMA * 2: 1})
    assert prior.context[("^", KT, BR)] == Counter({FATHA * 2: 3})
    assert prior.context[("^", KT, LM)] == Counter({DAMMA * 2: 1})
    assert prior.ambiguous_skeletons == {KT}


def test_unlabelled_rows_add_nothing_to_the_prior():
    labelled = _rows(["1:1", "1:2"])
    padded = _rows(["1:1", "1:2", None, None, None])

    bare = x2_text_prior.build(labelled, _use(labelled), _reference_of_ayah)
    with_none = x2_text_prior.build(padded, _use(padded), _reference_of_ayah)

    for name in ("ambiguous_skeletons",):
        assert bare[name] == with_none[name]
    left, right = x2_text_prior.priors(bare), x2_text_prior.priors(with_none)
    assert left.unigram[KT] == right.unigram[KT]
    assert left.context[("^", KT, BR)] == right.context[("^", KT, BR)]


def test_the_artifact_is_independent_of_row_order():
    rows = _rows(["1:1", "1:2", "1:1", None])

    forward = x2_text_prior.build(rows, _use(rows), _reference_of_ayah)
    backward = x2_text_prior.build(rows[::-1], _use(rows), _reference_of_ayah)

    assert forward == backward


# --- the bytes ------------------------------------------------------------------------------------


def test_the_artifact_round_trips_as_deterministic_bytes_whatever_the_file_is_called(tmp_path):
    rows = _rows(["1:1", "1:2", None])
    artifact = x2_text_prior.build(rows, _use(rows), _reference_of_ayah)

    first = x2_text_prior.write_artifact(artifact, tmp_path / "one.json.gz")
    second = x2_text_prior.write_artifact(artifact, tmp_path / "two.json.gz")

    assert Path(first).read_bytes() == Path(second).read_bytes()
    assert x2_text_prior.read_artifact(first) == artifact


# --- the committed artifact -----------------------------------------------------------------------


def test_the_committed_artifact_is_bound_to_the_frozen_exposure_stub():
    stub = json.loads(STUB.read_text(encoding="utf-8"))

    artifact = x2_text_prior.read_artifact(x2_text_prior.ARTIFACT_PATH)

    assert artifact["rows_sha256"] == stub["rows_sha256"]
    assert artifact["rows"] == stub["count"] == 378_540


def test_the_committed_artifact_states_the_labelled_and_unlabelled_rows_the_brief_names():
    artifact = x2_text_prior.read_artifact(x2_text_prior.ARTIFACT_PATH)

    assert artifact["labelled_rows"] == 244_937
    assert artifact["unlabelled_rows"] == 133_603
    assert artifact["labelled_rows"] + artifact["unlabelled_rows"] == artifact["rows"]
    assert artifact["unphraseable_ayat"] == sorted(artifact["unphraseable_ayat"])


def test_the_committed_artifact_carries_the_ambiguous_skeletons_and_a_context_prior():
    artifact = x2_text_prior.read_artifact(x2_text_prior.ARTIFACT_PATH)

    prior = x2_text_prior.priors(artifact)

    assert artifact["ambiguous_skeletons"] == sorted(artifact["ambiguous_skeletons"])
    assert len(artifact["ambiguous_skeletons"]) > 1_000
    assert prior.ambiguous_skeletons == set(artifact["ambiguous_skeletons"])
    assert prior.context


def test_the_replay_refuses_a_v2_stub_that_disagrees_with_the_fresh_carve(tmp_path):
    source = TOOLS / "tadabur" / "exposure"
    for use in (exposure.TLOG_TRAINING, exposure.TLOG_TRAINING_V2):
        (tmp_path / f"{use}.rows.json").write_bytes(
            (source / f"{use}.rows.json").read_bytes())
    fresh_dir = tmp_path / "fresh"
    fresh_dir.mkdir()
    meta = json.loads((TOOLS / "tadabur" / "tlog" / "fresh" / "meta.json").read_text(
        encoding="utf-8"))
    meta["training_v2"]["rows_sha256"] = "0" * 64
    (fresh_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ValueError, match="fresh carve's"):
        x2_text_prior.training_v2(exposure_dir=tmp_path, fresh_dir=fresh_dir)


def test_the_replay_refuses_a_v2_stub_that_is_not_the_frozen_input(tmp_path):
    source = TOOLS / "tadabur" / "exposure"
    for use in (exposure.TLOG_TRAINING, exposure.TLOG_TRAINING_V2):
        (tmp_path / f"{use}.rows.json").write_bytes(
            (source / f"{use}.rows.json").read_bytes())
    fresh_dir = tmp_path / "fresh"
    fresh_dir.mkdir()
    meta = json.loads((TOOLS / "tadabur" / "tlog" / "fresh" / "meta.json").read_text(
        encoding="utf-8"))
    meta["training_v2"]["rows_sha256"] = "0" * 64
    (fresh_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    v2_path = tmp_path / f"{exposure.TLOG_TRAINING_V2}.rows.json"
    stub = json.loads(v2_path.read_text(encoding="utf-8"))
    stub["rows_sha256"] = "0" * 64
    v2_path.write_text(json.dumps(stub), encoding="utf-8")

    with pytest.raises(ValueError, match="x2_text_prior_references"):
        x2_text_prior.training_v2(exposure_dir=tmp_path, fresh_dir=fresh_dir)


@pytest.mark.slow
def test_the_committed_artifact_rebuilds_from_the_overlay_byte_for_byte(tmp_path):
    import os
    import sys

    sealed = ("/tlog/fresh/confirm", "/exposure/tlog.fresh.confirm",
              "/exposure/tlog.confirm", "/tlog/ident/confirm")
    state = {"active": True, "opened": []}

    def guard(event, args):
        if not state["active"] or event != "open" or not args:
            return
        path = args[0]
        if isinstance(path, (str, bytes, os.PathLike)):
            text = path.decode("utf-8", "ignore") if isinstance(path, bytes) else os.fspath(path)
            text = os.path.normpath(os.path.abspath(text)).replace("\\", "/")
            if any(part in text for part in sealed):
                state["opened"].append(text)
                raise PermissionError(f"sealed path opened: {text}")

    sys.addaudithook(guard)
    try:
        rows, use = x2_text_prior.training_v2()
        artifact = x2_text_prior.build(
            rows, use, x2_text_prior.whole_ayah_reference
        )
    finally:
        state["active"] = False

    assert state["opened"] == []
    rebuilt = x2_text_prior.write_artifact(artifact, tmp_path / "rebuilt.json.gz")

    assert Path(rebuilt).read_bytes() == x2_text_prior.ARTIFACT_PATH.read_bytes()
