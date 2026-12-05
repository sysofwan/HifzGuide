"""Acceptance tests for the owner truth panel's draw, phase 1 (#339).

Committed before ``tadabur.truth_panel`` exists and **locked**: later turns may add tests but never
weaken or rewrite these. Every test runs on a synthetic look slice (:mod:`tadabur.truth_panel_fixtures`,
shaped like #337's ``look.jsonl`` and ``meta.json``) with a test salt. No real tlog row is drawn, no
audio is read, no model is loaded, and no ``fresh.confirm.*`` manifest may be opened.

Contract this file pins (``tadabur.truth_panel``)
-------------------------------------------------
* ``STRATA = ("random", "teacher_flagged", "teacher_passed")``; ``PANEL_DIR`` is
  ``tools/tadabur/truth_panel``; ``AMENDMENT_PATH`` is ``docs/tlog-fresh-slices-amendment.md`` under
  the repository root.
* ``build_frame(look_rows, decodes, *, reference_of) -> list[dict]``. ``decodes`` maps a row key
  ``(split, shard_file, row)`` to the teacher's decode text; ``reference_of(row)`` returns
  ``(reference, word_offsets, tanween)`` for the row's clip (the caller owns the phonetizer). One item
  per mid-word sukun site (``sukun_reference.sukun_sites``, case ``MID_WORD`` only), per mid-word haraka
  site (a haraka on a consonant with a consonant of the same word after it) and per word that holds
  no such site, in row-key then reference order. An item is a dict with ``item_id`` (unique, at least 8 characters, a pure
  function of the row and the place), ``kind`` (``"site"`` or ``"word"``), ``question``
  (``listening_session.TASHKEEL_MODE`` for a site, ``word_sample.WORD_MODE`` for a word), the row's
  ``split``, ``shard_file``, ``row``, ``group_key`` and ``assigned_label``, ``reference``, ``teacher``
  (the clip's decode text), and ``reference_index`` + ``prescribed`` (``"sukun"``, ``"fatha"``,
  ``"damma"`` or ``"kasra"``) for a site or ``word_index`` for a word.
* ``draw_panel(frame, *, seed, sizes, is_flagged) -> dict``, the draw manifest. ``seed``, ``sizes``
  and ``is_flagged`` have **no defaults**: the sizes and the flag rule are the caller's (the dial's
  threshold is not set). ``sizes`` has exactly the three stratum names as keys, each a non-negative
  int; anything else is a ``ValueError``. ``is_flagged(item) -> bool`` is called with a frame item.
  The strata: ``teacher_flagged`` / ``teacher_passed`` partition the frame by ``is_flagged``;
  ``random`` is drawn from the whole frame, **at most one item per ``group_key``**. A stratum's
  *population* is its items (flagged, passed) or, for ``random``, the groups holding any item (its
  sampling units); ``drawn`` is ``min(size, population)`` and ``weight`` is ``population / drawn``
  (the Horvitz-Thompson weight; ``1.0`` when the stratum is taken whole). An item drawn in more than
  one stratum is in the manifest once and lists every membership.
  The manifest is ``{"seed", "sizes", "strata": {name: {"population", "drawn", "weight"}},
  "items": [{"item_id", "strata", "kind", "question", "split", "shard_file", "row", "group_key",
  "group_items"}, ...]}`` with ``items`` sorted by ``item_id``, ``strata`` the item's memberships in
  ``STRATA`` order and ``group_items`` the number of frame items in its group (a random item stands for
  that many).
* ``run_draw(out_dir, *, fresh_dir, decodes, reference_of, seed, sizes, is_flagged,
  allow_synthetic=False, amendment=AMENDMENT_PATH, repo=ROOT) -> dict``. The gate runs first: unless
  ``fresh_dir/meta.json``'s ``amendment_sha256`` equals ``tlog_fresh.require_approved_amendment(
  amendment, repo=repo)`` it raises ``ValueError`` and writes nothing; ``allow_synthetic=True`` skips
  the gate and marks the manifest ``"synthetic": true`` (a real run records ``false``). It reads only
  ``fresh_dir/look.jsonl`` and ``meta.json`` (never ``confirm.*``), builds the frame, draws, and writes
  ``out_dir/draw.json`` (the manifest above plus ``synthetic``, ``look_manifest_sha256`` and
  ``amendment_sha256``), ``out_dir/worklist.jsonl`` (the blind page's file, below) and
  ``out_dir/provenance.json`` (``training.lineage.write_provenance``, ``kind="label"``,
  ``source="tlog"``, the base teacher as the only parent). It returns the manifest.
* ``out_dir/worklist.jsonl``: one row per drawn item with ``id`` equal to the item's ``item_id`` (what
  the verdicts join on), and **no** stratum, weight, prescribed mark or teacher output.
* ``main(argv)``: ``draw --fresh-dir D --out-dir O [--allow-synthetic] ...``. The gate is the first
  thing it does after parsing, so no other argument is needed to reach it.
"""

from __future__ import annotations

import builtins
import inspect
import json
import subprocess
from pathlib import Path

import pytest

from tadabur import listening_session, tlog_fresh, tlog_ident, truth_panel
from tadabur import truth_panel_fixtures as fx
from tadabur.tlog_index import sha256_file
from tadabur.word_sample import WORD_MODE
from training import lineage

ROOT = Path(__file__).resolve().parents[2]
SEED = "test-seed-not-a-real-seed"
SIZES = {"random": 6, "teacher_flagged": 8, "teacher_passed": 8}
APPROVED = ("# Fresh slices\n\n**Status:** frozen 2026-12-01, owner-approved 2026-12-01 "
            "(https://github.com/sysofwan/HifzGuide/issues/258#issuecomment-1).\n\n"
            f"**Salt:** `{fx.CARVE_SALT}:`\n\nbody\n")


def _frame() -> list[dict]:
    return truth_panel.build_frame(fx.look_rows(), fx.decodes(), reference_of=fx.reference_of)


def _draw(frame=None, *, seed=SEED, sizes=None) -> dict:
    return truth_panel.draw_panel(_frame() if frame is None else frame, seed=seed,
                                  sizes=SIZES if sizes is None else sizes,
                                  is_flagged=fx.is_flagged)


@pytest.fixture
def frame() -> list[dict]:
    return _frame()


# --- the items and their questions --------------------------------------------------------------


def test_a_clip_yields_its_mid_word_sukun_and_haraka_sites_and_the_word_with_no_site(frame):
    clip = [item for item in frame if item["row"] == 4]
    sites = sorted((item["reference_index"], item["prescribed"]) for item in clip
                   if item["kind"] == "site")
    words = [item["word_index"] for item in clip if item["kind"] == "word"]

    assert sites == [(3, "fatha"), (5, "sukun"), (6, "kasra")]
    assert words == [0]  # the other word holds sites; waqf-final ب (index 8) is no item
    assert len(clip) == 4 and len(frame) == fx.CLIPS * 4


def test_a_sukun_or_haraka_site_asks_which_mark_and_any_other_item_the_word_question(frame):
    for item in frame:
        if item["kind"] == "site":
            assert item["question"] == listening_session.TASHKEEL_MODE
        else:
            assert (item["kind"], item["question"]) == ("word", WORD_MODE)


def test_only_mid_word_sukun_is_a_site_and_a_haraka_needs_a_letter_of_its_word_after_it():
    """A wasl-final sukun (the ل before the next word) and a haraka on a word's last letter are no
    sites: both would be drawn by a rule that took every sukun or every haraka."""
    reference, offsets = "قُل هُوَ", [0, 4, 8]
    rows = fx.look_rows()[:1]
    frame = truth_panel.build_frame(
        rows, {fx.key(rows[0]): reference},
        reference_of=lambda row: (reference, offsets, [False, False]))

    assert sorted((item["reference_index"], item["prescribed"]) for item in frame) == [
        (0, "damma"), (4, "damma")]
    assert {item["kind"] for item in frame} == {"site"}  # every word holds a site: no word item


def test_an_item_carries_its_clip_its_teacher_decode_and_a_stable_unique_id(frame):
    decodes = fx.decodes()
    by_row = {row["row"]: row for row in fx.look_rows()}
    for item in frame:
        row = by_row[item["row"]]
        assert item["teacher"] == decodes[fx.key(row)]
        assert item["reference"] == fx.REFERENCE
        assert (item["group_key"], item["assigned_label"]) == (row["group_key"],
                                                                row["assigned_label"])
    assert len({item["item_id"] for item in frame}) == len(frame)
    assert all(len(item["item_id"]) >= 8 for item in frame)  # long enough to say nothing by accident
    assert [item["item_id"] for item in _frame()] == [item["item_id"] for item in frame]


# --- the strata, the weights and the counts -----------------------------------------------------


def test_strata_are_named_in_one_place_and_the_manifest_keeps_the_seed_and_sizes():
    manifest = _draw()

    assert truth_panel.STRATA == ("random", "teacher_flagged", "teacher_passed")
    assert tuple(manifest["strata"]) == truth_panel.STRATA
    assert (manifest["seed"], manifest["sizes"]) == (SEED, SIZES)


def test_flagged_and_passed_partition_the_frame_by_the_rule_and_random_is_drawn_from_all_of_it(frame):
    manifest = _draw(frame)
    flagged = sum(1 for item in frame if fx.is_flagged(item))
    groups = len({item["group_key"] for item in frame})

    strata = manifest["strata"]
    assert strata["teacher_flagged"]["population"] == flagged == 14 * 4
    assert strata["teacher_passed"]["population"] == len(frame) - flagged == 26 * 4
    assert strata["random"]["population"] == groups == fx.CLIPS // 2
    members = {name: [item for item in manifest["items"] if name in item["strata"]]
               for name in truth_panel.STRATA}
    by_id = {item["item_id"]: item for item in frame}
    assert all(fx.is_flagged(by_id[item["item_id"]]) for item in members["teacher_flagged"])
    assert not any(fx.is_flagged(by_id[item["item_id"]]) for item in members["teacher_passed"])


def test_each_stratum_draws_its_size_and_weighs_population_over_drawn():
    strata = _draw()["strata"]

    for name, size in SIZES.items():
        assert strata[name]["drawn"] == size
        assert strata[name]["weight"] == pytest.approx(strata[name]["population"] / size)
    assert strata["random"]["weight"] == pytest.approx(20 / 6)


def test_the_manifest_lists_exactly_the_drawn_items_with_their_counts_per_stratum():
    manifest = _draw()

    for name in truth_panel.STRATA:
        listed = [item for item in manifest["items"] if name in item["strata"]]
        assert len(listed) == manifest["strata"][name]["drawn"]


def test_a_stratum_smaller_than_its_size_is_taken_whole_at_weight_one(frame):
    manifest = _draw(frame, sizes={"random": 500, "teacher_flagged": 500, "teacher_passed": 3})

    assert manifest["strata"]["random"]["drawn"] == fx.CLIPS // 2
    assert manifest["strata"]["teacher_flagged"] == {"population": 56, "drawn": 56, "weight": 1.0}
    assert manifest["strata"]["teacher_passed"]["drawn"] == 3


def test_a_random_item_is_alone_in_its_group_and_records_how_many_items_its_group_holds(frame):
    manifest = _draw(frame, sizes={"random": 500, "teacher_flagged": 0, "teacher_passed": 0})

    randoms = [item for item in manifest["items"] if "random" in item["strata"]]
    assert len({item["group_key"] for item in randoms}) == len(randoms) == 20
    assert {item["group_items"] for item in randoms} == {8}  # two clips of four items each


def test_an_item_drawn_in_two_strata_is_heard_once_and_lists_both(frame):
    manifest = _draw(frame, sizes={"random": 500, "teacher_flagged": 500, "teacher_passed": 0})

    ids = [item["item_id"] for item in manifest["items"]]
    assert len(set(ids)) == len(ids)
    by_id = {item["item_id"]: item for item in frame}
    both = [item for item in manifest["items"] if item["strata"] == ["random", "teacher_flagged"]]
    assert both and all(fx.is_flagged(by_id[item["item_id"]]) for item in both)
    # every random item that was flagged is in the flagged stratum too: nothing is lost to the overlap
    flagged_randoms = [item for item in manifest["items"]
                       if "random" in item["strata"] and fx.is_flagged(by_id[item["item_id"]])]
    assert all("teacher_flagged" in item["strata"] for item in flagged_randoms)
    assert len(ids) == 56 + sum(1 for item in manifest["items"] if item["strata"] == ["random"])


def test_the_draw_is_deterministic_and_independent_of_the_frames_order(frame):
    first = _draw(frame)

    assert _draw(_frame()) == first
    assert _draw(list(reversed(frame))) == first
    assert [item["item_id"] for item in first["items"]] == sorted(
        item["item_id"] for item in first["items"])


def test_a_different_seed_draws_a_different_panel(frame):
    first = {item["item_id"] for item in _draw(frame)["items"]}

    assert {item["item_id"] for item in _draw(frame, seed=SEED + "-2")["items"]} != first


def test_the_sizes_and_the_flag_rule_are_the_callers_with_no_defaults():
    parameters = inspect.signature(truth_panel.draw_panel).parameters

    for name in ("seed", "sizes", "is_flagged"):
        assert parameters[name].default is inspect.Parameter.empty


@pytest.mark.parametrize("sizes", [
    {"random": 6, "teacher_flagged": 8},
    {"random": 6, "teacher_flagged": 8, "teacher_passed": 8, "teacher_confirmed": 1},
    {"random": -1, "teacher_flagged": 8, "teacher_passed": 8},
    {"random": 6.5, "teacher_flagged": 8, "teacher_passed": 8},
])
def test_sizes_that_are_not_exactly_three_non_negative_ints_are_refused(frame, sizes):
    with pytest.raises(ValueError):
        _draw(frame, sizes=sizes)


# --- the gate: a real run needs a real #337 look slice ------------------------------------------


def _git(directory: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.com",
                    "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
                   cwd=directory, check=True, capture_output=True)


def _amendment_repo(tmp_path: Path, text: str = APPROVED) -> tuple[Path, Path]:
    repo = tmp_path / "gate-repo"
    (repo / "docs").mkdir(parents=True)
    _git(repo, "init", "-q")
    doc = repo / "docs" / "tlog-fresh-slices-amendment.md"
    doc.write_text(text, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "amendment")
    return repo, doc


def _run(tmp_path: Path, fresh_dir: Path, out: str = "panel", **overrides) -> dict:
    arguments = {"fresh_dir": fresh_dir, "decodes": fx.decodes(), "reference_of": fx.reference_of,
                 "seed": SEED, "sizes": SIZES, "is_flagged": fx.is_flagged, **overrides}
    return truth_panel.run_draw(tmp_path / out, **arguments)


def test_the_amendment_is_the_fresh_slices_one_in_the_repository_root():
    assert truth_panel.AMENDMENT_PATH == ROOT / "docs" / "tlog-fresh-slices-amendment.md"
    assert truth_panel.PANEL_DIR == Path(truth_panel.__file__).parent / "truth_panel"


def test_the_real_committed_look_slice_passes_the_gate_without_synthetic_mode():
    """#337's own artifacts: ``meta.json`` records the carve's normalized salt while the approved
    document's ``**Salt:**`` line carries the colon, and the gate binds the two through the
    carve's own check — the #339 real draw's entry condition, no synthetic mode."""
    meta = json.loads((tlog_fresh.FRESH_DIR / "meta.json").read_text(encoding="utf-8"))
    assert meta["salt"] + ":" == meta["doc_salt"] == meta["draw_prefix"]
    assert truth_panel._slice_amendment(
        tlog_fresh.FRESH_DIR, truth_panel.AMENDMENT_PATH, ROOT, False) == meta["amendment_sha256"]


def test_a_synthetic_look_slice_is_refused_without_the_explicit_test_flag(tmp_path):
    fresh = fx.write_fresh_dir(tmp_path / "fresh")
    repo, doc = _amendment_repo(tmp_path)  # approved and committed, but not the slice's amendment

    def forbidden(row):
        raise AssertionError("the draw read a row before the gate")

    with pytest.raises(ValueError, match="amendment"):
        _run(tmp_path, fresh, reference_of=forbidden, amendment=doc, repo=repo)
    assert not (tmp_path / "panel").exists()


@pytest.mark.parametrize("status", ["missing", "draft"])
def test_a_slice_whose_amendment_is_missing_or_not_approved_is_refused(tmp_path, status):
    fresh = fx.write_fresh_dir(tmp_path / "fresh")
    repo, doc = _amendment_repo(tmp_path, "# t\n\n**Status: DRAFT.**\n")
    if status == "missing":
        doc = repo / "docs" / "nowhere.md"
    with pytest.raises(ValueError):
        _run(tmp_path, fresh, amendment=doc, repo=repo)
    assert not (tmp_path / "panel").exists()


def test_a_slice_recording_another_amendment_than_the_approved_one_is_refused(tmp_path):
    repo, doc = _amendment_repo(tmp_path)
    fresh = fx.write_fresh_dir(tmp_path / "fresh", amendment_sha256="b" * 64)

    with pytest.raises(ValueError, match="amendment"):
        _run(tmp_path, fresh, amendment=doc, repo=repo)
    assert not (tmp_path / "panel").exists()


def test_a_slice_bound_to_the_approved_amendment_draws_and_is_not_marked_synthetic(tmp_path):
    repo, doc = _amendment_repo(tmp_path)
    fresh = fx.write_carved_fresh_dir(tmp_path / "fresh", amendment_sha256=sha256_file(doc))

    manifest = _run(tmp_path, fresh, amendment=doc, repo=repo)

    written = json.loads((tmp_path / "panel" / "draw.json").read_text(encoding="utf-8"))
    assert manifest["synthetic"] is False and written["synthetic"] is False
    assert written["amendment_sha256"] == sha256_file(doc)


def test_the_test_flag_draws_a_synthetic_slice_and_marks_the_manifest_synthetic(tmp_path):
    fresh = fx.write_fresh_dir(tmp_path / "fresh")

    manifest = _run(tmp_path, fresh, allow_synthetic=True)

    written = json.loads((tmp_path / "panel" / "draw.json").read_text(encoding="utf-8"))
    assert manifest["synthetic"] is True and written["synthetic"] is True


def test_the_cli_refuses_a_synthetic_slice_before_it_reads_anything_else(tmp_path):
    fresh = fx.write_fresh_dir(tmp_path / "fresh")
    out = tmp_path / "panel"

    with pytest.raises(ValueError, match="amendment"):
        truth_panel.main(["draw", "--fresh-dir", str(fresh), "--out-dir", str(out)])
    assert not out.exists()


# --- what is written ----------------------------------------------------------------------------


@pytest.fixture
def written(tmp_path):
    fresh = fx.write_fresh_dir(tmp_path / "fresh")
    manifest = _run(tmp_path, fresh, allow_synthetic=True)
    return tmp_path / "panel", fresh, manifest


def test_the_draw_manifest_is_written_with_its_inputs_cited(written):
    panel, fresh, manifest = written

    on_disk = json.loads((panel / "draw.json").read_text(encoding="utf-8"))

    assert on_disk == json.loads(json.dumps(manifest))
    assert on_disk["strata"]["random"]["population"] == fx.CLIPS // 2
    assert on_disk["look_manifest_sha256"] == sha256_file(fresh / "look.jsonl")
    assert on_disk["amendment_sha256"] == fx.SYNTHETIC_AMENDMENT_SHA256


def test_the_draw_is_reproducible_byte_for_byte(tmp_path):
    fresh = fx.write_fresh_dir(tmp_path / "fresh")
    names = ("draw.json", "worklist.jsonl")
    _run(tmp_path, fresh, "first", allow_synthetic=True)
    _run(tmp_path, fresh, "second", allow_synthetic=True)

    for name in names:
        assert (tmp_path / "first" / name).read_bytes() == (tmp_path / "second" / name).read_bytes()


def test_the_worklist_holds_one_blind_row_per_drawn_item_under_its_item_id(written):
    panel, _, manifest = written

    text = (panel / "worklist.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines()]

    assert sorted(row["id"] for row in rows) == [item["item_id"] for item in manifest["items"]]
    for secret in ("random", "teacher", "flagged", "passed", "weight", "stratum", "prescribed",
                   fx.TEACHER_SENTINEL):
        assert secret not in text


def test_the_provenance_names_only_the_base_teacher_and_is_clean(written):
    panel, _, _ = written

    record = json.loads((panel / lineage.FILENAME).read_text(encoding="utf-8"))

    assert (record["kind"], record["source"]) == ("label", "tlog")
    assert record["parents"] == [lineage.base_parent(tlog_ident.BASE_REVISION)]
    assert lineage.forbidden_hits(record) == []


def test_the_draw_never_opens_a_sealed_confirm_manifest(tmp_path, monkeypatch):
    fresh = fx.write_fresh_dir(tmp_path / "fresh")
    opened: list[str] = []
    real_open = builtins.open

    def spy(file, *args, **kwargs):
        opened.append(str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy)
    for method in ("read_text", "read_bytes", "open"):
        original = getattr(Path, method)

        def recorded(self, *args, __original=original, **kwargs):
            opened.append(str(self))
            return __original(self, *args, **kwargs)

        monkeypatch.setattr(Path, method, recorded)

    _run(tmp_path, fresh, allow_synthetic=True)

    assert any(name.endswith("look.jsonl") for name in opened)  # the spy sees reads
    assert not [name for name in opened if "confirm" in name]


# --- the CLI's real inputs: the fresh decode tree joined to the ident tree ---------------------


def _write_tree(directory: Path, rows: list[dict], *, decoded: bool = False,
                data_slices: list[dict] | None = None) -> Path:
    """A fresh role's tree the way ``tlog_pool.write_trees`` lays it out."""
    import gzip

    from tadabur import tlog_fresh, tlog_pool
    from training import lineage

    path = Path(directory) / tlog_fresh.FRESH_ROLES[0] / "clean.jsonl.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if decoded:
        (path.parent / "meta.json").write_text(json.dumps(
            {"model": tlog_pool.BASE_MODEL, "revision": tlog_pool.BASE_REVISION}),
            encoding="utf-8")
    else:
        lineage.write_provenance(
            Path(directory), kind="label", source="tlog",
            parents=[lineage.base_parent(tlog_ident.BASE_REVISION)], label_files=[path],
            data_slices=data_slices or [])
    return Path(directory)


def _keyed(row: dict, **fields) -> dict:
    return {"split": row["split"], "shard_file": row["shard_file"], "row": row["row"],
            "audio_sha256": row["audio_sha256"], **fields}


def _stub_phonetizer(monkeypatch) -> None:
    """The reference provider's phonetizer, on the synthetic two-word reference."""
    from tadabur import listening_session, waqf_segments

    monkeypatch.setattr(waqf_segments, "uthmani_words",
                        lambda label: [fx.REFERENCE.split()[0], fx.REFERENCE.split()[1]])
    monkeypatch.setattr(waqf_segments, "hafs_segment_reference",
                        lambda: lambda words: (fx.REFERENCE, list(fx.OFFSETS)))
    monkeypatch.setattr(listening_session, "uthmani_tanween",
                        lambda: lambda label: list(fx.TANWEEN))


def _cli_draw(tmp_path: Path, fresh: Path, decodes_dir: Path, ident_dir: Path) -> dict:
    truth_panel.main([
        "draw", "--fresh-dir", str(fresh), "--out-dir", str(tmp_path / "panel"),
        "--decodes-dir", str(decodes_dir), "--ident-dir", str(ident_dir),
        "--allow-synthetic", "--seed", SEED, "--random", "4", "--teacher-flagged", "4",
        "--teacher-passed", "4", "--flag-rule", "teacher-decode-mismatch"])
    return json.loads((tmp_path / "panel" / "draw.json").read_text(encoding="utf-8"))


def test_the_cli_draws_from_the_fresh_decode_tree_joined_to_the_ident_tree(tmp_path, monkeypatch):
    fresh = fx.write_fresh_dir(tmp_path / "fresh")
    decodes = fx.decodes()
    _stub_phonetizer(monkeypatch)
    decodes_dir = _write_tree(tmp_path / "decodes", [
        _keyed(row, spans=decodes[fx.key(row)]) for row in fx.look_rows()], decoded=True)
    ident_dir = _write_tree(tmp_path / "ident", [
        _keyed(row, assigned_label=row["assigned_label"], word_from=1, word_to=2,
               straddles=False) for row in fx.look_rows()],
        data_slices=[{"path": str(decodes_dir / "fresh.look" / "clean.jsonl.gz"),
                      "sha256": sha256_file(decodes_dir / "fresh.look" / "clean.jsonl.gz")}])

    manifest = _cli_draw(tmp_path, fresh, decodes_dir, ident_dir)

    assert manifest["synthetic"] is True and manifest["items"]
    assert manifest["skipped"] == {}
    for item in manifest["items"]:
        row = next(row for row in fx.look_rows() if row["row"] == item["row"])
        assert item["teacher"] == decodes[fx.key(row)]  # the decode tree's spans, joined
    worklist = [json.loads(line) for line in
                (tmp_path / "panel" / "worklist.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sorted(row["id"] for row in worklist) == sorted(
        item["item_id"] for item in manifest["items"])


def test_the_cli_skips_the_rows_the_panel_cannot_phrase_and_counts_them(tmp_path, monkeypatch):
    fresh = fx.write_fresh_dir(tmp_path / "fresh")
    rows = fx.look_rows()
    rows[0]["straddles"] = True
    rows[1]["assigned_label"] = None
    (fresh / "look.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8")
    decodes = {fx.key(row): fx.decodes()[fx.key(row)] for row in rows if row["row"] != 2}
    _stub_phonetizer(monkeypatch)
    decodes_dir = _write_tree(tmp_path / "decodes", [
        _keyed(row, spans=decodes.get(fx.key(row))) for row in rows], decoded=True)
    ident_dir = _write_tree(tmp_path / "ident", [
        _keyed(row, assigned_label=row["assigned_label"], word_from=1, word_to=2,
               straddles=row["straddles"]) for row in rows],
        data_slices=[{"path": str(decodes_dir / "fresh.look" / "clean.jsonl.gz"),
                      "sha256": sha256_file(decodes_dir / "fresh.look" / "clean.jsonl.gz")}])

    manifest = _cli_draw(tmp_path, fresh, decodes_dir, ident_dir)

    assert manifest["skipped"] == {"no_ayah": 1, "not_decoded": 1, "straddles": 1}
    assert {item["row"] for item in manifest["items"]}.isdisjoint({0, 1, 2})


def test_a_row_the_phonetizer_refuses_is_skipped_and_counted(tmp_path, monkeypatch):
    from tadabur import waqf_segments

    fresh = fx.write_fresh_dir(tmp_path / "fresh")
    rows = fx.look_rows()
    refused = rows[0]["assigned_label"]

    def realized(words):
        if words[0] == refused:
            raise ValueError("outside the phonetizer's alphabet")
        return fx.REFERENCE, list(fx.OFFSETS)

    monkeypatch.setattr(waqf_segments, "uthmani_words", lambda label: [label, "ك"])
    monkeypatch.setattr(waqf_segments, "hafs_segment_reference", lambda: realized)
    monkeypatch.setattr(listening_session, "uthmani_tanween",
                        lambda: lambda label: list(fx.TANWEEN))
    decodes = fx.decodes()
    decodes_dir = _write_tree(tmp_path / "decodes", [
        _keyed(row, spans=decodes[fx.key(row)]) for row in rows], decoded=True)
    ident_dir = _write_tree(tmp_path / "ident", [
        _keyed(row, assigned_label=row["assigned_label"], word_from=1, word_to=2,
               straddles=False) for row in rows],
        data_slices=[{"path": str(decodes_dir / "fresh.look" / "clean.jsonl.gz"),
                      "sha256": sha256_file(decodes_dir / "fresh.look" / "clean.jsonl.gz")}])

    manifest = _cli_draw(tmp_path, fresh, decodes_dir, ident_dir)

    refused_rows = {row["row"] for row in rows if row["assigned_label"] == refused}
    assert manifest["skipped"] == {"unphraseable": len(refused_rows)}
    assert {item["row"] for item in manifest["items"]}.isdisjoint(refused_rows)


# --- an empty panel is refused ----------------------------------------------------------------


def test_a_draw_that_selects_no_items_is_refused(frame):
    no_items = {"random": 0, "teacher_flagged": 0, "teacher_passed": 0}

    with pytest.raises(ValueError):
        _draw(frame, sizes=no_items)


def test_a_frame_with_no_items_is_refused():
    with pytest.raises(ValueError):
        truth_panel.draw_panel([], seed=SEED, sizes=SIZES, is_flagged=fx.is_flagged)


# --- the real gate authenticates the slice's producer, not just its meta -----------------------


def test_a_copied_approved_hash_without_the_slice_producer_is_refused(tmp_path):
    repo, doc = _amendment_repo(tmp_path)
    fresh = fx.write_fresh_dir(tmp_path / "fresh", amendment_sha256=sha256_file(doc))
    # the test-salt fixture writes no producer record: the hash alone is not a slice
    with pytest.raises(ValueError, match="producer"):
        _run(tmp_path, fresh, amendment=doc, repo=repo)
    assert not (tmp_path / "panel").exists()


def test_a_renamed_salt_does_not_make_a_test_slice_real(tmp_path):
    repo, doc = _amendment_repo(tmp_path)
    fresh = fx.write_carved_fresh_dir(tmp_path / "fresh", amendment_sha256=sha256_file(doc))
    meta = json.loads((fresh / "meta.json").read_text(encoding="utf-8"))
    meta["salt"] = "test-salt-not-a-real-salt"  # the provenance still records the carve's own
    (fresh / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ValueError, match="salt"):
        _run(tmp_path, fresh, amendment=doc, repo=repo)
    assert not (tmp_path / "panel").exists()


def test_a_slice_whose_look_rows_are_not_the_carve_s_draws_is_refused(tmp_path):
    repo, doc = _amendment_repo(tmp_path)
    fresh = fx.write_carved_fresh_dir(tmp_path / "fresh", amendment_sha256=sha256_file(doc))
    rows = [json.loads(line) for line in
            (fresh / "look.jsonl").read_text(encoding="utf-8").splitlines()]
    rows[0]["u"] = rows[0]["u"] + 1
    (fresh / "look.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")

    with pytest.raises(ValueError, match="digest|salted draw"):
        _run(tmp_path, fresh, amendment=doc, repo=repo)


TEST_SALT = "test-salt-not-a-real-salt"


def test_a_consistently_carved_test_salt_slice_is_only_a_synthetic_draw(tmp_path):
    """Correct salted draws and a matching record prove the rows follow the salt, not that
    the salt is real: a test salt refuses even when meta, amendment and rows agree."""
    repo, doc = _amendment_repo(tmp_path, APPROVED.replace(fx.CARVE_SALT, TEST_SALT))
    fresh = fx.write_carved_fresh_dir(tmp_path / "fresh", amendment_sha256=sha256_file(doc),
                                      salt=TEST_SALT)

    with pytest.raises(ValueError, match="test salt"):
        _run(tmp_path, fresh, amendment=doc, repo=repo)
    assert not (tmp_path / "panel").exists()

    manifest = _run(tmp_path, fresh, amendment=doc, repo=repo, allow_synthetic=True)
    assert manifest["synthetic"] is True and manifest["items"]


def test_an_approved_amendment_without_a_salt_line_is_refused(tmp_path):
    """A real draw is bound to the approved carve's own ``**Salt:**`` line."""
    text = APPROVED.replace(f"**Salt:** `{fx.CARVE_SALT}:`\n\n", "")
    repo, doc = _amendment_repo(tmp_path, text)
    fresh = fx.write_carved_fresh_dir(tmp_path / "fresh", amendment_sha256=sha256_file(doc))

    with pytest.raises(ValueError, match="Salt"):
        _run(tmp_path, fresh, amendment=doc, repo=repo)


# --- the supplied trees must be the pinned base teacher's --------------------------------------


def _cli_args(tmp_path: Path, fresh: Path, decodes_dir: Path, ident_dir: Path,
              rule: str = "teacher-decode-mismatch") -> list[str]:
    return ["draw", "--fresh-dir", str(fresh), "--out-dir", str(tmp_path / "panel"),
            "--decodes-dir", str(decodes_dir), "--ident-dir", str(ident_dir),
            "--allow-synthetic", "--seed", SEED, "--random", "4", "--teacher-flagged", "4",
            "--teacher-passed", "4", "--flag-rule", rule]


def _trees(tmp_path: Path) -> tuple[Path, Path]:
    from tadabur import tlog_fresh
    from tadabur.tlog_index import sha256_file

    decodes = fx.decodes()
    decodes_dir = _write_tree(tmp_path / "decodes", [
        _keyed(row, spans=decodes[fx.key(row)]) for row in fx.look_rows()], decoded=True)
    tree = decodes_dir / tlog_fresh.FRESH_ROLES[0] / "clean.jsonl.gz"
    ident_dir = _write_tree(tmp_path / "ident", [
        _keyed(row, assigned_label=row["assigned_label"], word_from=1, word_to=2,
               straddles=False) for row in fx.look_rows()],
        data_slices=[{"path": str(tree), "sha256": sha256_file(tree)}])
    return decodes_dir, ident_dir


def test_the_cli_refuses_a_decode_tree_that_is_not_the_base_teacher(tmp_path, monkeypatch):
    fresh = fx.write_fresh_dir(tmp_path / "fresh")
    _stub_phonetizer(monkeypatch)
    decodes_dir, ident_dir = _trees(tmp_path)
    (decodes_dir / "fresh.look" / "meta.json").write_text(json.dumps(
        {"model": "r3_candidate_ema", "revision": "x"}), encoding="utf-8")

    with pytest.raises(ValueError, match="base teacher"):
        truth_panel.main(_cli_args(tmp_path, fresh, decodes_dir, ident_dir))
    assert not (tmp_path / "panel").exists()


def test_the_cli_refuses_an_ident_tree_without_a_producer_record(tmp_path, monkeypatch):
    fresh = fx.write_fresh_dir(tmp_path / "fresh")
    _stub_phonetizer(monkeypatch)
    decodes_dir, ident_dir = _trees(tmp_path)
    (ident_dir / lineage.FILENAME).unlink()

    with pytest.raises(ValueError, match="producer record"):
        truth_panel.main(_cli_args(tmp_path, fresh, decodes_dir, ident_dir))
    assert not (tmp_path / "panel").exists()


def test_the_cli_requires_the_fresh_ident_tree_argument(tmp_path, monkeypatch):
    fresh = fx.write_fresh_dir(tmp_path / "fresh")
    _stub_phonetizer(monkeypatch)
    decodes_dir, ident_dir = _trees(tmp_path)
    arguments = _cli_args(tmp_path, fresh, decodes_dir, ident_dir)
    del arguments[arguments.index("--ident-dir"):arguments.index("--ident-dir") + 2]

    with pytest.raises(SystemExit):
        truth_panel.main(arguments)


def test_a_plugin_flag_rule_partitions_one_clips_items(tmp_path, monkeypatch):
    fresh = fx.write_fresh_dir(tmp_path / "fresh")
    _stub_phonetizer(monkeypatch)
    decodes_dir, ident_dir = _trees(tmp_path)
    arguments = _cli_args(tmp_path, fresh, decodes_dir, ident_dir,
                          rule="tadabur.truth_panel_fixtures:is_flagged_site")
    arguments[arguments.index("--teacher-flagged") + 1] = "500"

    truth_panel.main(arguments)

    manifest = json.loads((tmp_path / "panel" / "draw.json").read_text(encoding="utf-8"))
    flagged = [item for item in manifest["items"] if "teacher_flagged" in item["strata"]]
    passed = [item for item in manifest["items"] if "teacher_passed" in item["strata"]]
    assert manifest["flag_rule"] == "tadabur.truth_panel_fixtures:is_flagged_site"
    assert flagged and all(item["reference_index"] == 5 for item in flagged)
    assert any(item["row"] in {flagged_item["row"] for flagged_item in flagged}
               for item in passed)  # the same clip holds passed items too


# --- the supplied trees must be bound to the fresh slice, file by file -------------------------


def _rewrite_tree(path: Path, rows: list[dict]) -> None:
    import gzip

    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_a_substituted_decode_file_is_refused(tmp_path):
    decodes_dir, ident_dir = _trees(tmp_path)
    tree = decodes_dir / "fresh.look" / "clean.jsonl.gz"
    import gzip

    with gzip.open(tree, "rt", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    rows[0]["spans"] = fx.TEACHER_SENTINEL
    _rewrite_tree(tree, rows)

    with pytest.raises(ValueError, match="decode file"):
        truth_panel._look_inputs(decodes_dir, ident_dir, fx.look_rows(), {})


def test_a_clean_ident_tree_the_fresh_producer_does_not_bind_is_refused(tmp_path):
    repo, doc = _amendment_repo(tmp_path)
    fresh = fx.write_carved_fresh_dir(tmp_path / "fresh", amendment_sha256=sha256_file(doc))
    decodes_dir, ident_dir = _trees(tmp_path)
    look_rows = [json.loads(line) for line in
                 (fresh / "look.jsonl").read_text(encoding="utf-8").splitlines()]
    bound = truth_panel._bound_label_files(fresh, repo)

    with pytest.raises(ValueError, match="fresh slice's producer"):
        truth_panel._look_inputs(decodes_dir, ident_dir, look_rows, bound)


# --- recorded inputs resolve by one path convention --------------------------------------------


def test_a_recorded_input_resolves_from_the_repository_root(tmp_path):
    """Decision 7: an in-repo entry is repository-relative; a file outside the checkout is
    recorded as the absolute path it resolved to, never as a bare relative one."""
    recorded = "tools/tadabur/truth_panel.py"

    assert truth_panel._path_at(recorded, ROOT) == (ROOT / recorded).resolve()
    assert truth_panel._path_at(str(tmp_path / "decodes"), ROOT) == (tmp_path / "decodes").resolve()


def test_the_identification_producer_binds_relative_decode_inputs(tmp_path, monkeypatch):
    """R3.2: identify launched from another directory records its decode inputs absolutely, so
    the panel's reader binds them instead of looking under the ident tree."""
    from tadabur import tlog_fresh, tlog_pool

    role = tlog_fresh.FRESH_ROLES[0]
    fresh = fx.write_carved_fresh_dir(tmp_path / "fresh", amendment_sha256="a" * 64)
    look_rows = [json.loads(line) for line in
                 (fresh / "look.jsonl").read_text(encoding="utf-8").splitlines()]
    decodes = fx.decodes()
    decodes_dir = _write_tree(tmp_path / "decodes",
                              [_keyed(row, spans=decodes[fx.key(row)]) for row in look_rows],
                              decoded=True)
    tlog_fresh.write_shard([], decodes_dir / role / "unclean.jsonl.gz")
    carve_dir = tmp_path / "carve"
    for name in tlog_fresh.FRESH_ROLES:
        tlog_fresh.write_shard(look_rows if name == role else [],
                               carve_dir / f"{name}.jsonl.gz")
    monkeypatch.setattr(tlog_ident, "load_identifier", lambda: (None, None, 1))
    monkeypatch.setattr(tlog_pool, "identified_trees",
                        lambda rows_by_population, **_: {
                            name: {"clean": [dict(row) for row in rows], "unclean": []}
                            for name, rows in rows_by_population.items()})
    monkeypatch.chdir(tmp_path)
    ident_dir = tmp_path / "ident"

    tlog_fresh.identify(carve_dir=carve_dir, decodes_dir=Path("decodes"), out_dir=ident_dir,
                        roles=(role,))

    record = json.loads((ident_dir / lineage.FILENAME).read_text(encoding="utf-8"))
    recorded = [Path(entry["path"]) for entry in record["data_slices"] if "path" in entry]
    assert recorded and all(path.is_absolute() for path in recorded)
    citations = truth_panel._checked_inputs(Path("decodes"), ident_dir, role, look_rows, {},
                                           repo=ROOT)
    assert {entry["role"] for entry in citations} == {f"{role}.decodes", f"{role}.ident",
                                                      f"{role}.decode-meta"}
