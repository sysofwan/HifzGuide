"""Regression tests for selfcheck r1 S1.1-S1.5: the readout on inputs as untidy as the committed ones
(#348, PR 3a), written before the fix.

Locked: later turns may add tests but never weaken or rewrite these.

The synthetic runs of the first tests were too tidy: every worklist site answered and kept, a
site list that is exactly the recorded sites, a ``ship_a/sites.jsonl`` that is exactly the check
sites. ``verdict_readout_site_fixtures.Data(untidy=...)`` adds the mess the committed inputs have,
one part at a time (``A8_DROPPED``: ``unanswered``, ``unclear``, ``not_hafs``, ``unseen``;
``foreign_verdicts``, ``ship_a_sites_rows``, ``extension``, ``word_items``). Each part adds only
rows the registered populations leave out, so the readout of an untidy run is the readout of the
tidy run on every row it must not move. The record's counts and digests are the tidy ones.

Contract this file pins (amendment A8's procedure, ``freeze_a8``; ``freeze_calc.g2_n``)
------------------------------------------------------------------------------------
* **A8 lists (S1.1).** A worklist site is kept iff it has an owner verdict, is not excluded
  (``tadabur.exclusions``: here a verdict note denying Hafs), the verdict is not ``unclear`` and
  its clip is not in ``exposure.unseen_violations`` of the staged clips and the exposure registry.
  Verdicts on sites that are not on the worklist are ignored. The four lists, their digests and
  site counts are the kept sites'; the readout reads the inputs as the record names them (the
  synthetic checkout keeps them at the committed repo paths).
* **A8 h448 check (S1.2).** The checked sites are the kept A8 sites present in ``ship_a_sites``
  with a non-null ``h448_committed``; their count must be the record's ``a8.h448_check_sites``
  and only they are compared with h448's decode. ``unchecked_sites`` = the kept sites that are
  not checked. Rows of ``ship_a_sites`` for other sites move nothing.
* **A8 breakdowns (S1.3).** ``by_selector`` and ``shards_0_19`` tally the kept A8 sites only.
* **#341 sites (S1.4).** The registered sites are the first ``g2.n_mid_word`` mid-word sites of
  ``deliberate_sites`` in file order plus every final-wasl site; ``takes`` files hold exactly
  those. ``freeze_calc.g2_n`` over the take log must give ``n_mid_word`` (``ValueError`` naming
  ``n_mid_word`` otherwise), and a site list with fewer mid-word sites is a ``ValueError`` naming
  ``n_mid_word``.
* **X2 (S1.5; reported only).** ``models[m]["both_reached"]`` = ``{words, accuracy_pts,
  coverage_pts}`` over the words that model AND the verdict comparator (``X2_COMPARATOR``)
  reached (a word is unreached when the model's decode holds no vowel span for it): ``words``
  their number, ``accuracy_pts`` = 100 x correct / words, ``coverage_pts`` = 100 x words / every
  X2 word of the registered universe.
* **Strict JSON (S1.6, found while writing these).** Every key in the readout is a string: a panel
  item with no ``prescribed`` mark (the real draw has four ``kind == "word"`` items) must not
  put a ``None`` key in PER_MARK.
"""

from __future__ import annotations

import json

import pytest

from training import verdict_readout
from training import verdict_readout_site_fixtures as sfx
from training import verdict_sites

SITE_ROWS = ("G1", "G2", "X1", "X2", "S1", "S2", "S3", "S4", "A8", "FINAL_WASL", "NONE_STRATUM",
             "TASHKEEL_CELL")
NOT_MOVED_BY_A8_MESS = ("A8", "G2", "X1", "S1", "S3", "S4", "FINAL_WASL")


class Run:
    """A readout, or the error it raised, re-raised where the test reads it so that every test
    fails on its own rather than at a shared fixture."""

    def __init__(self, tmp_path, **kwargs):
        self._error = None
        self._out = None
        try:
            self._out = sfx.readout(tmp_path, **kwargs)
        except Exception as error:  # noqa: BLE001 - the point is to report whatever it was
            self._error = error

    @property
    def out(self) -> dict:
        if self._error is not None:
            raise self._error
        return self._out

    def row(self, name: str):
        return self.out["rows"][name]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    cache: dict = {}

    def run(*parts) -> Run:
        if parts not in cache:
            cache[parts] = Run(tmp_path_factory.mktemp("untidy"), knobs={"untidy": parts})
        return cache[parts]

    return run


@pytest.fixture(scope="module")
def tidy(runs):
    return runs()


def lists_of(run: Run) -> dict:
    return run.row("A8")["value"]["lists"]


# --- S1.1: A8's lists keep only what amendment A8 keeps ----------------------------------------


@pytest.mark.parametrize("reason", sorted(sfx.A8_DROPPED))
def test_a_worklist_site_that_a8_removes_is_not_on_any_list(runs, tidy, reason):
    got = runs(reason)
    assert got.row("A8")["status"] == "computed"
    assert got.row("A8")["value"] == tidy.row("A8")["value"]
    assert sum(entry["sites"] for entry in lists_of(got).values()) == 20


def test_verdicts_on_sites_off_the_worklist_are_ignored(runs, tidy):
    assert runs("foreign_verdicts").row("A8")["value"] == tidy.row("A8")["value"]


def test_every_way_of_leaving_the_lists_at_once(runs, tidy):
    everything = runs(*sfx.ALL_UNTIDY)
    for name in ("A8", "G2", "X1", "S4", "FINAL_WASL"):
        assert everything.row(name)["value"] == tidy.row(name)["value"], name


# --- S1.2: the h448 check is the kept sites present in ship_a_sites ---------------------------


def test_the_h448_check_counts_only_kept_sites_with_a_committed_result(runs, tidy):
    got = runs(*sfx.A8_DROPPED, "ship_a_sites_rows")
    value = got.row("A8")["value"]
    assert value["h448_check"] == {"checked": 16, "mismatches": 0}
    assert value["unchecked_sites"]["sites"] == sorted(
        sfx.a8_site_id(i) for i in (*sfx.P35, *sfx.BASE_ONLY))
    assert value == tidy.row("A8")["value"]


def test_a_kept_site_with_a_null_committed_result_is_unchecked_not_a_mismatch(runs):
    value = runs("ship_a_sites_rows").row("A8")["value"]
    assert sfx.a8_site_id(sfx.P35[0]) in value["unchecked_sites"]["sites"]
    assert value["h448_check"]["mismatches"] == 0


def test_h448_is_compared_only_on_the_checked_sites(runs, tmp_path):
    unchecked = sfx.a8_site_id(sfx.P35[0])

    def moved(files):
        for row in files[verdict_sites.SiteKey("ship_a", "h448", "")].rows:
            if row["site_id"] == unchecked:
                row["committed"] = "ظ"

    got = Run(tmp_path, knobs={"untidy": ("ship_a_sites_rows",)}, files_edit=moved)
    assert got.row("A8")["status"] == "computed"
    assert got.row("A8")["value"]["h448_check"] == {"checked": 16, "mismatches": 0}


def test_a_checked_site_whose_h448_result_moved_still_withholds_the_line(tmp_path):
    checked = sfx.a8_site_id(0)  # kept and checked

    def moved(files):
        for row in files[verdict_sites.SiteKey("ship_a", "h448", "")].rows:
            if row["site_id"] == checked:
                row["committed"] = "ظ"

    got = Run(tmp_path, knobs={"untidy": ("ship_a_sites_rows",)}, files_edit=moved)
    assert got.row("A8")["status"] == "not_yet_available"
    assert "h448" in got.row("A8")["reason"]


def test_a_checked_site_count_that_is_not_the_records_is_refused(tmp_path):
    def lost(inputs):
        rows = [json.loads(line) for line in inputs["ship_a_sites"].decode().splitlines()]
        gone = sfx.a8_site_id(0)
        inputs["ship_a_sites"] = sfx._jsonl([r for r in rows if r["site_id"] != gone])

    with pytest.raises(ValueError, match="h448_check_sites"):
        sfx.readout(tmp_path, knobs={"untidy": ("ship_a_sites_rows",)}, input_edit=lost)


# --- S1.3: the selector and shard breakdowns walk the kept sites ------------------------------


def test_the_breakdowns_tally_only_kept_sites_when_dropped_ones_sit_in_every_cell(runs, tidy):
    got = runs(*sfx.A8_DROPPED).row("A8")["value"]
    for selector, models in got["by_selector"].items():
        for model, tally in models.items():
            assert tally == tidy.row("A8")["value"]["by_selector"][selector][model]
    for model in sfx.MODELS:
        assert got["shards_0_19"][model] == tidy.row("A8")["value"]["shards_0_19"][model]
        assert got["shards_0_19"][model]["sites"] == 10  # kept sites with shard i * 2 < 20


# --- S1.4: the recorded sites are the first n_mid_word mid-word sites and every final-wasl one --


def test_a_site_list_longer_than_the_recorded_sites_reads_out_the_recorded_ones(runs, tidy):
    got = runs("extension")
    for name in ("G2", "X1", "S4", "FINAL_WASL"):
        assert got.row(name)["status"] == "computed", name
        assert got.row(name)["value"] == tidy.row(name)["value"], name


def test_a_take_for_a_site_past_n_mid_word_is_refused(tmp_path):
    def extra(files):
        rows = files[verdict_sites.SiteKey("takes", "base", "")].rows
        for row in [dict(r) for r in rows[:2]]:
            rows.append({**row, "site_id": "mid_word:60:500:700"})  # the first extension site

    with pytest.raises(ValueError, match="takes"):
        sfx.readout(tmp_path, knobs={"untidy": ("extension",)}, files_edit=extra)


def test_a_take_log_that_records_fewer_whole_sites_than_the_record_says_is_refused(tmp_path):
    recorded = [s for s in sfx.take_sites() if s["stratum"] == "mid_word"][-1]["site_id"]

    def unfinished(inputs):
        rows = [json.loads(line) for line in inputs["deliberate_take_log"].decode().splitlines()]
        for row in rows:
            if row["site_id"] == recorded and row["intent"] == "drop":
                row["kept"] = False
        inputs["deliberate_take_log"] = sfx._jsonl(rows)

    with pytest.raises(ValueError, match="n_mid_word"):
        sfx.readout(tmp_path, input_edit=unfinished)


def test_a_site_list_with_fewer_mid_word_sites_than_n_mid_word_is_refused(tmp_path):
    rows = [s for s in sfx.take_sites() if s["stratum"] == "mid_word"]
    dropped = {s["site_id"] for s in rows[-10:]}

    def short(inputs):
        for name in ("deliberate_sites", "deliberate_take_log"):
            kept = [json.loads(line) for line in inputs[name].decode().splitlines()]
            inputs[name] = sfx._jsonl([r for r in kept if r["site_id"] not in dropped])

    def without(files):
        for key, entry in files.items():
            if key.kind == "takes":
                entry.rows[:] = [r for r in entry.rows if r["site_id"] not in dropped]

    with pytest.raises(ValueError, match="n_mid_word"):
        sfx.readout(tmp_path, input_edit=short, files_edit=without)


# --- S1.5: X2's both-reached accuracy and coverage per model ----------------------------------

CUT = sfx.Data().world.words[3]


@pytest.fixture(scope="module")
def cut_run(tmp_path_factory):
    """One ambiguous word no model's decode reaches (verdict_readout_world's ``cut``)."""
    return Run(tmp_path_factory.mktemp("cut"), knobs={"world": {"cut": CUT}})


def reached_rows(model):
    world = sfx.Data({"world": {"cut": CUT}}).world
    stream = "checks_sukun_stripped" if model == "labels_sukun" else "checks"
    right = world.correct_words(model, stream)
    return [(word in right) for word in world.words if word != CUT], len(world.words)


@pytest.mark.parametrize("model", sfx.MODELS)
def test_x2_reports_both_reached_accuracy_and_coverage_against_the_comparator(cut_run, model):
    correct, total = reached_rows(model)
    got = cut_run.row("X2")["value"]["models"][model]["both_reached"]
    assert got == pytest.approx({
        "words": len(correct), "accuracy_pts": 100 * sum(correct) / len(correct),
        "coverage_pts": 100 * len(correct) / total})
    assert len(correct) == total - 1


def test_the_comparators_own_both_reached_line_is_its_own_reached_words(cut_run):
    comparator = verdict_readout.X2_COMPARATOR
    value = cut_run.row("X2")["value"]["models"][comparator]
    assert value["both_reached"]["accuracy_pts"] == pytest.approx(value["own_reached_accuracy_pts"])
    assert value["both_reached"]["coverage_pts"] == pytest.approx(value["coverage_pts"])


# --- the whole untidy run ---------------------------------------------------------------------


def test_an_untidy_run_reads_out_every_site_row(runs):
    got = runs(*sfx.ALL_UNTIDY)
    for name in SITE_ROWS:
        assert got.row(name)["status"] == "computed", name


def test_the_untidy_a8_mess_moves_no_other_row_than_the_ones_it_is_about(runs, tidy):
    got = runs(*sfx.A8_DROPPED, "foreign_verdicts", "ship_a_sites_rows")
    for name in NOT_MOVED_BY_A8_MESS:
        assert got.row(name)["value"] == tidy.row(name)["value"], name


def string_keys(node, path="rows") -> list[str]:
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


@pytest.mark.parametrize("parts", [(), ("word_items",)])
def test_the_readout_is_strict_json_with_string_keys_on_untidy_panel_items(runs, parts):
    out = runs(*parts).out
    assert string_keys(out) == []
    json.loads(json.dumps(out, sort_keys=True, allow_nan=False))


def test_word_items_with_no_prescribed_mark_are_in_no_s1_population(runs):
    got = runs("word_items")
    data = sfx.Data({"untidy": ("word_items",)})
    assert got.row("S1")["value"]["candidates"]["labels_sukun"]["population_n"] == (
        data.s1_population)
