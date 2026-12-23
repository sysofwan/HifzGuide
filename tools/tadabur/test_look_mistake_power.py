"""G1's power check for #381 (amendment 1, A3): x, n, the two SEs, P(m) and the stop verdict.

Committed before ``tadabur/look_mistake_power.py`` exists and **locked**: later turns may add tests
but never weaken or rewrite these.

The check reads three inputs only: base's and h448's grades (the draw's ``key.jsonl``) and the
owner's verdicts. Its contract (``tadabur.look_mistake_power``)
-------------------------------------------------------------
* ``power_check(key, verdicts) -> dict``: ``key`` is ``key.jsonl``'s rows (exactly the committed
  key fields: ``id, stratum, rank, key, word, window_index, weight, pi, group_key, base, h448``),
  ``verdicts`` is ``s5_score.read_verdicts``' ``{id: row}``. A confirmed mistake is verdict
  ``mistake``. G1's cells are consonant, shaddah, skipped and unrecorded. The report holds:

  - ``n``, ``x``: confirmed mistakes in G1's cells, and those h448 retained (its ``flagged``
    field; a word h448 did not grade is not retained);
  - ``retention``: the HT ratio over G1's cells (``look_mistake_draw.catch_retention``), ``None``
    when ``n`` is 0;
  - ``se_bootstrap``: the SE of ``retention`` over ``replicates`` (10,000) bootstrap replicates
    that resample the answered words *within their HT cell*, each cell keeping its key weight;
    ``undefined_replicates`` counts replicates with no mistake (no ratio), which the SE leaves
    out;
  - ``se_binomial`` = sqrt(p(1 - p) / n) at p = (x + 1) / (n + 2); ``se`` = the larger of the two;
  - ``p10``, ``p15`` = Phi(m / se - 1.96) at m = 0.10 and 0.15 (probabilities in [0, 1]);
  - ``stop``: ``p15 >= 0.85`` and ``n >= 30`` and ``block_boundary``;
  - ``block_boundary``: every id of the supplied key is answered; ``answered`` and ``drawn`` count
    the answered ids and the key's ids;
  - ``h448_ungraded_mistakes``: confirmed G1-cell mistakes h448 did not grade;
  - ``tashkeel`` and ``none``: ``{"answered", "mistakes", "retained"}`` beside it, counted in none
    of ``n``, ``x``, the SEs or the P values.

  With ``n == 0`` or an undefined or non-finite SE, ``se``, ``p10`` and ``p15`` are ``None`` and
  ``stop`` is ``False``: no NaN or infinity is ever reported. A verdict for an id outside the key,
  and a key row with a field outside the committed set (another model's grade), are ``ValueError``.
* ``check_draw(draw_dir, verdicts_path) -> dict``: ``power_check`` over a committed draw's
  ``key.jsonl`` and a verdicts file, plus ``grading_commit`` (the draw's Muraja commit). It
  verifies every input digest first: ``draw.json``'s ``allocation_sha256`` against
  ``allocation.json``, ``provenance.json``'s ``label_files`` against the files, and the key's
  base and h448 grades against the committed frame. Any mismatch is ``ValueError``. A missing
  verdicts file is no verdicts.
* ``format_report(report) -> str``: the text a person reads; it says "not a block boundary" for a
  partial file and never prints NaN.
* ``main(argv)``: ``--draw-dir`` (default the frozen draw), ``--verdicts``, ``--models`` (base and
  h448 only), ``--json``. It prints aggregates only: no id, no per-snip grade, no filename.
"""

from __future__ import annotations

import json
import math
import re
import shutil
from itertools import count
from pathlib import Path
from statistics import NormalDist

import pytest

from tadabur import look_mistake_power as power
from tadabur.look_mistake_draw import HEADLINE_STRATA
from tadabur.tlog_index import read_jsonl

DIR = Path(__file__).resolve().parent / "look_mistake"
CONSONANT, SHADDAH, SKIPPED, TASHKEEL, UNRECORDED = (
    "base_flagged:consonant", "base_flagged:shaddah", "base_flagged:skipped",
    "base_flagged:tashkeel", "base_flagged:unrecorded")
NONE = "none"
G1_CELLS = (CONSONANT, SHADDAH, SKIPPED, UNRECORDED)
KEY_FIELDS = {"id", "stratum", "rank", "key", "word", "window_index", "weight", "pi", "group_key",
              "base", "h448"}
H448 = {"flagged": {"causes": ["other_consonant"], "flagged": True, "graded": True},
        "passed": {"causes": [], "flagged": False, "graded": True},
        "ungraded": {"causes": [], "flagged": False, "graded": False}}
NORMAL = NormalDist()


# --- a synthetic draw -------------------------------------------------------------------------
def cell(population: int, *, caught=0, missed=0, ungraded=0, correct=0, unclear=0) -> tuple:
    """A cell's population and its drawn words as ``(verdict, h448 outcome)``.

    ``caught`` mistakes h448 still flags, ``missed`` it passes, ``ungraded`` it did not grade.
    """
    words = ([("mistake", "flagged")] * caught + [("mistake", "passed")] * missed
             + [("mistake", "ungraded")] * ungraded + [("correct", "passed")] * correct
             + [("unclear", "passed")] * unclear)
    return population, words


def build_draw(cells: dict[str, tuple]) -> tuple[list[dict], dict[str, dict]]:
    """The key rows and the verdicts (all answered) of a draw over ``cells``."""
    serial, key, verdicts = count(), [], {}
    for stratum, (population, words) in cells.items():
        for rank, (verdict, outcome) in enumerate(words):
            ident = f"{next(serial):016x}"
            key.append({
                "id": ident, "stratum": stratum, "rank": rank, "key": f"clean:shard:{ident}",
                "word": rank, "window_index": 0, "weight": population / len(words),
                "pi": len(words) / population, "group_key": f"g{ident}.flac",
                "base": {"causes": [] if stratum == NONE else ["other_consonant"],
                         "flagged": stratum != NONE, "graded": True},
                "h448": dict(H448[outcome])})
            verdicts[ident] = {"id": ident, "verdict": verdict,
                               "kinds": ["letter"] if verdict == "mistake" else [],
                               "sub_reason": None, "whole_played": False, "note": ""}
    return key, verdicts


def ht_retention(key: list[dict], verdicts: dict) -> float:
    """HT retention over G1's cells, from the definition."""
    caught = total = 0.0
    for row in key:
        if row["stratum"] in G1_CELLS and verdicts[row["id"]]["verdict"] == "mistake":
            total += row["weight"]
            caught += row["weight"] * row["h448"]["flagged"]
    return caught / total


def delta_se(key: list[dict], verdicts: dict) -> float:
    """The linearised SE of the within-cell bootstrap of the HT ratio, over all answered words."""
    ratio = ht_retention(key, verdicts)
    mass = sum(row["weight"] for row in key
               if row["stratum"] in G1_CELLS and verdicts[row["id"]]["verdict"] == "mistake")
    variance = 0.0
    for stratum in G1_CELLS:
        rows = [row for row in key if row["stratum"] == stratum]
        if not rows:
            continue
        z = [(verdicts[row["id"]]["verdict"] == "mistake") * (row["h448"]["flagged"] - ratio)
             for row in rows]
        mean = sum(z) / len(z)
        spread = sum((value - mean) ** 2 for value in z) / len(z)
        variance += rows[0]["weight"] ** 2 * len(rows) * spread
    return math.sqrt(variance) / mass


def binomial_se(x: int, n: int) -> float:
    p = (x + 1) / (n + 2)
    return math.sqrt(p * (1 - p) / n)


def probability(margin: float, se: float) -> float:
    return NORMAL.cdf(margin / se - 1.96)


#: A spread of weights and outcomes in all four cells: the bootstrap's SE is about 0.05.
MIXED = {CONSONANT: cell(1000, caught=30, missed=20, correct=30),
         SHADDAH: cell(400, caught=10, missed=10, correct=20),
         SKIPPED: cell(100, caught=5, missed=5, correct=10),
         UNRECORDED: cell(200, caught=8, missed=2, correct=10)}
#: Every G1 mistake retained: the bootstrap has no spread, so the binomial floor sets the SE.
ALL_CAUGHT = {CONSONANT: cell(2742, caught=30, correct=30)}


# --- x, n and the point estimate ----------------------------------------------------------------
def test_x_and_n_count_confirmed_mistakes_in_the_four_cells_only():
    cells = {**MIXED, TASHKEEL: cell(589, caught=2, missed=1, correct=3),
             NONE: cell(33052, caught=1, missed=3, correct=16)}
    key, verdicts = build_draw(cells)
    report = power.power_check(key, verdicts)
    assert (report["x"], report["n"]) == (53, 90)
    assert report["retention"] == pytest.approx(ht_retention(key, verdicts))


def test_a_word_answered_other_than_mistake_is_not_a_confirmed_mistake():
    key, verdicts = build_draw({CONSONANT: cell(500, caught=4, missed=1, correct=3, unclear=2)})
    verdicts[key[-1]["id"]]["verdict"] = "different text"
    report = power.power_check(key, verdicts)
    assert (report["x"], report["n"]) == (4, 5)


def test_tashkeel_and_none_are_reported_beside_and_counted_in_none_of_the_numbers():
    base, verdicts = build_draw(MIXED)
    plain = power.power_check(base, verdicts)
    key, verdicts = build_draw({**MIXED, TASHKEEL: cell(589, caught=2, missed=1, correct=3),
                                NONE: cell(33052, caught=1, missed=3, correct=16)})
    report = power.power_check(key, verdicts)
    for field in ("n", "x", "retention", "se_binomial", "stop"):
        assert report[field] == plain[field], field
    for field in ("se_bootstrap", "se", "p10", "p15"):          # a bootstrap draw's own noise
        assert report[field] == pytest.approx(plain[field], rel=0.05), field
    assert report["tashkeel"] == {"answered": 6, "mistakes": 3, "retained": 2}
    assert report["none"] == {"answered": 20, "mistakes": 4, "retained": 1}


def test_h448_retains_only_what_it_flags_and_an_ungraded_mistake_is_counted_and_not_retained():
    cells = {CONSONANT: cell(1000, caught=6, missed=2, ungraded=3, correct=5),
             TASHKEEL: cell(589, ungraded=2, correct=1)}
    key, verdicts = build_draw(cells)
    report = power.power_check(key, verdicts)
    assert (report["x"], report["n"]) == (6, 11)
    assert report["h448_ungraded_mistakes"] == 3        # the tashkeel cell's two are not counted
    assert report["retention"] == pytest.approx(6 / 11)


# --- the standard errors, P(m) and the stop ----------------------------------------------------
def test_the_binomial_se_is_taken_at_x_plus_one_over_n_plus_two():
    key, verdicts = build_draw(ALL_CAUGHT)
    report = power.power_check(key, verdicts)
    assert report["se_binomial"] == pytest.approx(binomial_se(30, 30))
    assert report["se_binomial"] > 0                    # not zero when h448 catches everything


def test_the_bootstrap_resamples_the_answered_words_within_their_cell_with_the_cells_weights():
    key, verdicts = build_draw(MIXED)
    report = power.power_check(key, verdicts)
    assert report["replicates"] == 10_000
    assert report["se_bootstrap"] == pytest.approx(delta_se(key, verdicts), rel=0.06)


def test_the_bootstrap_is_deterministic():
    key, verdicts = build_draw(MIXED)
    assert power.power_check(key, verdicts) == power.power_check(key, verdicts)


def test_se_is_the_larger_of_the_two_when_all_are_caught():
    key, verdicts = build_draw(ALL_CAUGHT)
    report = power.power_check(key, verdicts)
    assert report["se_bootstrap"] == pytest.approx(0.0, abs=1e-12)
    assert report["se"] == pytest.approx(report["se_binomial"])


def test_se_is_the_larger_of_the_two_when_the_bootstrap_is_larger():
    """One heavy cell with a split outcome: the design effect puts the bootstrap above the
    binomial, and the check must take the bootstrap."""
    key, verdicts = build_draw({CONSONANT: cell(1000, caught=5, missed=5),
                                SHADDAH: cell(80, caught=40)})
    report = power.power_check(key, verdicts)
    assert report["se_bootstrap"] > report["se_binomial"]
    assert report["se"] == pytest.approx(report["se_bootstrap"])


def test_p_is_phi_of_the_margin_over_se_minus_1_96_at_10_and_15_points():
    key, verdicts = build_draw(MIXED)
    report = power.power_check(key, verdicts)
    assert report["se"] == pytest.approx(max(report["se_bootstrap"], report["se_binomial"]))
    assert report["p10"] == pytest.approx(probability(0.10, report["se"]))
    assert report["p15"] == pytest.approx(probability(0.15, report["se"]))
    assert 0 < report["p10"] < report["p15"] < 1


def test_it_stops_at_a_boundary_when_p15_reaches_085_with_30_confirmed_mistakes():
    key, verdicts = build_draw(ALL_CAUGHT)
    report = power.power_check(key, verdicts)
    assert report["n"] == 30 and report["p15"] >= 0.85
    assert report["block_boundary"] is True and report["stop"] is True


def test_it_does_not_stop_below_30_confirmed_mistakes_however_high_p15_is():
    key, verdicts = build_draw({CONSONANT: cell(2742, caught=29, correct=31)})
    report = power.power_check(key, verdicts)
    assert report["n"] == 29 and report["p15"] >= 0.85
    assert report["stop"] is False


def test_it_does_not_stop_while_p15_is_under_085():
    key, verdicts = build_draw({CONSONANT: cell(2742, caught=15, missed=15, correct=30)})
    report = power.power_check(key, verdicts)
    assert report["n"] == 30 and report["p15"] < 0.85
    assert report["stop"] is False


# --- partial files and the undefined cases ------------------------------------------------------
def test_a_partial_verdict_file_reports_its_numbers_but_no_stop_and_says_so():
    key, verdicts = build_draw(ALL_CAUGHT)
    full = power.power_check(key, verdicts)
    assert full["stop"] is True
    del verdicts[key[-1]["id"]]                          # one correct word left unanswered
    partial = power.power_check(key, verdicts)
    assert partial["n"] == 30 and partial["p15"] == pytest.approx(full["p15"])
    assert (partial["answered"], partial["drawn"]) == (59, 60)
    assert partial["block_boundary"] is False and partial["stop"] is False
    assert "not a block boundary" in power.format_report(partial)
    assert "not a block boundary" not in power.format_report(full)


def test_a_verdict_for_a_word_outside_the_draw_is_refused():
    key, verdicts = build_draw(ALL_CAUGHT)
    verdicts["ffffffffffffffff"] = {**next(iter(verdicts.values())), "id": "ffffffffffffffff"}
    with pytest.raises(ValueError):
        power.power_check(key, verdicts)


@pytest.mark.parametrize("model", ["c95", "candidate", "r3", "reference", "balanced"])
def test_a_key_carrying_any_other_models_grade_is_refused(model):
    key, verdicts = build_draw(ALL_CAUGHT)
    key[0][model] = dict(H448["flagged"])
    with pytest.raises(ValueError):
        power.power_check(key, verdicts)


def test_no_confirmed_mistake_gives_no_p_and_no_stop_and_no_nan():
    key, verdicts = build_draw({CONSONANT: cell(2742, correct=20),
                                TASHKEEL: cell(589, caught=1, correct=2)})
    report = power.power_check(key, verdicts)
    assert report["n"] == 0 and report["x"] == 0 and report["retention"] is None
    assert (report["se"], report["p10"], report["p15"]) == (None, None, None)
    assert report["stop"] is False
    text = power.format_report(report)
    assert not re.search(r"\b(nan|inf)\b", text.lower())
    json.dumps(report, allow_nan=False)


def test_replicates_without_a_mistake_are_counted_and_the_se_stays_finite():
    key, verdicts = build_draw({CONSONANT: cell(2742, caught=1, correct=9)})
    report = power.power_check(key, verdicts)
    assert 0 < report["undefined_replicates"] < report["replicates"]
    assert math.isfinite(report["se"]) and report["se"] > 0
    assert report["stop"] is False
    json.dumps(report, allow_nan=False)


# --- the committed draw: digests, refusals and what is printed ---------------------------------
@pytest.fixture(scope="module")
def frozen_key() -> list[dict]:
    return read_jsonl(DIR / "key.jsonl")


def write_verdicts(path: Path, rows: list[tuple[str, str]]) -> Path:
    path.write_text("".join(json.dumps({
        "id": ident, "verdict": verdict, "kinds": ["letter"] if verdict == "mistake" else [],
        "sub_reason": None, "whole_played": False, "note": ""}) + "\n" for ident, verdict in rows),
        encoding="utf-8")
    return path


def answers_in_order(frozen_key: list[dict], how_many: int) -> list[tuple[str, str]]:
    """The first ``how_many`` served words, each a mistake in G1's cells and correct elsewhere."""
    order = [row["id"] for row in read_jsonl(DIR / "order.jsonl")]
    by_id = {row["id"]: row for row in frozen_key}
    return [(ident, "mistake" if by_id[ident]["stratum"] in G1_CELLS else "correct")
            for ident in order[:how_many]]


@pytest.fixture
def draw_copy(tmp_path) -> Path:
    target = tmp_path / "draw"
    target.mkdir()
    for name in ("allocation.json", "draw.json", "key.jsonl", "worklist.jsonl", "order.jsonl",
                 "provenance.json"):
        shutil.copyfile(DIR / name, target / name)
    return target


def test_the_whole_pilot_answered_is_a_block_boundary_with_numbers_from_the_key(
        frozen_key, tmp_path):
    verdicts = write_verdicts(tmp_path / "verdicts.jsonl", answers_in_order(frozen_key, 150))
    report = power.check_draw(DIR, verdicts)
    mistakes = [row for row in frozen_key if row["stratum"] in G1_CELLS]
    assert report["n"] == len(mistakes) == 127
    assert report["x"] == sum(row["h448"]["flagged"] for row in mistakes)
    assert report["h448_ungraded_mistakes"] == sum(not row["h448"]["graded"] for row in mistakes)
    assert report["block_boundary"] is True
    assert report["grading_commit"].startswith("028bc51")
    assert report["none"]["answered"] == 20 and report["tashkeel"]["answered"] == 3


def test_a_partial_file_over_the_committed_draw_is_labelled_and_has_no_stop(
        frozen_key, tmp_path, capsys):
    verdicts = write_verdicts(tmp_path / "verdicts.jsonl", answers_in_order(frozen_key, 125))
    power.main(["--verdicts", str(verdicts), "--json"])
    report = json.loads(capsys.readouterr().out)
    assert (report["answered"], report["drawn"]) == (125, 150)
    assert report["block_boundary"] is False and report["stop"] is False
    power.main(["--verdicts", str(verdicts)])
    assert "not a block boundary" in capsys.readouterr().out


def test_a_missing_verdicts_file_is_no_verdicts_and_prints_no_nan(tmp_path, capsys):
    power.main(["--verdicts", str(tmp_path / "absent.jsonl"), "--json"])
    out = capsys.readouterr().out
    report = json.loads(out, parse_constant=lambda name: pytest.fail(f"{name} in the output"))
    assert report["n"] == 0 and report["stop"] is False and report["p15"] is None


def test_the_output_names_no_snip_no_key_row_and_no_clip(frozen_key, tmp_path, capsys):
    verdicts = write_verdicts(tmp_path / "verdicts.jsonl", answers_in_order(frozen_key, 150))
    for flags in (["--json"], []):
        power.main(["--verdicts", str(verdicts), *flags])
        out = capsys.readouterr().out
        assert out.strip()
        for row in frozen_key:
            assert row["id"] not in out and row["group_key"] not in out


def test_a_verdict_for_a_snip_outside_the_committed_draw_is_refused(tmp_path):
    answers = [("ffffffffffffffff", "mistake")]
    with pytest.raises(ValueError):
        power.check_draw(DIR, write_verdicts(tmp_path / "verdicts.jsonl", answers))


@pytest.mark.parametrize("models", [["base"], ["h448"], ["base", "h448", "c95"], ["base", "r3"]])
def test_any_model_but_base_and_h448_is_refused(models, tmp_path):
    with pytest.raises((ValueError, SystemExit)):
        power.main(["--verdicts", str(tmp_path / "v.jsonl"), "--models", *models])


def test_base_and_h448_are_accepted_as_the_models(tmp_path):
    power.main(["--verdicts", str(tmp_path / "v.jsonl"), "--models", "base", "h448"])


def test_an_allocation_that_is_not_the_one_the_manifest_binds_is_refused(draw_copy, tmp_path):
    path = draw_copy / "allocation.json"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        power.check_draw(draw_copy, tmp_path / "none.jsonl")


@pytest.mark.parametrize("index", [0, 1, 2])
def test_a_label_file_whose_digest_is_not_the_provenances_is_refused(draw_copy, tmp_path, index):
    """The frame and the two #378 manifests are each bound by digest in provenance.json."""
    path = draw_copy / "provenance.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    entry = record["label_files"][index]
    entry["sha256"] = "0" * 64
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError):
        power.check_draw(draw_copy, tmp_path / "none.jsonl")


@pytest.mark.parametrize("model", ["base", "h448"])
def test_a_key_whose_grades_are_not_the_frames_is_refused(draw_copy, tmp_path, model):
    rows = read_jsonl(draw_copy / "key.jsonl")
    rows[0][model] = {**rows[0][model], "flagged": not rows[0][model]["flagged"]}
    (draw_copy / "key.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8")
    with pytest.raises(ValueError):
        power.check_draw(draw_copy, tmp_path / "none.jsonl")


def test_the_g1_cells_are_the_headline_strata_less_tashkeel():
    assert set(G1_CELLS) == set(HEADLINE_STRATA) - {TASHKEEL}
