"""Generate the clean-tlog freeze record and its rendered document (#409, round 2).

Round 3 adds the input-to-section collector (``collect_sections``), the committed remedies
reader (``read_remedies``), ``--compute`` and the write path. Every section is built from the
repository given by ``--repo``; a missing, uncommitted or malformed input refuses before a byte
is written.

Usage (from ``tools/``)::

  python -m training.clean_tlog_freeze --check --repo ..
  python -m training.clean_tlog_freeze --repo .. --out-dir ../docs --frozen-on 2026-12-24 \\
      --attest-no-arm-decoded --attest-confirm-1-sealed
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import stat
import subprocess
import time
from bisect import bisect_right
from pathlib import Path
from statistics import NormalDist
from typing import NamedTuple

from tadabur.panel_seal import SealedPanelError
from training import freeze_a8, freeze_calc, freeze_inputs, freeze_record, freeze_render, freeze_scan
from training import muraja_policy as mp

REQUIRED_SECTIONS = (
    "generator", "documents", "pins", "keepers", "inputs", "decode", "preconditions",
    "h1", "g1", "g2", "g3", "g6", "g8", "g9", "x1", "s1", "s3", "s4",
    "flag_cause_split", "a8",
)
_SIGNED = {dotted: value for dotted, value, _ in freeze_record.SIGNED_CONSTANTS}


def _signed(dotted: str):
    return _SIGNED[dotted]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m training.clean_tlog_freeze")
    parser.add_argument("--check", action="store_true",
                        help="readiness: list every problem input at once and write nothing")
    parser.add_argument("--repo", required=True, help="the git checkout holding the inputs")
    parser.add_argument("--out-dir", help="directory for clean-tlog-freeze.{json,md}")
    parser.add_argument("--frozen-on", help="the freeze date (YYYY-MM-DD)")
    parser.add_argument("--attest-no-arm-decoded", action="store_true",
                        help="operator attestation: no arm decoded on evaluation audio")
    parser.add_argument("--attest-confirm-1-sealed", action="store_true",
                        help="operator attestation: fresh.confirm.1 has not been opened")
    parser.add_argument("--harness-root", help="the Muraja harness cache directory")
    parser.add_argument("--compute", action="store_true",
                        help="run the collection and assembly, print a summary, write nothing")
    return parser


def _problems_text(problems) -> str:
    return "; ".join(f"{problem.name} ({problem.kind}): {problem.path}"
                     for problem in problems)


def _g1_power(g1: dict) -> float:
    if g1.get("owner_amendment") is not None:
        return NormalDist().cdf(-g1["margin_pts"] / 100 / g1["se_used"] - 1.96)
    if g1["margin_pts"] == -10:
        return g1["p_10"]
    return g1["p_15"]


def _validate_remedies(remedies) -> list:
    if not isinstance(remedies, (list, tuple)):
        raise ValueError("remedies must be a list")
    checked = []
    for index, remedy in enumerate(remedies):
        if not isinstance(remedy, dict):
            raise ValueError(f"remedies.{index}: must be an object")
        if not freeze_calc.is_iso_date(remedy.get("date")):
            raise ValueError(
                f"remedies.{index}.date: must be a real ISO date (YYYY-MM-DD)")
        checked.append(dict(remedy))
    return checked


def assemble_record(sections: dict, *, frozen_on, h4: float, h5: float, remedies=()) -> dict:
    """Assemble and validate the complete ``clean-tlog-freeze/1`` record from its sections."""
    for name in REQUIRED_SECTIONS:
        if name not in sections:
            raise ValueError(f"sections is missing {name}")
    if not freeze_calc.is_iso_date(frozen_on):
        raise ValueError(f"frozen_on must be a real ISO date (YYYY-MM-DD), not {frozen_on!r}")
    checked_remedies = _validate_remedies(remedies)
    flag_cause_split = sections["flag_cause_split"]
    if not isinstance(flag_cause_split, dict) or "at_pin" not in flag_cause_split:
        raise ValueError(
            "flag_cause_split needs at_pin: the split at the pin beside the look frame's")

    s3 = sections["s3"]
    if 100 <= s3["unseen_slots"] <= 400 and not any(
        remedy.get("kind") == "owner_amendment" and remedy.get("bar") == "S3"
        for remedy in checked_remedies
    ):
        raise ValueError(
            f"s3.unseen_slots {s3['unseen_slots']} is in the 100-400 projection window and "
            "needs an owner_amendment remedy for S3")

    g1, g2, g3, g6 = sections["g1"], sections["g2"], sections["g3"], sections["g6"]
    g6_power = g6.get(
        "p_pass",
        NormalDist().cdf(g6["margin_per_1000"] / g6["se_per_1000"] - 1.96),
    )
    per_bar = {
        "G1": _g1_power(g1),
        "G2": g2["p_pass"],
        "G3": g3["p_pass"],
        "G6": g6_power,
        "G8": sections["g8"]["p_pass"],
        "G9": sections["g9"]["p_pass"],
        "X1": sections["x1"]["p_pass"],
    }
    demoted = tuple(bar for bar in freeze_record.DEMOTABLE_BARS
                    if sections[bar.lower()]["demoted"])
    power = freeze_calc.power_section(per_bar, demoted=demoted, h4=h4, h5=h5)

    record = {name: sections[name] for name in REQUIRED_SECTIONS}
    record.update({
        "schema": freeze_record.SCHEMA,
        "status": "complete",
        "frozen_on": frozen_on,
        "statistics": freeze_calc.statistics_section(),
        "ungradable": {"rule": list(_signed("ungradable.rule"))},
        "tau": {"values": [2, 4, 8], "no_dial_row": _signed("tau.no_dial_row"),
                "replaced": False, "owner_decision": None},
        "tau_s": {"value": _signed("tau_s.value"), "reported": list(_signed("tau_s.reported"))},
        "g7": {"seed": _signed("g7.seed"), "sample_size": _signed("g7.sample_size"),
               "excluded_words_from": list(_signed("g7.excluded_words_from"))},
        "power": power,
        "remedies": checked_remedies,
    })
    freeze_record.validate(record)
    return record


REMEDIES_PATH = "docs/clean-tlog-freeze-remedies.json"
_REMEDY_COMMIT = re.compile(r"^[0-9a-f]{7,40}$")
_AMENDMENT_NAME = re.compile(r"^clean-tlog-preregistration-amendment-.*\.md$")


def read_remedies(repo) -> tuple:
    """The committed owner remedies file, or ``()``; uncommitted, edited or malformed refuses."""
    repo = Path(repo)
    path = repo / REMEDIES_PATH
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        committed = freeze_inputs._head_entries(repo, REMEDIES_PATH)
        staged = freeze_inputs._index_entries(repo, REMEDIES_PATH)
        if committed is None or staged is None:
            raise ValueError(f"remedies: could not read the tracked state of {REMEDIES_PATH}")
        if committed or staged:
            raise ValueError(
                f"remedies: {REMEDIES_PATH} is tracked but missing from the worktree")
        return ()
    except OSError as error:
        raise ValueError(f"remedies: cannot inspect {REMEDIES_PATH}: {error}") from error
    if not stat.S_ISREG(mode):
        raise ValueError(f"remedies: {REMEDIES_PATH} is not a regular file")
    committed = freeze_inputs._head_entries(repo, REMEDIES_PATH)
    staged = freeze_inputs._index_entries(repo, REMEDIES_PATH)
    if committed is None or staged is None:
        raise ValueError(f"remedies: could not read the tracked state of {REMEDIES_PATH}")
    entry = committed.get(REMEDIES_PATH)
    if entry is None or entry[0] not in ("100644", "100755"):
        raise ValueError(
            f"remedies: {REMEDIES_PATH} is not a committed regular blob")
    if committed != staged or not freeze_inputs._is_committed_clean(repo, REMEDIES_PATH):
        raise ValueError(f"remedies: {REMEDIES_PATH} is not committed and clean")
    if freeze_inputs.committed_blob_mismatches(repo, [REMEDIES_PATH]) != set():
        raise ValueError(
            f"remedies: {REMEDIES_PATH} worktree bytes differ from its committed blob")
    shown = subprocess.run(
        ["git", "-C", str(repo), "show", f"HEAD:{REMEDIES_PATH}"], capture_output=True)
    if shown.returncode != 0:
        raise ValueError(f"remedies: could not read the committed {REMEDIES_PATH}")
    try:
        payload = json.loads(shown.stdout.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise ValueError(f"remedies: {REMEDIES_PATH} is malformed JSON: {error}") from error
    if not isinstance(payload, list) or any(not isinstance(item, dict) for item in payload):
        raise ValueError(f"remedies: {REMEDIES_PATH} must be a JSON list of objects")
    remedies = []
    for index, item in enumerate(payload):
        where = f"remedies.{index}"
        for key in ("kind", "bar", "commit", "date"):
            if key not in item:
                raise ValueError(f"{where}: missing required field {key}")
        if not isinstance(item["kind"], str) or not item["kind"].strip():
            raise ValueError(f"{where}.kind must be a non-empty string")
        if not isinstance(item["bar"], str) or not item["bar"].strip():
            raise ValueError(f"{where}.bar must be a non-empty string")
        if not freeze_calc.is_iso_date(item["date"]):
            raise ValueError(f"{where}.date must be a real ISO date (YYYY-MM-DD)")
        commit = item["commit"]
        if not isinstance(commit, str) or not _REMEDY_COMMIT.fullmatch(commit):
            raise ValueError(f"{where}.commit is not a commit id: {commit!r}")
        resolved = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}"],
            capture_output=True, text=True)
        full = resolved.stdout.strip()
        if resolved.returncode != 0 or not full:
            raise ValueError(f"{where}: commit {commit} is not in this repository")
        ancestor = subprocess.run(
            ["git", "-C", str(repo), "merge-base", "--is-ancestor", full, "HEAD"],
            capture_output=True)
        if ancestor.returncode != 0:
            raise ValueError(f"{where}: commit {commit} is not an ancestor of HEAD")
        touched = subprocess.run(
            ["git", "-C", str(repo), "diff-tree", "--root", "--no-commit-id", "--name-only",
             "-r", full], capture_output=True, text=True)
        names = [line for line in touched.stdout.splitlines() if line]
        if not any(Path(name).parent == Path("docs") and _AMENDMENT_NAME.fullmatch(Path(name).name)
                   for name in names):
            raise ValueError(
                f"{where}: commit {commit} touches no docs/clean-tlog-preregistration-amendment-*.md")
        remedies.append(item)
    return tuple(remedies)


class Collected(NamedTuple):
    """The collector's output: sections, planning closures, remedies and section timings."""

    sections: dict
    h4: float
    h5: float
    remedies: tuple
    timings: dict


class _Timings:
    """Wall-clock seconds spent on each collected section."""

    def __init__(self):
        self._clock = time.perf_counter
        self._mark = self._clock()
        self.laps: dict[str, float] = {}

    def lap(self, *names: str) -> None:
        now = self._clock()
        elapsed = now - self._mark
        self._mark = now
        for name in names:
            self.laps[name] = elapsed


def _read_input_json(repo: Path, loaded: dict, name: str):
    path = repo / loaded[name]["path"]
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    return json.loads(data.decode("utf-8"))


def _read_input_jsonl(repo: Path, loaded: dict, name: str) -> list[dict]:
    path = repo / loaded[name]["path"]
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def _check_decode_identity(identity, model: str, set_name: str) -> None:
    if not isinstance(identity, dict):
        raise ValueError(f"decode.{set_name} {model} has no producer identity")
    if model == "base":
        expected = _signed("pins.base_model.revision")
        if identity.get("hub_revision") != expected:
            raise ValueError(
                f"decode.{set_name} base identity hub_revision is not the pinned {expected}")
    else:
        expected = _signed("pins.h448_sha256")
        if identity.get("checkpoint_sha256") != expected:
            raise ValueError(
                f"decode.{set_name} h448 identity checkpoint_sha256 is not the pinned {expected}")


def _waqf_words(text, surah: int, ayah: int, graded: set[int]) -> set[int]:
    from tadabur import substitution_sizing as sizing_module

    words = set()
    if graded:
        words.add(max(graded))
    for word in sorted(graded):
        if sizing_module._has_waqf_sign(text.printed(surah, ayah, word)):
            words.add(word)
    return words


def _panel_sites(draw: dict, worklist: list[dict], verdicts: list[dict],
                 start_words: dict[str, int]) -> list[dict]:
    by_id = {row["id"]: row for row in worklist}
    heard = {row["site_id"]: row.get("heard") for row in verdicts}
    sites = []
    for item in draw["items"]:
        key = f"{item['split']}:{item['shard_file']}:{item['row']}"
        if key not in start_words:
            continue
        row = by_id.get(item["item_id"])
        if row is None:
            raise ValueError(f"the truth panel draw names {item['item_id']}, absent from its worklist")
        if item["kind"] == "site":
            index = bisect_right(row["word_offsets"], row["reference_index"]) - 1
        else:
            index = row["word_index"]
        sites.append({
            "id": item["item_id"], "key": key, "word": int(start_words[key]) + index,
            "prescribed": item.get("prescribed"), "heard": heard.get(item["item_id"]),
        })
    return sites


def collect_sections(repo, *, attest_no_arm_decoded: bool, attest_confirm_1_sealed: bool,
                     harness_root=mp.HARNESS_ROOT, grade_qdat=freeze_calc.g6_word_grades,
                     specs=None) -> Collected:
    """Build every freeze section from the committed inputs of ``repo``."""
    from tadabur import look_mistake_frame, look_mistake_power, substitution_sizing
    from tadabur.look_mistake_ui import VOCABULARY
    from training import decoding
    from training.external_corpus import read_decode_file

    repo = Path(repo)
    table = freeze_inputs.INPUT_SPECS if specs is None else specs
    head = freeze_scan.head_commit(repo)
    timings = _Timings()
    loaded = freeze_inputs.load_inputs(table, repo=repo)
    required = [spec.name for spec in freeze_inputs.INPUT_SPECS]
    missing = [name for name in required if name not in loaded]
    if missing:
        raise ValueError(f"the clean-tlog freeze needs the inputs: {', '.join(missing)}")
    harness_root = Path(harness_root)

    sizing = _read_input_json(repo, loaded, "substitution_sizing_json")
    provenance = _read_input_json(repo, loaded, "substitution_sizing_provenance")
    fresh_meta = _read_input_json(repo, loaded, "fresh_meta")
    look_gating, confirm_1_gating = freeze_calc.fresh_gating_counts(fresh_meta)
    sizing_rows = substitution_sizing.read_words(
        repo / loaded["substitution_sizing_words"]["path"])
    remedies = read_remedies(repo)
    if any(remedy.get("kind") == "owner_amendment" and remedy.get("bar") == "G1"
           for remedy in remedies):
        raise ValueError(
            "the #381 sitting supports only a pilot power stop: a committed G1 remedy is refused")
    timings.lap("inputs")

    pins = freeze_calc.collect_pins(sizing, provenance, harness_root=harness_root)
    harness = mp.Harness.locate(root=harness_root, commit=sizing["pin_commit"])
    if harness is None:
        raise ValueError(f"no usable harness for commit {sizing['pin_commit']!r} under {harness_root}")
    substitution_sizing.require_grader_database(harness.quran_db)
    timings.lap("pins")

    keepers = {}
    for arm in freeze_record.ARMS:
        completion = _read_input_json(repo, loaded, f"arm_log_{arm}")
        run_config = _read_input_json(repo, loaded, f"keeper_run_config_{arm}")
        arm_file = _read_input_json(repo, loaded, f"arm_file_{arm}")
        keepers[arm] = freeze_calc.keeper_entry(
            arm, completion=completion, run_config=run_config, arm_file=arm_file,
            digests={"completion": loaded[f"arm_log_{arm}"]["sha256"],
                     "run_config": loaded[f"keeper_run_config_{arm}"]["sha256"],
                     "provenance": loaded[f"keeper_provenance_{arm}"]["sha256"]})
    timings.lap("keepers")

    dial = {model: _read_input_json(repo, loaded, f"dial_manifest_{model}_look")
            for model in ("base", "h448")}
    qdat_report = _read_input_json(repo, loaded, "qdat_decode_report")
    take_decodes = {model: _read_input_json(repo, loaded, f"deliberate_decodes_{model}")
                    for model in ("base", "h448")}
    for model in ("base", "h448"):
        _check_decode_identity(dial[model]["producer"]["identity"], model, "fresh_look")
        _check_decode_identity(qdat_report["models"][f"qdat/{model}"]["identity"], model, "qdat")
        _check_decode_identity(take_decodes[model]["producer"]["identity"],
                               model, "deliberate_takes")
    decode = freeze_calc.decode_section({
        "fresh_look": {model: dial[model]["producer"]["fingerprints"]["checks"]
                       for model in ("base", "h448")},
        "qdat": {model: qdat_report["models"][f"qdat/{model}"]["fingerprints"]["checks"]
                 for model in ("base", "h448")},
        "deliberate_takes": {model: take_decodes[model]["producer"]["fingerprints"]["checks"]
                             for model in ("base", "h448")},
    })
    timings.lap("decode")

    preconditions = freeze_calc.preconditions_section(
        repo,
        look_mistakes_sitting_file=loaded["look_mistake_verdicts"]["path"],
        deliberate_takes_sitting_file=loaded["deliberate_take_log"]["path"],
        attest_no_arm_decoded=attest_no_arm_decoded,
        attest_confirm_1_sealed=attest_confirm_1_sealed)
    timings.lap("preconditions")

    by_surah: dict[int, dict] = {}
    for row in sizing_rows:
        if row.get("scoring") != "strict" or not row.get("gating"):
            continue
        if row.get("model") not in ("base", "h448"):
            continue
        entry = by_surah.setdefault(row["surah"], {"base_flags": 0, "h448_flags": 0})
        if row.get("flagged"):
            entry[f"{row['model']}_flags"] += 1
    h1 = freeze_calc.h1_section(
        [{"surah": surah, **counts} for surah, counts in sorted(by_surah.items())],
        look_gating=look_gating, confirm_1_gating=confirm_1_gating)
    timings.lap("h1")

    key_rows = _read_input_jsonl(repo, loaded, "look_mistake_key")
    try:
        verdicts = look_mistake_power.read_verdicts(
            repo / loaded["look_mistake_verdicts"]["path"], key_rows, vocabulary=VOCABULARY)
    except ValueError as error:
        raise ValueError(
            f"the #381 sitting supports only a pilot power stop: {error}") from error
    pilot_ids = {row["id"] for row in key_rows}
    power = _read_input_json(repo, loaded, "g1_power_record")
    if power.get("stop") is not True or power.get("block_boundary") is not True:
        raise ValueError(
            "the #381 sitting supports only a pilot power stop: "
            "power.json stop/block_boundary is false")
    if power.get("drawn") != len(pilot_ids) or power.get("answered") != len(pilot_ids):
        raise ValueError(
            "the #381 sitting supports only a pilot power stop: power.json answered "
            f"{power.get('answered')!r} of {power.get('drawn')!r}, not the "
            f"{len(pilot_ids)} pilot ids")
    pin_report = freeze_calc.g1_pin_report(key_rows, verdicts, sizing_rows)
    g1 = freeze_calc.g1_checked(power, pin_report, verdict_rows=len(verdicts), blocks=0)
    timings.lap("g1")

    sites_rows = _read_input_jsonl(repo, loaded, "deliberate_sites")
    mid_word_sites = [row["site_id"] for row in sites_rows
                      if row["site_id"].split(":", 1)[0] == "mid_word"]
    take_rows = freeze_calc.read_take_log(repo / loaded["deliberate_take_log"]["path"])
    n_mid_word = freeze_calc.g2_n(take_rows, mid_word_sites)
    g2, s4 = freeze_calc.g2_s4(n_mid_word)
    timings.lap("g2", "s4")

    g3_words = freeze_calc.g3_words_from_sizing(sizing_rows)
    g3 = freeze_calc.g3_section(g3_words, look_gating=look_gating,
                                confirm_1_gating=confirm_1_gating)
    timings.lap("g3")

    references = _read_input_jsonl(repo, loaded, "deliberate_take_references")
    reference_map = {row["site_id"]: row for row in references}
    kept_takes = [row for row in take_rows if row.get("kept")]
    take_items = {
        model: freeze_calc.read_take_decodes(
            take_decodes[model], model=model, kept_takes=kept_takes, sites=sites_rows,
            references=references,
            take_log_sha256=loaded["deliberate_take_log"]["sha256"],
            references_sha256=loaded["deliberate_take_references"]["sha256"],
            site_list_sha256=loaded["deliberate_sites"]["sha256"])
        for model in ("base", "h448")}
    discordant = freeze_calc.x1_discordant(
        take_items["base"], take_items["h448"], reference_map, mid_word_sites[:n_mid_word])
    x1 = {**freeze_calc.x1_section(discordant), "engine": _signed("x1.engine"),
          "sites": _signed("x1.sites")}
    timings.lap("x1")

    decodes = {model: read_decode_file(repo / loaded[f"qdat_decodes_{model}"]["path"])
               for model in ("base", "h448")}
    g6 = freeze_calc.g6_from_decodes(decodes, grade=grade_qdat, harness=harness)
    timings.lap("g6")

    frame_path = repo / loaded["look_mistake_frame"]["path"]
    flag_split = {
        **freeze_calc.flag_cause_split(look_mistake_frame.read_frame(frame_path)),
        "at_pin": freeze_calc.flag_cause_at_pin(sizing_rows),
    }
    timings.lap("flag_cause_split")

    panel_draw = _read_input_json(repo, loaded, "truth_panel_draw")
    panel_worklist = _read_input_jsonl(repo, loaded, "truth_panel_worklist")
    panel_verdicts = _read_input_jsonl(repo, loaded, "truth_panel_verdicts")
    start_words = {item["key"]: int(item["start_word"]) for item in dial["base"]["items"]}
    s1_sites = _panel_sites(panel_draw, panel_worklist, panel_verdicts, start_words)
    s1 = freeze_calc.s1_section(freeze_calc.s1_population(s1_sites, sizing_rows))
    timings.lap("s1")

    quran_db = repo / loaded["quran_db"]["path"]
    freeze_calc.require_reference_db(quran_db, provenance)
    text = mp.MurajaText(quran_db)
    graded_by_key: dict[str, set[int]] = {}
    for row in sizing_rows:
        if row.get("model") == "base" and row.get("scoring") == "strict" and row.get("graded"):
            graded_by_key.setdefault(row["key"], set()).add(row["word"])
    seen_ayat = freeze_calc.read_seen_ayat(
        repo / loaded["label_set_seen_ayat"]["path"],
        label_set_manifest_sha256=loaded["label_set_manifest"]["sha256"])
    slots = []
    for item in dial["base"]["items"]:
        if not item.get("gating"):
            continue
        graded = graded_by_key.get(item["key"], set())
        surah, ayah = int(item["surah"]), int(item["ayah"])
        waqf = _waqf_words(text, surah, ayah, graded)
        slots.extend(freeze_calc.s3_slots(
            item, decoding.committed_text(item["checks"]), text.phonemes(surah, ayah),
            graded_words=graded, waqf_words=waqf))
    look_count = freeze_calc.s3_unseen_count(slots, seen_ayat)
    s3_remedy = next((remedy for remedy in remedies
                      if remedy.get("kind") == "owner_amendment" and remedy.get("bar") == "S3"),
                     None)
    s3 = {**freeze_calc.s3_section(look_count, look_gating=look_gating,
                                   confirm_1_gating=confirm_1_gating, owner_remedy=s3_remedy),
          "cases": list(_signed("s3.cases")), "engine": _signed("s3.engine")}
    timings.lap("s3")

    a8 = freeze_a8.a8_section(repo)
    timings.lap("a8")
    generator = freeze_calc.generator_section(repo)
    timings.lap("generator")
    documents = freeze_calc.documents_section(repo)
    timings.lap("documents")
    g8 = freeze_calc.hurdle_section(sizing, "G8", fresh_meta=fresh_meta)
    timings.lap("g8")
    g9 = freeze_calc.hurdle_section(sizing, "G9", fresh_meta=fresh_meta)
    timings.lap("g9")
    closures = freeze_calc.planning_closures(sizing, fresh_meta=fresh_meta)
    timings.lap("closures")
    sections = {
        "generator": generator,
        "documents": documents,
        "pins": pins,
        "keepers": keepers,
        "inputs": loaded,
        "decode": decode,
        "preconditions": preconditions,
        "h1": h1,
        "g1": g1,
        "g2": g2,
        "g3": g3,
        "g6": g6,
        "g8": g8,
        "g9": g9,
        "x1": x1,
        "s1": s1,
        "s3": s3,
        "s4": s4,
        "flag_cause_split": flag_split,
        "a8": a8,
    }
    result = Collected(sections, closures["h4"], closures["h5"], remedies, timings.laps)
    _require_same_inputs(table, repo, loaded)
    _require_same_remedies(repo, result)
    _require_same_revision(repo, head, result)
    return result


def _keeper_paths() -> list[str]:
    return [spec.path for spec in freeze_inputs.INPUT_SPECS
            if spec.name.startswith("arm_log_")]


def _require_same_inputs(table, repo: Path, loaded: dict) -> None:
    fresh = freeze_inputs.load_inputs(table, repo=repo)
    if fresh != loaded:
        changed = sorted(name for name in set(loaded) | set(fresh)
                         if loaded.get(name) != fresh.get(name))
        raise ValueError(
            f"freeze inputs changed during collection: {', '.join(changed)}")


def _require_same_remedies(repo: Path, result: Collected) -> None:
    fresh = read_remedies(repo)
    if fresh != result.remedies:
        raise ValueError("the committed remedies changed during collection")


def _require_same_revision(repo: Path, rev: str, result: Collected) -> None:
    head = freeze_scan.head_commit(repo)
    recorded = result.sections.get("generator", {}).get("git_commit")
    if head != rev or recorded != rev:
        raise ValueError(
            "HEAD moved or the recorded revision disagrees during the collection "
            f"({rev} -> HEAD {head}, generator {recorded!r})")


def main(argv=None, *, specs=None, grade_qdat=freeze_calc.g6_word_grades) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    table = specs if specs is not None else freeze_inputs.INPUT_SPECS
    repo = Path(args.repo).resolve()

    try:
        head_before = freeze_scan.head_commit(repo)
        problems = freeze_inputs.check_inputs(table, repo=repo)
    except freeze_inputs.GitFailure as error:
        raise SystemExit(f"refusing the clean-tlog freeze: {error}") from error
    if args.check:
        rev = freeze_scan.scan_revision(repo, head=head_before)
        keepers = freeze_scan.keeper_digests_at(repo, rev, _keeper_paths())
        hits = freeze_scan.scan_committed_artifacts(repo, keeper_sha256=keepers, rev=rev)
        head_after = freeze_scan.head_commit(repo)
        moved = head_after != head_before
        for problem in problems:
            print(f"{problem.name} ({problem.kind}): {problem.path}")
        for hit in hits:
            print(f"scan hit: {hit.path} ({hit.reason})")
        if not freeze_scan.slice_commit_available(repo):
            print("note: the sealed-slice check could not run: slice commit "
                  f"{freeze_scan.SLICE_COMMIT[:8]} is not in this repository")
        if moved:
            print(f"readiness refused: HEAD moved during the check "
                  f"({head_before} -> {head_after})")
            return 1
        if problems or hits:
            print(f"readiness: {len(problems)} problem input(s), {len(hits)} scan hit(s)")
            return 1
        print("readiness: every required input is ready")
        return 0

    required_flags = [
        ("--frozen-on", args.frozen_on),
        ("--attest-no-arm-decoded", args.attest_no_arm_decoded),
        ("--attest-confirm-1-sealed", args.attest_confirm_1_sealed),
    ]
    if not args.compute:
        required_flags.insert(0, ("--out-dir", args.out_dir))
    missing_flags = [flag for flag, present in required_flags if not present]
    if missing_flags:
        parser.error(f"the write path needs {', '.join(missing_flags)}")
    if freeze_scan.freeze_committed(repo, rev=head_before):
        raise SystemExit(
            "refusing to write the clean-tlog freeze: a clean-tlog freeze is already committed")
    rev = head_before if head_before is not None else "HEAD"
    keepers = freeze_scan.keeper_digests_at(repo, rev, _keeper_paths())
    hits = freeze_scan.scan_committed_artifacts(repo, keeper_sha256=keepers, rev=rev)
    head_after = freeze_scan.head_commit(repo)
    if head_after != head_before:
        raise SystemExit(
            "refusing to write the clean-tlog freeze: HEAD moved during the check "
            f"({head_before} -> {head_after})")
    if problems:
        raise SystemExit(
            f"refusing to write the clean-tlog freeze: {_problems_text(problems)}")
    if hits:
        raise SystemExit(
            "refusing to write the clean-tlog freeze: committed artifact scan hits: "
            + "; ".join(f"{hit.path} ({hit.reason})" for hit in hits))
    if not freeze_scan.slice_commit_available(repo):
        raise SystemExit(
            "refusing to write the clean-tlog freeze: the sealed-slice check could not run "
            f"(slice commit {freeze_scan.SLICE_COMMIT[:8]} is not in this repository)")

    harness_root = Path(args.harness_root) if args.harness_root else mp.HARNESS_ROOT
    try:
        result = collect_sections(
            repo,
            attest_no_arm_decoded=args.attest_no_arm_decoded,
            attest_confirm_1_sealed=args.attest_confirm_1_sealed,
            harness_root=harness_root,
            grade_qdat=grade_qdat,
            specs=table,
        )
        _require_same_inputs(table, repo, result.sections["inputs"])
        _require_same_remedies(repo, result)
        _require_same_revision(repo, rev, result)
        record = assemble_record(
            result.sections, frozen_on=args.frozen_on, h4=result.h4, h5=result.h5,
            remedies=result.remedies)
        _require_same_inputs(table, repo, result.sections["inputs"])
        _require_same_remedies(repo, result)
        _require_same_revision(repo, rev, result)
    except SealedPanelError:
        raise
    except (ValueError, KeyError, OSError, freeze_inputs.GitFailure) as error:
        raise SystemExit(f"refusing the clean-tlog freeze: {error}") from error

    if args.compute:
        for name, seconds in result.timings.items():
            print(f"{name}: {seconds:.3f}s")
        for name in REQUIRED_SECTIONS:
            if name not in result.timings:
                print(f"{name}: collected")
        data = freeze_render.serialize(record)
        sections = result.sections
        g1, s3, x1 = sections["g1"], sections["s3"], sections["x1"]
        print(
            f"summary: bytes={len(data)} g1 n={g1['n']} x={g1['x']} "
            f"margin_pts={g1['margin_pts']} s3 look_count={s3['look_count']} "
            f"x1 discordant={x1['discordant_base_h448']}")
        print(f"compute: assembled {len(data)} bytes; nothing written")
        return 0
    freeze_render.write_freeze(record, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
