"""Synthetic grade files and a matching freeze, for the verdict readout tests (#348, PR 2).

Test support, not production code. It builds, from rules, the word rows a verdict grade run holds
for base, h448, ``control`` and ``labels_sukun`` and writes them through
``training.verdict_grades.write_run``, the one writer of the grade-file format that #410's grade
step will also call. Nothing here is a measurement and no arm was decoded: every row is generated
from the modular rules below, which differ by model so each bar has something to read.

The row fields (``verdict_grades.ROW_FIELDS``) are the sizing words' (``tadabur.substitution_sizing``
``item_rows``) with ``cluster`` (surah for tlog sets, reciter for qdat) in place of ``surah`` and
``margin`` (the dial's word margin, ``null`` for an ungraded word) added.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from training import freeze_fixtures as ff
from training import verdict_readout_oracle as oracle

CONFIRM_1 = "fresh_confirm_1"
QDAT = "qdat"
SETS = (CONFIRM_1, QDAT)
MODELS = ("base", "h448", "control", "labels_sukun")
ARMS = ("control", "labels_sukun")
#: The model's own flag setting at its ship row: 44-class models are graded with the flag on.
SHIP_FLAG = {"base": "off", "h448": "off", "control": "off", "labels_sukun": "on"}
CLUSTERS = {CONFIRM_1: (1, 2, 3, 4, 5, 6), QDAT: (101, 102, 103, 104, 105, 106)}
WORDS = 50
TAUS = (2, 4, 8)
#: The record's decode fingerprint that each set's decodes must carry.
RECORD_DECODE = {CONFIRM_1: "fresh_look", QDAT: "qdat"}

SCORINGS = ("strict", "shipped_default", "lenient")


def grade_keys() -> list[tuple]:
    """Every file a run holds, as ``verdict_grades.GradeKey`` field tuples (set, model, scoring,
    flag, stream). 43-class models are read flag off (control and h448 flag on only for H2);
    labels_sukun flag on, and flag off on the sukun-stripped stream (G3, drops, H4's net)."""
    keys = []
    for scoring in SCORINGS:
        keys += [(CONFIRM_1, model, scoring, "off", "checks")
                 for model in ("base", "h448", "control")]
        keys.append((CONFIRM_1, "labels_sukun", scoring, "on", "checks"))
    keys += [(CONFIRM_1, model, "strict", "on", "checks") for model in ("control", "h448")]
    keys += [(CONFIRM_1, "labels_sukun", scoring, "off", "checks_sukun_stripped")
             for scoring in ("strict", "shipped_default")]
    keys += [(QDAT, model, "shipped_default", "off", "checks")
             for model in ("base", "h448", "control")]
    keys.append((QDAT, "labels_sukun", "shipped_default", "on", "checks"))
    return sorted(keys)


#: Flags per 20 words by (model, scoring); flag-on rows run one lower for the 43-class models.
_FLAGS = {
    "strict": {"base": 8, "h448": 14, "control": 9, "labels_sukun": 9},
    "shipped_default": {"base": 6, "h448": 10, "control": 7, "labels_sukun": 7},
    "lenient": {"base": 4, "h448": 7, "control": 5, "labels_sukun": 5},
}
_UNGRADED_PERIOD = {"base": 23, "h448": 19, "control": 21, "labels_sukun": 17}
_TARGET_PAIR_PERIOD = {"base": 8, "h448": 3, "control": 6, "labels_sukun": 6}
_SWAP_PERIOD = {"base": 9, "h448": 3, "control": 6, "labels_sukun": 6}
_DROP_PERIOD = {"base": 7, "h448": 9, "control": 8, "labels_sukun": 12}


def _drop_period(model: str, stream: str) -> int:
    # A sukun the model heard is a drop once the stream is stripped (prereg §5.2 units).
    return 8 if stream == "checks_sukun_stripped" else _DROP_PERIOD[model]


def make_rows(set_name: str, model: str, scoring: str, flag: str, stream: str) -> list[dict]:
    """The word rows of one grade file: deterministic, one per (key, word), sorted."""
    rows = []
    flags_per_20 = _FLAGS[scoring][model]
    if model == "labels_sukun":
        flags_per_20 += 1 if flag == "off" else 0  # a stripped sukun is an empty slot, flagged
    else:
        flags_per_20 -= 1 if flag == "on" else 0
    for cluster in CLUSTERS[set_name]:
        for i in range(WORDS):
            key = f"{set_name}:{cluster}:{i // 10}"
            word = i % 10 + 1
            graded = (i + cluster * 2) % _UNGRADED_PERIOD[model] != 0
            # Dense enough that the full-universe and subset-cluster draws separate in bounds.
            has_tah = i % 2 == 0
            row = {
                "key": key, "word": word, "cluster": cluster, "gating": set_name == QDAT or i % 5 != 4,
                "graded": graded, "flagged": False, "causes": [], "pairs": [],
                "letters": {"ب": 1, **({"ط": 1} if has_tah else {})},
                "swaps": [], "drops": [],
                "slots": {"fatha": 0, "damma": 0, "kasra": 0},
                "drop_slots": {"fatha": 0, "damma": 0, "kasra": 0},
                "margin": None,
            }
            if graded:
                flagged = (i * 3 + cluster) % 20 < flags_per_20 or not row["gating"]
                row.update({
                    "flagged": flagged,
                    "causes": ["other_consonant"] if flagged else [],
                    "slots": {"fatha": 2, "damma": 1, "kasra": 1},
                    "drop_slots": {"fatha": 2, "damma": 1, "kasra": 0},
                    "margin": float((i * 7 + cluster * 3) % 13 - 2),
                })
                if has_tah and (i // 4 + cluster) % _TARGET_PAIR_PERIOD[model] == 0:
                    row["pairs"] = [["ط", "ق"]]
                if (i + cluster) % _SWAP_PERIOD[model] == 0:
                    row["swaps"] = [["fatha", "damma", 0]]
                if (i * 2 + cluster) % _drop_period(model, stream) == 1:
                    row["drops"] = [["fatha", 1]]
            rows.append(row)
    return sorted(rows, key=lambda r: (r["key"], r["word"]))


def all_rows() -> dict[tuple, list[dict]]:
    return {key: make_rows(*key) for key in grade_keys()}


# --- the freeze these grades belong to -------------------------------------------------------


def record(**overrides) -> dict:
    """A valid freeze record whose margins suit the synthetic rows (rates are per 1,000, G3 in
    points). Its ``statistics.seed_int`` is the real one of the signed seed string."""
    rec = ff.valid_record()
    rec["g8"] = ff.hurdle(se_confirm_1=5.0 / 3.6, h448_look_rate=60.0, discordant=100)
    rec["g9"] = ff.hurdle(se_confirm_1=5.0 / 3.6, h448_look_rate=60.0, discordant=100)
    rec["g6"] = {"se_per_1000": 10.0, "margin_per_1000": 30.0}
    rec["g3"] = g3_entry(5.0)
    rec["statistics"]["seed_int"] = oracle.SEED_INT
    rec.update(overrides)
    return ff.reprice(rec)


def g3_entry(m3_pts: float) -> dict:
    """A G3 entry whose margin is ``m3_pts`` (m3 = gap + 3.6 x se3, so the gap is chosen)."""
    entry = dict(ff.valid_record()["g3"])
    entry["gap_pts"] = m3_pts - 3.6 * entry["se3"]
    entry["m3_pts"] = m3_pts
    return entry


def hurdle(margin: float, *, h448_look_rate: float = 1000.0) -> dict:
    """A G8/G9 entry with the given margin (per 1,000) that is not demoted."""
    return ff.hurdle(se_confirm_1=margin / 3.6, h448_look_rate=h448_look_rate, discordant=100)


def record_text(rec: dict) -> str:
    return json.dumps(rec, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), "-c", "user.name=test", "-c",
                    "user.email=test@example.com", "-c", "commit.gpgsign=false", *args],
                   check=True, capture_output=True)


def publish(root: Path, rec: dict) -> str:
    """Commit the freeze pair (``.json`` and the ``.md`` naming its SHA-256) under ``root/docs``;
    return the record's SHA-256."""
    sha = hashlib.sha256(record_text(rec).encode("utf-8")).hexdigest()
    (root / "docs" / "clean-tlog-freeze.json").write_text(record_text(rec), encoding="utf-8")
    (root / "docs" / "clean-tlog-freeze.md").write_text(
        f"# Freeze\n\nRecord: docs/clean-tlog-freeze.json, SHA-256 {sha}\n", encoding="utf-8")
    _git(root, "add", "docs")
    _git(root, "commit", "-qm", "freeze")
    return sha


def header(rec: dict, record_sha256: str) -> dict:
    """The run header (everything in ``run.json`` but ``files``) consistent with ``rec``."""
    def fingerprint(set_name: str, model: str) -> dict:
        base = dict(rec["decode"][RECORD_DECODE[set_name]])
        if model == "labels_sukun":
            base.update(tau_s=rec["tau_s"]["value"], reported_tau_s=list(rec["tau_s"]["reported"]))
        return base

    identities = {
        "base": {"revision": rec["pins"]["base_model"]["revision"]},
        "h448": {"sha256": rec["pins"]["h448_sha256"]},
        **{arm: {"sha256": rec["keepers"][arm]["sha256"], "weights": "ema", "arm": arm}
           for arm in ARMS},
    }
    return {
        "schema": "clean-tlog-verdict-grades/1",
        "freeze_record_sha256": record_sha256,
        "pins": {"muraja_commit": rec["pins"]["muraja_commit"],
                 "harness_binary_sha256": rec["pins"]["harness_binary_sha256"],
                 "quran_db_sha256": rec["pins"]["quran_db_sha256"]},
        "models": {model: {"identity": identities[model],
                           "fingerprints": {s: fingerprint(s, model) for s in SETS}}
                   for model in MODELS},
        "ungradable": [],
    }


def write(run_dir: Path, rec: dict, record_sha256: str, *, edit=None, header_edit=None) -> Path:
    """Write a complete run through ``verdict_grades.write_run``. ``edit(rows_by_key)`` and
    ``header_edit(header)`` mutate the data before it is written (the refusal tests)."""
    from training import verdict_grades

    rows = all_rows()
    head = header(rec, record_sha256)
    if edit is not None:
        edit(rows)
    if header_edit is not None:
        header_edit(head)
    verdict_grades.write_run(
        run_dir, header=head,
        grades={verdict_grades.GradeKey(*key): value for key, value in rows.items()})
    return run_dir


@contextlib.contextmanager
def checkout(tmp_path: Path, *, rec: dict | None = None, state: str = "committed"):
    """A throwaway checkout the freeze guard is pointed at, yielding ``(root, record_sha256)``.

    ``state`` is how the freeze pair sits in it: ``committed`` (the only freeze), ``missing``,
    ``untracked`` or ``edited`` (committed, then the record changed on disk)."""
    from training import freeze_guard

    rec = rec or record()
    root = tmp_path / "checkout"
    (root / "docs").mkdir(parents=True)
    (root / "README.md").write_text("repo\n", encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", "README.md")
    _git(root, "commit", "-qm", "init")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(freeze_guard, "REPO_ROOT", root)
        patch.setattr(freeze_guard, "FREEZE_DOC", root / "docs" / "clean-tlog-freeze.md")
        patch.setattr(freeze_guard, "FREEZE_RECORD", root / "docs" / "clean-tlog-freeze.json",
                      raising=False)
        if state == "missing":
            sha = hashlib.sha256(record_text(rec).encode("utf-8")).hexdigest()
        elif state == "untracked":
            sha = hashlib.sha256(record_text(rec).encode("utf-8")).hexdigest()
            (root / "docs" / "clean-tlog-freeze.json").write_text(record_text(rec), encoding="utf-8")
            (root / "docs" / "clean-tlog-freeze.md").write_text(
                f"Record: docs/clean-tlog-freeze.json, SHA-256 {sha}\n", encoding="utf-8")
        else:
            sha = publish(root, rec)
            if state == "edited":
                (root / "docs" / "clean-tlog-freeze.json").write_text("{}\n", encoding="utf-8")
        yield root, sha


def readout(tmp_path: Path, *, rec: dict | None = None, edit=None, header_edit=None,
            state: str = "committed") -> dict:
    """Commit a freeze in a throwaway checkout, write a run beside it and read it out
    (``training.verdict_readout.run(run_dir)`` with the guard pointed at the checkout)."""
    from training import verdict_readout

    rec = rec or record()
    with checkout(tmp_path, rec=rec, state=state) as (_, sha):
        run_dir = write(tmp_path / "run", rec, sha, edit=edit, header_edit=header_edit)
        return verdict_readout.run(run_dir)
