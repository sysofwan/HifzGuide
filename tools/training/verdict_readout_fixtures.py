"""Synthetic grade files and a matching freeze, for the verdict readout tests (#348, PR 2).

Test support, not production code. It builds, from rules, the word rows a verdict grade run holds
for base, h448, ``control`` and ``labels_sukun`` and writes them through
``training.verdict_grades.write_run``, the one writer of the grade-file format that #410's grade
step will also call. Nothing here is a measurement and no arm was decoded: every row is generated
from the modular rules below, which differ by model so each bar has something to read.

The row fields (``verdict_grades.ROW_FIELDS``) are the sizing words' (``tadabur.substitution_sizing``
``item_rows``) with ``cluster`` (surah for tlog sets, reciter for qdat) in place of ``surah`` and
``margin`` (the dial's measured word margin, finite for every word as the producer
``confidence_dial_produce.produced_item`` writes it) added.

Frozen inputs (R1.1). The readout derives the expected item universe from two committed inputs
named in the freeze record, read from the checkout and digest-checked against
``record["inputs"]``. This module writes SYNTHETIC versions of them (``frozen_inputs``) with the
layouts of the committed files; the real ``confirm.1.jsonl`` is sealed and is never opened or
hashed, here or by any test (``watch_confirm_1`` fails a test that does):

* ``fresh_confirm_1_manifest`` (``tools/tadabur/tlog/fresh/confirm.1.jsonl``), one JSON row per
  item with the layout of ``look.jsonl``: ``split``, ``shard_file``, ``row`` (the item key is
  ``"<split>:<shard_file>:<row>"``), ``assigned_label`` (``"surah:ayah"``, ``null`` for an item
  with no ayah), ``stratum`` (``"gating"`` or ``"reported:<why>"``). Cluster = the label's surah;
  gating = ``stratum == "gating"``.
* ``qdat_decodes_base`` (``tools/tadabur/nonpro_eval/qdat/decodes.base.jsonl.gz``), the 1,505-item
  qdat population with ``key``, ``reciter`` (the cluster), ``surah_ayah`` and the layout's other
  fields. The committed ``qdat/worklist.jsonl`` is the 343-site owner worklist, not the population
  and carries no reciter, so it cannot be the universe.
"""

from __future__ import annotations

import builtins
import contextlib
import functools
import gzip
import hashlib
import io
import json
import os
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
                "key": key, "word": word, "cluster": cluster, "gating": set_name == QDAT or i // 10 != 4,
                "graded": graded, "flagged": False, "causes": [], "pairs": [],
                "letters": {"ب": 1, **({"ط": 1} if has_tah else {})},
                "swaps": [], "drops": [],
                "slots": {"fatha": 0, "damma": 0, "kasra": 0},
                "drop_slots": {"fatha": 0, "damma": 0, "kasra": 0},
                # The producer measures a finite margin for every word it emits, graded or not.
                "margin": float((i * 7 + cluster * 3) % 13 - 2),
            }
            if graded:
                residue = (i * 3 + cluster) % 20
                flagged = residue < flags_per_20 or not row["gating"]
                if (set_name == CONFIRM_1 and scoring == "strict" and row["gating"]
                        and model in ("control", "labels_sukun") and residue == 19):
                    # An arm flag h448 does not carry, so OP_CLASSES sees added and removed.
                    flagged = True
                row.update({
                    "flagged": flagged,
                    "causes": ["other_consonant"] if flagged else [],
                    "slots": {"fatha": 2, "damma": 1, "kasra": 1},
                    "drop_slots": {"fatha": 2, "damma": 1, "kasra": 0},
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


# --- the frozen inputs the expected universe comes from (R1.1) --------------------------------

FROZEN_INPUT_PATHS = {
    "fresh_confirm_1_manifest": "tools/tadabur/tlog/fresh/confirm.1.jsonl",
    "qdat_decodes_base": "tools/tadabur/nonpro_eval/qdat/decodes.base.jsonl.gz",
}
ITEMS_PER_CLUSTER = WORDS // 10
#: Items the signed rule (prereg §3) leaves out of every model alike, one per reason, with the
#: ayah each really sits on. ``no_ayah``: the manifest row has no ``assigned_label``.
UNGRADABLE_ITEMS = {
    "55:17": {"set": CONFIRM_1, "key": "fresh_confirm_1:55:0", "label": "55:17"},
    "90:8-10": {"set": CONFIRM_1, "key": "fresh_confirm_1:90:0", "label": "90:9"},
    "106:1-4": {"set": CONFIRM_1, "key": "fresh_confirm_1:106:0", "label": "106:3"},
    "no_ayah": {"set": CONFIRM_1, "key": "fresh_confirm_1:7:9", "label": None},
}
QDAT_UNGRADABLE_ITEM = {"set": QDAT, "key": "qdat:155:0", "label": "55:17", "cluster": 155}


def items(set_name: str) -> list[dict]:
    """The gradable items of a set: key, cluster, ayah and item-level gating (the fifth item of a
    cluster is reported, not gating, in fresh.confirm.1; every qdat item gates)."""
    return [{"key": f"{set_name}:{cluster}:{k}", "cluster": cluster, "ayah": k + 1,
             "gating": set_name == QDAT or k != 4}
            for cluster in CLUSTERS[set_name] for k in range(ITEMS_PER_CLUSTER)]


def _jsonl(rows: list[dict]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                   for row in rows).encode("utf-8")


def _gzip(payload: bytes) -> bytes:
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0) as out:
        out.write(payload)
    return buffer.getvalue()


def _confirm_row(key: str, label: str | None, gating: bool, stratum: str | None = None) -> dict:
    split, shard_file, row = key.split(":")
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return {"assigned_label": label, "audio_path": f"{key}.flac", "audio_sha256": digest,
            "decode_mode": "whole_clip", "filename_label": label, "group_key": f"{key}.flac",
            "id_floor_ok": True, "label_source": "both", "row": int(row),
            "shard_file": shard_file, "split": split, "straddles": False,
            "stratum": stratum or ("gating" if gating else "reported:below_bar"),
            "u": int(digest[:15], 16)}


def _qdat_row(key: str, reciter, label: str) -> dict:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return {"key": key, "audio_filename": key.split(":")[-2] + key.split(":")[-1],
            "audio_sha256": digest, "surah_ayah": label, "word_from": 0, "word_to": 5,
            "reciter": reciter, "start_sample": 0, "end_sample": 16000}


def frozen_inputs(extra_items=(), *, string_reciters: bool = False) -> dict[str, bytes]:
    """The synthetic bytes of the two inputs, by record input name. ``extra_items`` are the
    ungradable (or other) items to add, as ``UNGRADABLE_ITEMS`` entries; ``string_reciters``
    writes qdat reciters as ``"s101"`` like the committed decodes."""
    confirm = [_confirm_row(item["key"], f"{item['cluster']}:{item['ayah']}", item["gating"])
               for item in items(CONFIRM_1)]
    qdat = [_qdat_row(item["key"], f"s{item['cluster']}" if string_reciters else item["cluster"],
                      f"{item['cluster'] % 100}:{item['ayah']}") for item in items(QDAT)]
    for extra in extra_items:
        if extra["set"] == CONFIRM_1:
            confirm.append(_confirm_row(extra["key"], extra["label"], extra.get("gating", True)))
        else:
            cluster = extra["cluster"]
            qdat.append(_qdat_row(extra["key"], f"s{cluster}" if string_reciters else cluster,
                                  extra["label"]))
    confirm.sort(key=lambda row: (row["split"], row["shard_file"], row["row"]))
    qdat.sort(key=lambda row: row["key"])
    return {"fresh_confirm_1_manifest": _jsonl(confirm),
            "qdat_decodes_base": _gzip(_jsonl(qdat))}


def attach_inputs(rec: dict, inputs: dict[str, bytes]) -> dict:
    """Point the record's two inputs at these bytes (path and SHA-256); return ``rec``."""
    for name, payload in inputs.items():
        rec["inputs"][name] = {"path": FROZEN_INPUT_PATHS[name],
                               "sha256": hashlib.sha256(payload).hexdigest()}
    return rec


@contextlib.contextmanager
def watch_confirm_1():
    """Yield the list of every file named ``confirm.1.jsonl`` that gets opened for reading.

    The real committed one (sealed until the freeze) is never to be opened: opening it raises
    ``AssertionError`` at once, so a test that reaches it fails instead of reading it."""
    real = (Path(__file__).resolve().parents[2] / FROZEN_INPUT_PATHS["fresh_confirm_1_manifest"]
            ).resolve()
    opened: list[str] = []
    original = builtins.open

    def spy(file, mode="r", *args, **kwargs):
        if (isinstance(file, (str, os.PathLike)) and Path(file).name == "confirm.1.jsonl"
                and "r" in str(mode)):
            if Path(file).resolve() == real:
                raise AssertionError("the sealed confirm.1 manifest must never be opened")
            opened.append(str(file))
        return original(file, mode, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(builtins, "open", spy)
        patch.setattr(io, "open", spy)
        yield opened


# --- the training logs and the amendments the readout reads from the checkout (PR 3b-i) ------

#: The registered steps of the synthetic keepers (``ff.valid_record``'s) and their log cadence.
ARM_STEPS = 15060
LOG_EVERY = 10
ARM_RUNS = "tools/training/arm_runs"
#: The three committed amendments, by the name the readout reports them under.
AMENDMENTS = {
    "amendment_1": "docs/clean-tlog-preregistration-amendment-1.md",
    "amendment_2": "docs/clean-tlog-preregistration-amendment-2.md",
    "amendment_3": "docs/clean-tlog-preregistration-amendment-3.md",
}
#: What each arm's ``kl_tlog`` is made of: ``(early, late)`` pairs of alternating values whose exact
#: decimal means are 0.102 / 0.0969 (control: a drop of exactly 5%, which a float subtraction
#: would read as 4.99...%) and 0.300 / 0.296 (labels_sukun: 1.33%). Elsewhere 2.0.
KL_WINDOWS = {"control": ((0.101, 0.103), (0.0960, 0.0978)),
              "labels_sukun": ((0.299, 0.301), (0.295, 0.297))}
ARM_KL_MEANS = {"control": ("0.102", "0.0969"), "labels_sukun": ("0.300", "0.296")}


def haraka_frames(step: int) -> int:
    return 100 + (step // LOG_EVERY) % 7


def haraka_match(step: int, arm: str) -> float:
    return round(0.50 + 0.01 * ((step // LOG_EVERY) % 5) + (0.02 if arm == "labels_sukun" else 0),
                 2)


def haraka_different(step: int, arm: str) -> float:
    return round(0.20 + 0.01 * ((step // LOG_EVERY) % 3), 2)


def arm_log_rows(arm: str, *, steps: int = ARM_STEPS, log_every: int = LOG_EVERY) -> list[dict]:
    """The rows of a synthetic ``metrics.jsonl``: a training row per logged step, and the
    evaluation rows (no ``total``) the real logs interleave, two of them inside the windows."""
    (early, late) = KL_WINDOWS[arm]
    rows = []
    for step in range(log_every, steps + 1, log_every):
        pair = (early if steps - 6000 < step <= steps - 4500 else
                late if steps - 4500 < step <= steps - 3000 else (2.0, 2.0))
        rows.append({"step": step, "total": 1.0, "kl_tlog": pair[(step // log_every) % 2],
                     "haraka_agreement_tlog": haraka_match(step, arm),
                     "haraka_wrong_tlog": haraka_different(step, arm),
                     "haraka_frames_tlog": haraka_frames(step)})
        if step % 2000 == 0 or step == steps:
            rows.append({"step": step, "overall_agreement": 0.9, "nonblank_agreement": 0.8})
    return rows


def jsonl_bytes(rows: list[dict]) -> bytes:
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode("utf-8")


def arm_log(arm: str) -> bytes:
    return jsonl_bytes(arm_log_rows(arm))


def arm_run_config(arm: str) -> bytes:
    return (json.dumps({"arm": arm, "steps": ARM_STEPS, "log_every": LOG_EVERY,
                        "cooldown_steps": 3000}, sort_keys=True) + "\n").encode("utf-8")


def real_amendment(name: str) -> bytes:
    """The real committed amendment's bytes: the readout pins their digests."""
    return (Path(__file__).resolve().parents[2] / AMENDMENTS[name]).read_bytes()


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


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
    attach_inputs(rec, default_inputs())
    for arm in ARMS:
        rec["keepers"][arm]["run_config_sha256"] = hashlib.sha256(
            arm_run_config(arm)).hexdigest()
    rec.update(overrides)
    return ff.reprice(rec)


@functools.cache
def default_inputs() -> dict[str, bytes]:
    return frozen_inputs()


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
def checkout(tmp_path: Path, *, rec: dict | None = None, state: str = "committed",
             inputs: dict[str, bytes] | None = None, amendments: dict | None = None,
             amendment_tamper=(), amendment_uncommitted=(), arm_logs: dict | None = None,
             arm_log_pins: dict | None = None,
             arm_log_uncommitted=(), run_configs: dict | None = None):
    """A throwaway checkout the freeze guard is pointed at, yielding ``(root, record_sha256)``.

    ``state`` is how the freeze pair sits in it: ``committed`` (the only freeze), ``missing``,
    ``untracked`` or ``edited`` (committed, then the record changed on disk). The synthetic frozen
    inputs (``inputs``, default ``default_inputs()``) are committed first, at the record's paths.

    Since PR 3b-i the first commit also holds the three real amendments and each arm's synthetic
    ``metrics.jsonl`` and ``run_config.json``. ``amendments`` maps ``amendment_1``..``3`` to other
    bytes (``None`` leaves the file out); ``amendment_tamper`` appends a byte to the named
    working-tree files after the commit; ``amendment_uncommitted`` names amendments that sit in the
    working tree with the right bytes but are never committed (kept out of every later
    ``git add`` by the checkout's own exclude file). ``arm_logs`` replaces an arm's committed log (``None`` leaves it out);
    ``arm_log_pins`` is the digest the readout is told to pin (default: the committed bytes');
    ``arm_log_uncommitted`` names arms whose working-tree log gets an extra newline after the
    commit, the pin following the working-tree bytes (so only the committed check can refuse);
    ``run_configs`` replaces an arm's committed ``run_config.json``."""
    import importlib.util

    from training import freeze_guard

    rec = rec or record()
    root = tmp_path / "checkout"
    (root / "docs").mkdir(parents=True)
    (root / "README.md").write_text("repo\n", encoding="utf-8")
    for name, payload in (default_inputs() if inputs is None else inputs).items():
        target = root / rec["inputs"][name]["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    for name, path in AMENDMENTS.items():
        payload = real_amendment(name) if amendments is None or name not in amendments \
            else amendments[name]
        if payload is not None:
            (root / path).write_bytes(payload)
    logs = {arm: (arm_logs or {}).get(arm, arm_log(arm)) for arm in ARMS}
    pins = {arm: (arm_log_pins or {}).get(arm, _sha(logs[arm] or b"")) for arm in ARMS}
    for arm in ARMS:
        directory = root / ARM_RUNS / arm
        directory.mkdir(parents=True)
        if logs[arm] is not None:
            (directory / "metrics.jsonl").write_bytes(logs[arm])
        (directory / "run_config.json").write_bytes(
            (run_configs or {}).get(arm, arm_run_config(arm)))
    _git(root, "init", "-q")
    with (root / ".git" / "info" / "exclude").open("a", encoding="utf-8") as exclude:
        for name in amendment_uncommitted:  # no later ``git add -A`` may stage them
            exclude.write(f"/{AMENDMENTS[name]}\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "init")
    for arm in arm_log_uncommitted:
        with (root / ARM_RUNS / arm / "metrics.jsonl").open("ab") as handle:
            handle.write(b"\n")
        pins[arm] = _sha((root / ARM_RUNS / arm / "metrics.jsonl").read_bytes())
    for name in amendment_tamper:
        with (root / AMENDMENTS[name]).open("ab") as handle:
            handle.write(b"\n")
    with pytest.MonkeyPatch.context() as patch:
        if importlib.util.find_spec("training.verdict_arm_logs") is not None:
            from training import verdict_arm_logs

            patch.setattr(verdict_arm_logs, "LOG_SHA256", pins)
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
            state: str = "committed", extra_items=(), string_reciters: bool = False,
            tamper=(), remove=(), **checkout_options) -> dict:
    """Commit a freeze in a throwaway checkout, write a run beside it and read it out
    (``training.verdict_readout.run(run_dir)`` with the guard pointed at the checkout).

    ``extra_items`` / ``string_reciters`` change the synthetic frozen inputs (and the record that
    digests them); ``tamper`` appends a byte to, and ``remove`` deletes, the named input files
    after the freeze is committed, so the record's digest no longer matches the checkout.
    ``checkout_options`` go to :func:`checkout` (the amendments and the arm logs)."""
    from training import verdict_readout

    rec = rec or record()
    inputs = frozen_inputs(extra_items, string_reciters=string_reciters)
    attach_inputs(rec, inputs)
    with checkout(tmp_path, rec=rec, state=state, inputs=inputs,
                  **checkout_options) as (root, sha):
        for name in tamper:
            with (root / rec["inputs"][name]["path"]).open("ab") as handle:
                handle.write(b"\n")
        for name in remove:
            (root / rec["inputs"][name]["path"]).unlink()
        run_dir = write(tmp_path / "run", rec, sha, edit=edit, header_edit=header_edit)
        return verdict_readout.run(run_dir)
