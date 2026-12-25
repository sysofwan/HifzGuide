"""A synthetic checkout that holds every input of the clean-tlog freeze (#409, round 3).

Test support, not production code (like ``freeze_fixtures``): ``build(directory)`` makes a git
repository the collector can run on end to end.

* Real bytes, copied from this checkout: every input that already exists and that the signed
  text pins by digest, plus the committed base/h448 baseline data the sections are computed from
  (the sizing words, the frame, the verdicts, qdat's decodes and report, ``data/quran.db`` ...).
  ``fresh.confirm.1``'s manifest is never copied or read: a placeholder stands in for it.
* Trimmed: both fresh.look dial manifests keep the truth panel's items and 25 other gating items,
  so S1 still joins its panel and S3 reads 150-odd items instead of 2,798 (a full S3 pass is
  about 50 s of alignment). The collector must therefore not tie the dial manifests to the
  digests another record lists for them.
* Synthetic (no arm exists, and none is decoded or opened): each arm's keeper evidence, the
  deliberate-take log (the first 100 ``mid_word`` sites whole), the take references, both take
  decode manifests with their provenance, the seen-ayat list, a remedies file and an amendment-2
  document it names, and a fake harness directory at the pin (a shell script that prints a build
  record, and a copy of the committed database with its ``core_meta`` marker so
  ``require_grader_database`` accepts it; the sizing provenance records that copy's byte digest).

``shared(tmp_path_factory)`` builds the checkout once per test session and hands every xdist
worker the same read-only one (a lock file beside the workers' base temp directories); a test
that changes it takes ``working_copy`` first, a cheap local clone.

Three commits: the copied inputs, the amendment-2 document, then the synthetic files and the
trimmed manifests. ``Facts`` holds what the tests compare the collector's output with.
"""

from __future__ import annotations

import fcntl
import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import stat
import subprocess
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

from tadabur import deliberate_takes
from training import freeze_fixtures as fixtures
from training import muraja_policy as mp
from training.freeze_inputs import INPUT_SPECS
from training.tashkeel_eval import SHORT_VOWELS

REPO = Path(__file__).resolve().parents[2]
PIN = mp.SUKUN_COMMIT
ARMS = ("control", "labels_sukun")

DELIBERATE = "tools/tadabur/deliberate_takes"
SITES = f"{DELIBERATE}/sites.jsonl"
TAKE_LOG = f"{DELIBERATE}/takes.jsonl"
REFERENCES = f"{DELIBERATE}/references.jsonl"
TAKE_DECODES = {model: f"{DELIBERATE}/decodes/{model}/manifest.json.gz"
                for model in ("base", "h448")}
TAKE_PROVENANCE = {model: f"{DELIBERATE}/decodes/{model}/provenance.json"
                   for model in ("base", "h448")}
QDAT_REPORT = "tools/tadabur/nonpro_eval/report.json"
SEEN_AYAT = "tools/training/label_run/2026-12-07-full-r2/seen_ayat.json"
LABEL_MANIFEST = "tools/training/label_run/2026-12-07-full-r2/labels.manifest.json"
REMEDIES = "docs/clean-tlog-freeze-remedies.json"
AMENDMENT_2 = "docs/clean-tlog-preregistration-amendment-2.md"
FRESH_PROVENANCE = "tools/tadabur/tlog/fresh/provenance.json"
SEALED = "tools/tadabur/tlog/fresh/confirm.1.jsonl"
DIAL = {"base": "tools/tadabur/confidence_dial/base/manifest.json.gz",
        "h448": "tools/tadabur/confidence_dial/h448/manifest.json.gz"}
PANEL_DRAW = "tools/tadabur/truth_panel/draw.json"
SIZING_PROVENANCE = "tools/tadabur/substitution_sizing/provenance.json"
EXTRA_COPIES = (
    "docs/clean-tlog-preregistration.md", "docs/clean-tlog-preregistration-amendment-1.md",
    FRESH_PROVENANCE, QDAT_REPORT, "tools/tadabur/look_mistake/extension_1",
)
#: Inputs this module writes itself, so the copy loop leaves them alone.
SYNTHETIC = {TAKE_LOG, REFERENCES, SEEN_AYAT, *TAKE_DECODES.values(), *TAKE_PROVENANCE.values(),
             *(f"tools/training/arm_runs/{arm}/{name}.json"
               for arm in ARMS for name in ("completion", "run_config", "provenance"))}
KEPT_SITES = 100
TRIMMED_OTHER_ITEMS = 25


def git(root: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@e.x",
         "-c", "commit.gpgsign=false", *args], check=True, capture_output=True, text=True)
    return done.stdout.strip()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, value, *, gz: bool = False) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(gzip.compress(data, mtime=0) if gz else data)
    return data


def write_jsonl(path: Path, rows) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                   for row in rows).encode("utf-8")
    path.write_bytes(data)
    return data


def read_gz_json(path: Path):
    return json.loads(gzip.decompress(Path(path).read_bytes()).decode("utf-8"))


def _copy(relative: str, root: Path) -> None:
    source, target = REPO / relative, root / relative
    if source.is_dir():
        shutil.copytree(source, target)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def _fake_harness(directory: Path) -> Path:
    """``<directory>/<pin>/``: the script, the committed database and ``harness.json``."""
    folder = directory / PIN
    folder.mkdir(parents=True)
    build = {"protocol_version": mp.HARNESS_PROTOCOL, "muraja_commit": PIN, "scoring_keys": []}
    binary = folder / "muraja_harness"
    binary.write_bytes(f"#!/bin/sh\ncat > /dev/null\necho '{json.dumps(build)}'\n".encode())
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    database = folder / "quran.db"
    shutil.copyfile(REPO / "data" / "quran.db", database)
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE core_meta (key TEXT PRIMARY KEY, value TEXT)")
        connection.execute(
            "INSERT INTO core_meta (key, value) VALUES ('word_numbering', 'uthmani')")
    (folder / "layout.db").write_bytes(b"layout\n")
    (folder / "harness.json").write_text(json.dumps({
        "muraja_commit": PIN, "compiler": "swiftc", "binary": str(binary),
        "quran_db": str(folder / "quran.db"), "layout_db": str(folder / "layout.db"),
        "quran_db_sha256": "7" * 64}), encoding="utf-8")
    return directory


def _trimmed_dial_manifests(root: Path) -> None:
    draw = json.loads((root / PANEL_DRAW).read_text(encoding="utf-8"))
    panel = {f"{item['split']}:{item['shard_file']}:{item['row']}" for item in draw["items"]}
    base = read_gz_json(root / DIAL["base"])
    others = [item["key"] for item in base["items"]
              if item["gating"] and item["key"] not in panel][:TRIMMED_OTHER_ITEMS]
    keep = panel | set(others)
    for model, relative in DIAL.items():
        manifest = read_gz_json(REPO / relative)
        manifest["items"] = [item for item in manifest["items"] if item["key"] in keep]
        write_json(root / relative, manifest, gz=True)


def _sites() -> list[dict]:
    return [json.loads(line) for line in
            (REPO / SITES).read_text(encoding="utf-8").splitlines() if line.strip()]


def _haraka_name(char: str) -> str:
    return {"َ": "fatha", "ُ": "damma", "ِ": "kasra"}[char]


FILLER_WORD = "كَتَبَ"       # stands in for the window's other phonetic words


def _reference_rows(sites: list[dict]) -> list[dict]:
    """One row per site: the window's reference, ``site_word`` at its place in the window, and
    ``reference_index`` = that word's offset + ``site_index`` (principal r13 §3)."""
    rows = []
    for site in sites:
        word, index = site["site_word"], site["site_index"]
        assert word[index + 1] in SHORT_VOWELS, site["site_id"]
        position = site["word_index"] - site["window_start"]
        words = [FILLER_WORD] * len(site["words"])
        words[position] = word
        starts = [sum(len(earlier) + 1 for earlier in words[:number])
                  for number in range(len(words))]
        offset = starts[position]
        rows.append({"site_id": site["site_id"], "reference": " ".join(words),
                     "word_offsets": starts, "reference_index": offset + index,
                     "prescribed": _haraka_name(word[index + 1]), "rule": "plain"})
    return rows


def _take_rows(sites: list[dict]) -> list[dict]:
    rows = []
    for site in sites[:KEPT_SITES]:
        for order, intent in enumerate(("correct", "drop"), start=1):
            row = {"site_id": site["site_id"], "intent": intent, "order": order, "take_n": 1,
                   "device": "mac",
                   "sha256": sha(f"{site['site_id']}|{intent}".encode()),
                   "duration": 3.5, "kept": True,
                   "audio_filename": deliberate_takes.take_filename(site["site_id"], intent, 1),
                   "recorded_at": "2026-12-24T09:00:00+00:00"}
            deliberate_takes.validate_row(row)
            rows.append(row)
    return rows


def followed_by(model: str, index: int) -> bool:
    """Whether ``model`` decodes the mushaf's haraka on site ``index``'s drop take."""
    return index % 4 in ((0, 1) if model == "base" else (0, 2))


def dropped_text(reference: str, carrier: int) -> str:
    return reference[:carrier + 1] + reference[carrier + 2:]


def _take_manifest(model: str, root: Path, sites, references, takes, digests) -> dict:
    producer = read_gz_json(REPO / DIAL[model])["producer"]
    by_site = {row["site_id"]: row for row in references}
    index_of = {site["site_id"]: number for number, site in enumerate(sites)}
    site_by_id = {site["site_id"]: site for site in sites}
    items = []
    for take in takes:
        site_id, intent = take["site_id"], take["intent"]
        site, reference = site_by_id[site_id], by_site[site_id]
        text = reference["reference"]
        if intent == "drop" and not followed_by(model, index_of[site_id]):
            text = dropped_text(text, reference["reference_index"])
        items.append({
            "key": f"{site_id}#{intent}#{take['take_n']}", "site_id": site_id, "intent": intent,
            "take_n": take["take_n"], "audio_filename": take["audio_filename"],
            "wav_sha256": take["sha256"], "audio_samples": 48000, "surah": site["surah"],
            "ayah": site["ayah"], "window_start": site["window_start"],
            "window_end": site["window_end"],
            "checks": [{"flush": True, "hop": text, "overlap": ""}]})
    items.sort(key=lambda item: item["key"])
    return {"producer": producer, "items": items,
            "frame": {"source": "deliberate_takes", "takes": len(items), **digests}}


def _arm_evidence(root: Path) -> dict:
    keepers = {}
    for arm in ARMS:
        steps = json.loads((REPO / f"tools/training/arms/{arm}.json").read_text())["steps"]
        checkpoint = sha(f"synthetic keeper {arm}".encode())
        folder = f"tools/training/arm_runs/{arm}"
        write_json(root / folder / "completion.json",
                   {"step": steps, "checkpoint_sha256": checkpoint, "tlog_rows": 1000})
        write_json(root / folder / "run_config.json",
                   {"arm": arm, "ema_decay": 0.999, "steps": steps})
        write_json(root / folder / "provenance.json",
                   {"kind": "train", "parents": [{"name": "h448",
                                                  "sha256": fixtures.H448_SHA256}]})
        keepers[arm] = {"sha256": checkpoint, "step": steps}
    return keepers


@dataclass
class Facts:
    keepers: dict
    discordant: int
    kept_sites: list[str]
    take_log_sha256: str
    references_sha256: str
    harness_binary_sha256: str
    database_sha256: str
    amendment_commit: str
    remedies: list[dict]
    sitting_commits: dict = field(default_factory=dict)


@dataclass
class CollectRepo:
    root: Path
    harness_root: Path
    facts: Facts


def build(directory: Path) -> CollectRepo:
    root = directory / "repo"
    root.mkdir(parents=True)
    git(root, "init", "-q")
    for spec in INPUT_SPECS:
        if spec.path in SYNTHETIC or spec.path == SEALED or not (REPO / spec.path).exists():
            continue
        if not (root / spec.path).exists():
            _copy(spec.path, root)
    for relative in EXTRA_COPIES:
        if not (root / relative).exists():
            _copy(relative, root)
    (root / SEALED).parent.mkdir(parents=True, exist_ok=True)
    (root / SEALED).write_text("placeholder\n", encoding="utf-8")   # never the real manifest
    git(root, "add", "-A")
    git(root, "commit", "-qm", "copied inputs")

    (root / AMENDMENT_2).write_text("A synthetic second amendment.\n", encoding="utf-8")
    git(root, "add", AMENDMENT_2)
    git(root, "commit", "-qm", "amendment 2")
    amendment_commit = git(root, "rev-parse", "HEAD")

    _trimmed_dial_manifests(root)
    keepers = _arm_evidence(root)
    sites = _sites()
    references = _reference_rows(sites)
    takes = _take_rows(sites)
    take_log = write_jsonl(root / TAKE_LOG, takes)
    reference_bytes = write_jsonl(root / REFERENCES, references)
    digests = {"take_log_sha256": sha(take_log), "references_sha256": sha(reference_bytes),
               "site_list_sha256": sha((REPO / SITES).read_bytes())}
    for model in ("base", "h448"):
        manifest = _take_manifest(model, root, sites, references, takes, digests)
        write_json(root / TAKE_DECODES[model], manifest, gz=True)
        write_json(root / TAKE_PROVENANCE[model], {
            "kind": "eval", "parents": [manifest["producer"]["identity"]],
            "data_slices": [{"role": "deliberate_takes", "rows": len(manifest["items"])}],
            "label_files": [{"path": TAKE_LOG, "sha256": digests["take_log_sha256"]}]})
    label_digest = sha((root / LABEL_MANIFEST).read_bytes())
    write_json(root / SEEN_AYAT, {"label_set_manifest_sha256": label_digest,
                                  "ayat": ["1:1", "2:255"]})

    harness_root = _fake_harness(directory / "harness")
    database_sha256 = sha((harness_root / PIN / "quran.db").read_bytes())
    provenance = json.loads((root / SIZING_PROVENANCE).read_text(encoding="utf-8"))
    for entry in provenance["data_slices"]:
        if entry.get("kind") == "grader_database":
            entry["sha256"] = database_sha256
    write_json(root / SIZING_PROVENANCE, provenance)

    remedies = [{"kind": "owner_amendment", "bar": "S3", "commit": amendment_commit,
                 "date": "2026-12-24"}]
    write_json(root / REMEDIES, remedies)
    git(root, "add", "-A")
    git(root, "commit", "-qm", "synthetic evidence")

    discordant = sum(followed_by("base", i) != followed_by("h448", i)
                     for i in range(KEPT_SITES))
    facts = Facts(
        keepers=keepers, discordant=discordant,
        kept_sites=[site["site_id"] for site in sites[:KEPT_SITES]],
        take_log_sha256=digests["take_log_sha256"],
        references_sha256=digests["references_sha256"],
        harness_binary_sha256=sha((harness_root / PIN / "muraja_harness").read_bytes()),
        database_sha256=database_sha256, amendment_commit=amendment_commit, remedies=remedies,
        sitting_commits={
            path: git(root, "log", "-1", "--format=%H", "--", path)
            for path in ("tools/tadabur/look_mistake/verdicts.jsonl", TAKE_LOG)})
    return CollectRepo(root, harness_root, facts)


def shared(tmp_path_factory) -> CollectRepo:
    """The session's one checkout, built by whichever worker gets the lock first. Read-only."""
    base = tmp_path_factory.getbasetemp()
    if os.environ.get("PYTEST_XDIST_WORKER"):
        base = base.parent                    # every worker's own base temp lives under it
    directory = base / "freeze-collect-shared"
    ready = directory / "facts.json"          # written last: its presence means "built"
    base.mkdir(parents=True, exist_ok=True)
    with (base / "freeze-collect-shared.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not ready.exists():
            built = build(directory)
            ready.write_text(json.dumps(asdict(built.facts)), encoding="utf-8")
    return CollectRepo(directory / "repo", directory / "harness",
                       Facts(**json.loads(ready.read_text(encoding="utf-8"))))


def working_copy(source: CollectRepo, directory: Path) -> CollectRepo:
    """A private, writable clone of the shared checkout, for a test that changes its history."""
    root = directory / "repo"
    subprocess.run(["git", "clone", "-q", "--local", str(source.root), str(root)],
                   check=True, capture_output=True)
    return CollectRepo(root, source.harness_root, source.facts)


@contextmanager
def committed_change(root: Path, relative: str, data: bytes):
    """Replace ``relative`` with ``data`` in a new commit, and drop the commit afterwards."""
    previous = git(root, "rev-parse", "HEAD")
    (root / relative).write_bytes(data)
    git(root, "add", relative)
    git(root, "commit", "-qm", f"change {relative}")
    try:
        yield
    finally:
        git(root, "reset", "-q", "--hard", previous)


@contextmanager
def removed(root: Path, relative: str):
    """``relative`` deleted from the checkout (staged), restored afterwards."""
    git(root, "rm", "-q", "--", relative)
    try:
        yield
    finally:
        git(root, "reset", "-q", "--hard", "HEAD")


def grade_all(decodes, harness) -> dict:
    """The stand-in qdat grader: each key's (flagged, graded), differing by model."""
    calls = grade_all.calls
    calls.append({"keys": {model: sorted(rows) for model, rows in decodes.items()},
                  "harness": harness})
    out = {}
    for model, rows in decodes.items():
        out[model] = {key: ((1 if (number % (3 if model == "base" else 5)) == 0 else 0), 6)
                      for number, key in enumerate(sorted(rows))}
    return out


grade_all.calls = []
