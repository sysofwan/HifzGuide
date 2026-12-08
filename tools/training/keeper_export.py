"""Back up a run's keeper checkpoint to the NAS and verify the copy (#346, architect r12 Q3).

The keeper is the **final step's** ``checkpoint.pt``: no "best" checkpoint is chosen, because a
metric fixed after the fact is a forking path the verdict did not pre-register. The trainer
writes ``completion.json`` atomically after its final save, and the exporter refuses a run
without one or with a record naming another step or checkpoint bytes -- an interrupted run's
last periodic save sits at the same filename. Beside the checkpoint the run's
``run_config.json`` and ``provenance.json`` are copied, and a ``SHA256SUMS`` listing binds the
three. The copy is re-hashed against the source digests; only then are the run's rolling
``checkpoint.step<N>.pt`` snapshots deleted.

The NAS layout is ``<root>/<arm>/`` with the arm one of the committed arm files in
``training/arms/``, so a name can never walk out of the root. The root is a parameter: the Mac
does the copy (``--nas-root`` defaults to :data:`NAS_CHECKPOINTS`), the CUDA box only writes the
run. Stdlib only, so this runs where torch is not installed.

Usage::

    python -m training.keeper_export export RUN_DIR --arm control [--nas-root ROOT]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

from training import lineage

#: The NAS's checkpoint tree: one folder per arm.
NAS_CHECKPOINTS = Path("/Volumes/NetBackup/HifzGuide/checkpoints")

#: What the keeper is, sorted as ``SHA256SUMS`` lists it: the weights plus the evidence that
#: defines and bounds them. The run directory is scratch, and the consumed-rows log is the only
#: per-row record of the tlog walk an ADR-0013 audit or the #345 row-coverage claim would read.
#: ``timing.json`` is absent on purpose: a timing prefix must use its own scratch ``--out-dir``,
#: so a completed run has none.
KEEPER_FILES = (
    "checkpoint.pt",
    "completion.json",
    "frame_manifest.json",
    "metrics.jsonl",
    "provenance.json",
    "run_config.json",
    "tlog_consumed.jsonl.gz",
)

#: ``distill_train`` writes this only after the final save (step, checkpoint digest, consumed
#: tlog rows).
COMPLETION_FILENAME = "completion.json"

#: The writer's periodic-save names (``distill_train.SNAPSHOT_PATTERN``), pinned by a test.
SNAPSHOT_PATTERN = "checkpoint.step*.pt"

_SHA256 = re.compile(r"[0-9a-f]{64}")

#: The committed arm files: the same set ``training.arm_run.ARM_NAMES`` reads, resolved here
#: without importing the trainer (which needs torch).
ARMS_DIR = Path(__file__).parent / "arms"

_READ_SIZE = 1 << 20


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(_READ_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def _arm_names() -> tuple[str, ...]:
    return tuple(sorted(path.stem for path in ARMS_DIR.glob("*.json")))


def _check_arm(arm: str) -> str:
    names = _arm_names()
    if arm not in names:
        raise SystemExit(
            f"{arm!r} is not an arm: the committed arms are {list(names)}; only they may name "
            "a checkpoint folder"
        )
    return arm


def _check_completion(run_dir: Path, registered_steps: object,
                      checkpoint_sha256: str, walk_rows: int) -> None:
    """Refuse a run whose record does not prove it reached its registered final step in bounds.

    The trainer writes ``completion.json`` atomically only after the final save. An
    interrupted run's latest periodic checkpoint behaves like any other file here, so without
    the record an undertrained checkpoint would be filed as the keeper and its snapshots
    dropped. The record's consumed tlog rows are the post-run bound: a control that overran
    the labelled walk never knew it, because its projection looked fine (#346 integration r2).
    """
    path = Path(run_dir) / COMPLETION_FILENAME
    if not path.is_file():
        raise SystemExit(
            f"{run_dir} has no {COMPLETION_FILENAME}: the run never reached its final step, "
            "and a periodic save from an interrupted run is not the keeper"
        )
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise SystemExit(f"{path}: {error}") from None
    if record.get("step") != registered_steps:
        raise SystemExit(
            f"{path} records step {record.get('step')!r}, not the run's registered "
            f"{registered_steps!r}: an interrupted run's last periodic save is not the keeper"
        )
    if record.get("checkpoint_sha256") != checkpoint_sha256:
        raise SystemExit(
            f"{path} records a different checkpoint digest: {run_dir / 'checkpoint.pt'} is "
            "not the final save that record names"
        )
    rows = record.get("tlog_rows")
    if not isinstance(rows, int) or isinstance(rows, bool) or rows < 0:
        raise SystemExit(
            f"{path} records no consumed tlog rows: the walk this keeper read is unknown"
        )
    if rows > walk_rows:
        raise SystemExit(
            f"{path} records {rows:,} consumed tlog rows, past the arm's walk_rows "
            f"{walk_rows:,}: this run's data is not the arm the labels cover"
        )


def _arm_walk_rows(arm: str) -> int:
    """The arm file's row cap, which the committed guard also checks before a launch."""
    path = ARMS_DIR / f"{arm}.json"
    try:
        walk_rows = json.loads(path.read_text(encoding="utf-8")).get("walk_rows")
    except ValueError as error:
        raise SystemExit(f"{path}: {error}") from None
    if not isinstance(walk_rows, int) or isinstance(walk_rows, bool):
        raise SystemExit(f"{path} records no integer walk_rows: there is no bound to check")
    return walk_rows


def _make_destination(nas_root: Path, arm: str) -> Path:
    """``<nas_root>/<arm>``, created, or a named refusal when the root is unreachable."""
    destination = Path(nas_root) / arm
    try:
        destination.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise SystemExit(
            f"cannot create {destination}: {error}: is the NAS mounted at {nas_root}? "
            "Mount it, or pass --nas-root"
        ) from None
    return destination


def _copy_atomic(source: Path, destination: Path) -> None:
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        with open(source, "rb") as reader, open(temporary, "wb") as writer:
            shutil.copyfileobj(reader, writer, _READ_SIZE)
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def export_keeper(run_dir: Path, nas_root: Path, arm: str) -> Path:
    """Copy a run's keeper to ``<nas_root>/<arm>/`` and write its ``SHA256SUMS``.

    Refuses before copying anything when the arm is not one of the committed arms, a keeper
    file is missing, the run's config records another arm, the run never completed at its
    registered step, the run's provenance names excluded lineage, or the destination already
    holds a different keeper. The completion record is what makes the checkpoint the
    **final-step** keeper: an interrupted run leaves its last periodic save at the same
    filename, and either way the arm and step bindings matter because the NAS tree is what
    the readout compares. An unreachable NAS root is a refusal naming it, not an ``OSError``
    from ``mkdir``. Re-exporting the same keeper is idempotent.

    The ``SHA256SUMS`` is written from the digests taken on the run directory **before** the
    copy, and the copy is re-hashed against them, so a short or altered copy cannot vouch for
    itself: the listing proves the NAS file equals the source, not merely that it equals
    whatever the copy ended up as.
    """
    arm = _check_arm(arm)
    run_dir = Path(run_dir)
    for name in KEEPER_FILES:
        if not (run_dir / name).is_file():
            raise SystemExit(f"{run_dir} has no {name}: a run without it has no keeper to keep")
    config_path = run_dir / "run_config.json"
    try:
        config_record = json.loads(config_path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise SystemExit(f"{config_path}: {error}") from None
    recorded = config_record.get("arm")
    if recorded != arm:
        raise SystemExit(
            f"{config_path} records arm {recorded!r}, not {arm!r}: a keeper is filed under "
            "the arm that trained it"
        )
    manifest = json.loads((run_dir / lineage.FILENAME).read_text(encoding="utf-8"))
    lineage.require_clean(manifest)

    source_digests = {name: _sha256_file(run_dir / name) for name in KEEPER_FILES}
    _check_completion(
        run_dir, config_record.get("steps"), source_digests["checkpoint.pt"],
        _arm_walk_rows(arm),
    )
    destination = _make_destination(Path(nas_root), arm)
    for name in KEEPER_FILES:
        copied = destination / name
        if copied.is_file() and _sha256_file(copied) != source_digests[name]:
            raise SystemExit(
                f"{copied} is a different keeper: the NAS copy of {name} does not match "
                f"{run_dir / name}; move the old copy aside before exporting this run"
            )
    for name in KEEPER_FILES:
        if not (destination / name).is_file():
            _copy_atomic(run_dir / name, destination / name)
    listing = "".join(f"{source_digests[name]}  {name}\n" for name in KEEPER_FILES)
    _copy_atomic_text(listing, destination / "SHA256SUMS")
    verify_keeper(destination)
    return destination


def _copy_atomic_text(text: str, path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _listed_digests(listing: Path) -> dict[str, str]:
    """The listing's digest per keeper file, refusing anything but the complete set.

    A truncated listing would otherwise verify whatever lines survived -- including an empty
    one verifying everything -- so a backup that lost ``provenance.json`` and its checksum
    line would pass and let ``drop_snapshots`` delete the only other copy.
    """
    digests: dict[str, str] = {}
    for line in listing.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, separator, name = line.partition("  ")
        if not separator or _SHA256.fullmatch(digest) is None:
            raise SystemExit(f"{listing}: {line!r} is not a sha256sum line")
        if name in digests:
            raise SystemExit(f"{listing} lists {name!r} twice")
        digests[name] = digest
    missing = [name for name in KEEPER_FILES if name not in digests]
    if missing:
        raise SystemExit(
            f"{listing} does not list {', '.join(missing)}: an incomplete listing verifies "
            "nothing"
        )
    unexpected = sorted(set(digests) - set(KEEPER_FILES))
    if unexpected:
        raise SystemExit(f"{listing} lists files that are not the keeper's: {unexpected}")
    return digests


def verify_keeper(destination: Path) -> None:
    """Re-hash every keeper file against ``SHA256SUMS``, the complete set and nothing else.

    The listing ``export_keeper`` writes holds the source run's digests, so a passing check
    says the NAS copy equals the run that trained the keeper. A listing that omits one of
    :data:`KEEPER_FILES` is a refusal, not a partial pass.
    """
    destination = Path(destination)
    listing = destination / "SHA256SUMS"
    if not listing.is_file():
        raise SystemExit(f"{destination} has no SHA256SUMS: nothing verifies this copy")
    for name, digest in _listed_digests(listing).items():
        path = destination / name
        if not path.is_file():
            raise SystemExit(f"{path} is listed in SHA256SUMS but missing from the copy")
        if _sha256_file(path) != digest:
            raise SystemExit(f"{path} does not match its SHA256SUMS digest")


def drop_snapshots(run_dir: Path, destination: Path) -> None:
    """Delete the run's rolling snapshots, only after its keeper is verified on the NAS.

    The destination's ``checkpoint.pt`` must be this run's keeper; a verified copy of another
    run's checkpoint says nothing about these snapshots.
    """
    run_dir, destination = Path(run_dir), Path(destination)
    verify_keeper(destination)
    keeper = destination / "checkpoint.pt"
    run_keeper = run_dir / "checkpoint.pt"
    if not run_keeper.is_file():
        raise SystemExit(f"{run_keeper} is missing: there is no keeper these snapshots continue")
    if _sha256_file(keeper) != _sha256_file(run_keeper):
        raise SystemExit(
            f"{keeper} is not {run_dir / 'checkpoint.pt'}: the verified copy is another run's "
            "keeper, so this run's snapshots stay"
        )
    for snapshot in sorted(run_dir.glob(SNAPSHOT_PATTERN)):
        snapshot.unlink()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Back up a run's keeper checkpoint to the NAS")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="copy the keeper, verify the copy, drop the "
                                 "rolling snapshots")
    export.add_argument("run_dir", type=Path, help="the run's output directory")
    export.add_argument("--arm", required=True, help="the committed arm the folder is named for")
    export.add_argument("--nas-root", type=Path, default=NAS_CHECKPOINTS,
                        help=f"the checkpoint tree (default {NAS_CHECKPOINTS})")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    destination = export_keeper(args.run_dir, args.nas_root, args.arm)
    verify_keeper(destination)
    drop_snapshots(args.run_dir, destination)
    print(f"keeper verified and the rolling snapshots dropped: {destination}")


if __name__ == "__main__":
    main()
