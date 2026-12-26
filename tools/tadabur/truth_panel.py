"""The owner truth panel (#339): the blind draw from a #337 fresh look slice.

The panel asks the owner what was recited at drawn sites and words of ``fresh.look``, so the
clean-tlog readout gains a human reference the base teacher can be scored against. The draw has
three strata:

* ``teacher_flagged`` and ``teacher_passed`` partition the frame by a flag rule the caller
  supplies (:func:`draw_panel` has none: the real draw passes
  :func:`tadabur.panel_rules.teacher_disagrees_here`);
* ``random`` is drawn from the whole frame, at most one item per leakage group, so it is a
  probability sample of every item.

A stratum's sampling weight is its Horvitz-Thompson weight, ``population / drawn``: the random
stratum's population is its groups (a drawn item stands for its whole group), the other two
strata's is their items. An item drawn in more than one stratum is heard once and lists every
membership.

Items and questions
-------------------
One item per mid-word sukun site (:func:`tadabur.sukun_reference.sukun_sites`, the
:data:`~tadabur.sukun_reference.MID_WORD` case), per mid-word haraka
(:func:`tadabur.listening_session.word_limits` decides whether a letter of the word follows), and
per word holding no such site. A site asks which mark was heard
(:data:`tadabur.listening_session.TASHKEEL_MODE`); a word asks whether it was recited correctly
(:data:`tadabur.word_sample.WORD_MODE`).

The gate
--------
``run_draw`` writes nothing unless the look slice's ``meta.json`` records the SHA-256 of the
**committed, owner-approved** amendment (:func:`tadabur.tlog_fresh.require_approved_amendment`) —
``docs/tlog-fresh-slices-amendment.md``, which lands with the real carve. A synthetic or test-salt
slice passes only behind ``allow_synthetic=True``, and the manifest then says ``"synthetic": true``.
The slice's own producer record must name the base teacher as the only parent, bind the look
manifest's digest and carry a carve record whose amendment, salt and bounds are the meta's, so a
copied amendment hash is not a slice; the meta's salt must be the approved document's
``**Salt:**`` literal minus the colon the carve joins to the group key (the carve's own gate
decides), and a salt that calls itself a test refuses. A run reads only ``fresh_dir/look.jsonl``,
``meta.json`` and ``provenance.json``; the sealed ``fresh.confirm.*`` manifests are never opened.
The CLI refuses to read a decode or ident tree whose producer record does not name the pinned
base teacher and bind its files.

The draw takes the teacher's decode per row and the reference provider as arguments, so this
module never loads a model and never phonetizes: the caller owns both. The CLI reads the teacher's
spans from the fresh **decode** tree ``tlog_fresh.decode`` writes and the labels and word windows
from the fresh **identification** tree ``tlog_fresh.identify`` writes, joined on the row key.
Rows the panel cannot phrase from one ayah are skipped and counted in the manifest: straddling
spans, unlabelled rows, rows whose page ayah is the tlog filename the model never confirmed, and
rows with no decode (above D_max).

Usage (from ``tools/``; the last line, on a real slice, writes the committed panel)::

  python -m tadabur.truth_panel draw --fresh-dir /scratch/fresh --out-dir /scratch/panel \\
      --decodes-dir /scratch/fresh-decodes --ident-dir /scratch/ident \\
      --flag-rule module:function \\
      --seed S --random 40 --teacher-flagged 40 --teacher-passed 40

  python -m tadabur.tashkeel_audit_ui --panel tadabur/truth_panel/worklist.jsonl \\
      --clip-cache /root/scratch/tlog/fresh-clips --host 0.0.0.0

``tadabur/truth_panel/README.md`` carries the cuda-dev sitting.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import importlib
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

from training import lineage
from training.tashkeel_eval import SHORT_VOWELS

from . import tlog_fresh, tlog_ident, tlog_pool
from .listening_session import TASHKEEL_MODE, word_limits
from .sukun_reference import MID_WORD, sukun_sites
from .tlog_index import read_jsonl, sha256_file, write_json, write_jsonl
from .tlog_pass1 import read_jsonl_gz
from .truth_panel_worklist import SITE, WORD, blind_row
from .truth_sites import CONSONANTS, HARAKA_CHARS, SUKUN
from .word_sample import WORD_MODE

ROOT = Path(__file__).resolve().parents[2]
#: The committed panel: its draw, blind worklist, verdicts and review list.
PANEL_DIR = Path(__file__).parent / "truth_panel"
#: The #337 amendment the look slice must be bound to; it lands with the real carve.
AMENDMENT_PATH = ROOT / "docs" / "tlog-fresh-slices-amendment.md"
#: The three strata, in manifest order.
STRATA = ("random", "teacher_flagged", "teacher_passed")

_HARAKA_NAMES = {char: name for name, char in HARAKA_CHARS.items()}
_SHA256 = re.compile(r"[0-9a-f]{64}")
#: A salt that names itself a test, synthetic or fixture run: never a real carve's.
_TEST_SALT = re.compile(r"\b(test|synthetic|fixture)\b", re.IGNORECASE)


# --- the items ----------------------------------------------------------------------------------


def _item_id(row: Mapping, kind: str, index: int) -> str:
    """An item's stable id: a pure function of the row and the place questioned."""
    split, shard, number = tlog_pool.row_key(row)
    return hashlib.sha256(
        f"truth-panel:{split}:{shard}:{number}:{kind}:{index}".encode("utf-8")
    ).hexdigest()[:16]


def _sites(reference: str, offsets: list[int], tanween: list[bool]) -> list[tuple[int, str]]:
    """The clip's mid-word sites as ``(carrier index, prescribed mark)``, in reference order."""
    sites = [(site.index, SUKUN) for site in sukun_sites(reference, offsets)
             if site.case == MID_WORD]
    limits = word_limits(reference, offsets, tanween)
    for i, char in enumerate(reference):
        if char not in SHORT_VOWELS or not i or reference[i - 1] not in CONSONANTS:
            continue
        # A haraka on a word's last letter is the word's end, not a mid-word site.
        if any(reference[j] in CONSONANTS for j in range(i + 1, limits[i])):
            sites.append((i - 1, _HARAKA_NAMES[char]))
    return sorted(sites)


def _word_of(offsets: Sequence[int], index: int) -> int:
    """The word holding reference ``index``."""
    return bisect.bisect_right(offsets, index) - 1


def _frame_item(row: Mapping, reference: str, offsets: Sequence[int], teacher: str, *,
                kind: str, index: int, prescribed: str | None = None) -> dict:
    item = {
        "item_id": _item_id(row, kind, index),
        "kind": kind,
        "question": TASHKEEL_MODE if kind == SITE else WORD_MODE,
        "split": row["split"],
        "shard_file": row["shard_file"],
        "row": row["row"],
        "group_key": row["group_key"],
        "assigned_label": row["assigned_label"],
        "reference": reference,
        "teacher": teacher,
        "audio_sha256": row["audio_sha256"],
        "word_offsets": tuple(offsets),
    }
    if kind == SITE:
        item["reference_index"] = index
        item["prescribed"] = prescribed
    else:
        item["word_index"] = index
    return item


class UnphraseableRow(ValueError):
    """A look row the reference provider cannot phrase from one ayah: the draw skips it.

    The provider raises it for a straddling span, an unlabelled row or ayat the phonetizer
    refuses, so one bad row never aborts a whole slice's draw."""


def reference_from_ident(facts: Mapping) -> tuple[str, list[int], list[bool]]:
    """One identification fact's realized ``(reference, word_offsets, tanween)``.

    ``facts`` is an ident-tree row: ``assigned_label``, a 1-based inclusive word span
    ``word_from..word_to`` and ``straddles`` (:func:`tadabur.tlog_ident._word_at`). The span's
    Uthmani words are phonetized by :func:`tadabur.waqf_segments.hafs_segment_reference`, the
    one source the truth panel and the #342 labeller share.

    Raises :class:`UnphraseableRow` before the phonetizer sees a word when the row has no
    single-ayah reference (no label or span, a straddle, or a span outside the ayah), and after
    it when the phonetizer refuses the window.
    """
    from .listening_session import uthmani_tanween  # lazy: quran-transcript
    from .waqf_segments import hafs_segment_reference, uthmani_words

    label, word_from, word_to = (
        facts["assigned_label"], facts["word_from"], facts["word_to"]
    )
    if label is None or word_from is None or word_to is None or facts["straddles"]:
        raise UnphraseableRow(f"no single-ayah reference: label {label!r}, "
                              f"words {word_from}..{word_to}")
    words = uthmani_words(label)
    if not 1 <= word_from <= word_to <= len(words):
        raise UnphraseableRow(f"word window {word_from}..{word_to} is outside "
                              f"{label}'s {len(words)} words")
    window = words[word_from - 1:word_to]
    try:
        reference, offsets = hafs_segment_reference()(window)
        tanween = uthmani_tanween()(label)[word_from - 1:word_to]
    except (KeyError, IndexError, ValueError) as error:
        # The phonetizer refuses a few ayat (quran-transcript 0.5.2 raises on some mappings,
        # ``hafs_phonetizer.phonetize`` on text outside its alphabet). One such window must
        # cost its row, not the whole slice's draw.
        raise UnphraseableRow(f"the words are not phonetizable: {error!r}") from error
    return reference, list(offsets), list(tanween)


def _skip_reason(row: Mapping, decodes: Mapping[tuple, str]) -> str | None:
    """Why the look row yields no item, or ``None`` when it does."""
    if row.get("straddles"):
        return "straddles"
    if row.get("assigned_label") is None:
        return "no_ayah"
    if row.get("label_source") == tlog_ident.FILENAME:
        # The page ayah is the tlog filename alone: the model never confirmed it hears
        # these words, so the panel cannot ask about marks the audio may not hold.
        return "not_confirmed"
    if tlog_pool.row_key(row) not in decodes:
        return "not_decoded"
    return None


def _phrase(look_rows: Iterable[Mapping], decodes: Mapping[tuple, str],
            reference_of: Callable[[Mapping], tuple]) -> tuple[list[dict], dict[str, int]]:
    """The frame and the skipped-row counts, in row-key then reference order.

    A row the manifest marks as straddling, unlabelled, or labelled by the tlog filename the
    model never confirmed, a row with no decode (above D_max), and a row its provider calls
    :class:`UnphraseableRow` are skipped and counted: a real slice holds all of them, and they
    are not the panel's population."""
    frame: list[dict] = []
    skipped: dict[str, int] = {}
    for row in sorted(look_rows, key=tlog_pool.row_key):
        reason = _skip_reason(row, decodes)
        if reason is None:
            try:
                reference, offsets, tanween = reference_of(row)
            except UnphraseableRow:
                reason = "unphraseable"
        if reason is not None:
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        offsets = list(offsets)
        teacher = decodes[tlog_pool.row_key(row)]
        sites = _sites(reference, offsets, list(tanween))
        sites_words = {_word_of(offsets, index) for index, _ in sites}
        placed = [
            (index, 0, _frame_item(row, reference, offsets, teacher, kind=SITE, index=index,
                                   prescribed=prescribed))
            for index, prescribed in sites
        ]
        placed += [
            (offsets[word_index], 1, _frame_item(
                row, reference, offsets, teacher, kind=WORD, index=word_index))
            for word_index in range(len(offsets) - 1) if word_index not in sites_words
        ]
        frame += [item for _, _, item in sorted(placed, key=lambda entry: entry[:2])]
    return frame, dict(sorted(skipped.items()))


def build_frame(look_rows: Iterable[Mapping], decodes: Mapping[tuple, str], *,
                reference_of: Callable[[Mapping], tuple]) -> list[dict]:
    """Every item of every drawable look row, in row-key then reference order.

    ``decodes`` maps a row key to the teacher's whole-clip decode; ``reference_of(row)`` returns
    ``(reference, word_offsets, tanween)`` for the row's clip, the caller owning the phonetizer.
    A row with no decode is skipped, not drawn without its teacher output."""
    return _phrase(look_rows, decodes, reference_of)[0]


# --- the draw -----------------------------------------------------------------------------------


def _checked_sizes(sizes: Mapping[str, int]) -> dict[str, int]:
    """The three stratum sizes, each a non-negative int."""
    if not isinstance(sizes, Mapping) or set(sizes) != set(STRATA):
        raise ValueError(f"sizes are exactly {STRATA}, not {sizes!r}")
    checked = {}
    for name in STRATA:
        value = sizes[name]
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{name}'s size is a non-negative int, not {value!r}")
        checked[name] = value
    return checked


def _ranked(units: Sequence[str], seed: str, *parts: object) -> list[str]:
    """``units`` (ids or group keys) in salted draw order, ties broken by the id itself."""
    return sorted(units, key=lambda unit: (tlog_pool.rank(seed, *parts, unit), unit))


def _random_picks(groups: Mapping[str, list[dict]], seed: str, size: int) -> list[str]:
    """One item from each sampled group: the group's first in the group's own salted order.

    The group's population is the sampling unit, so at most one item per group is heard; the
    item's id is the tie-break so the pick never depends on the frame's order."""
    picks = []
    for group in _ranked(list(groups), seed, "random")[:size]:
        pick = min(groups[group], key=lambda item: (
            tlog_pool.rank(seed, "random", group, item["item_id"]), item["item_id"]))
        picks.append(pick["item_id"])
    return picks


def _place_of(item: dict) -> dict:
    """The item's place in its clip: the site's carrier and prescribed mark, or the word index."""
    if item["kind"] == SITE:
        return {"reference_index": item["reference_index"], "prescribed": item["prescribed"]}
    return {"word_index": item["word_index"]}


def draw_panel(frame: Sequence[dict], *, seed: str, sizes: Mapping[str, int],
               is_flagged: Callable[[dict], bool]) -> dict:
    """The draw manifest: the strata with their populations and weights, and the drawn items.

    ``sizes`` and ``is_flagged`` are the caller's: this module has no default flag rule, so a
    draw always records the one it used. An item drawn by more than one stratum is listed
    once, with every membership, and each stratum keeps its own weight."""
    sizes = _checked_sizes(sizes)
    items = sorted(frame, key=lambda item: item["item_id"])
    if not items:
        raise ValueError("the frame holds no items; nothing can be drawn")
    if len({item["item_id"] for item in items}) != len(items):
        raise ValueError("two frame items share an id")
    flagged = {item["item_id"]: bool(is_flagged(item)) for item in items}
    groups: dict[str, list[dict]] = {}
    for item in items:
        groups.setdefault(item["group_key"], []).append(item)
    by_id = {item["item_id"]: item for item in items}
    members = {
        "teacher_flagged": [item_id for item_id in by_id if flagged[item_id]],
        "teacher_passed": [item_id for item_id in by_id if not flagged[item_id]],
    }

    chosen = {
        "random": _random_picks(groups, seed, sizes["random"]),
        "teacher_flagged": _ranked(members["teacher_flagged"], seed, "teacher_flagged")
                           [:sizes["teacher_flagged"]],
        "teacher_passed": _ranked(members["teacher_passed"], seed, "teacher_passed")
                          [:sizes["teacher_passed"]],
    }
    populations = {"random": len(groups), "teacher_flagged": len(members["teacher_flagged"]),
                   "teacher_passed": len(members["teacher_passed"])}
    strata = {}
    for name in STRATA:
        drawn = len(chosen[name])
        strata[name] = {"population": populations[name], "drawn": drawn,
                        "weight": populations[name] / drawn if drawn else None}

    memberships: dict[str, list[str]] = {}
    for name in STRATA:
        for item_id in chosen[name]:
            memberships.setdefault(item_id, []).append(name)
    if not memberships:
        raise ValueError("the sizes draw no items; the panel would be empty")
    return {
        "seed": seed,
        "sizes": sizes,
        "strata": strata,
        "items": [{
            "item_id": item_id,
            "strata": [name for name in STRATA if name in memberships[item_id]],
            "kind": by_id[item_id]["kind"],
            "question": by_id[item_id]["question"],
            "split": by_id[item_id]["split"],
            "shard_file": by_id[item_id]["shard_file"],
            "row": by_id[item_id]["row"],
            "group_key": by_id[item_id]["group_key"],
            "group_items": len(groups[by_id[item_id]["group_key"]]),
            "audio_sha256": by_id[item_id]["audio_sha256"],
            "teacher": by_id[item_id]["teacher"],
            **_place_of(by_id[item_id]),
        } for item_id in sorted(memberships)],
    }


# --- the gate -----------------------------------------------------------------------------------


def _slice_amendment(fresh_dir: Path, amendment: Path, repo: Path,
                     allow_synthetic: bool) -> str:
    """The amendment SHA-256 the slice records, once a real run's gate has passed.

    A real run needs the committed, approved amendment **and** the slice's own producer record:
    its provenance must name the pinned base teacher as the only parent, bind the look
    manifest's digest, and carry a carve record whose amendment, salt and bounds are the
    meta's. The meta's salt must be the approved document's ``**Salt:**`` literal minus the
    colon the carve joins to the group key — the carve's own
    :func:`tadabur.tlog_fresh.require_approved_amendment` decides, never a second parser — so a
    carve that merely comes with a matching amendment hash cannot pass, and a salt that calls
    itself a test refuses whatever the other checks find. The sealed confirm manifests are
    never read."""
    meta_path = Path(fresh_dir) / "meta.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(f"{meta_path} is not a fresh look slice's meta.json") from error
    recorded = meta.get("amendment_sha256") if isinstance(meta, dict) else None
    if not isinstance(recorded, str) or not _SHA256.fullmatch(recorded):
        raise ValueError(f"{meta_path} records no amendment_sha256")
    if allow_synthetic:
        return recorded
    approved = tlog_fresh.require_approved_amendment(amendment, repo=repo)
    if recorded != approved:
        raise ValueError(
            f"{meta_path} is bound to amendment {recorded}, not the approved {approved}: a "
            "synthetic or test-salt slice draws only behind allow_synthetic")
    salt, bounds = meta.get("salt"), meta.get("bounds")
    if not isinstance(salt, str) or not salt:
        raise ValueError(f"{meta_path} records no real carve salt; a test-salt slice draws "
                         "only behind allow_synthetic")
    if not isinstance(bounds, list) or len(bounds) != len(tlog_fresh.FRESH_ROLES):
        raise ValueError(f"{meta_path} records no fresh carve bounds")
    _require_producer(fresh_dir, approved, salt, bounds, repo)
    if _TEST_SALT.search(salt):
        raise ValueError(f"{meta_path} draws under {salt!r}, a test salt: a real draw needs "
                         "the approved carve's salt, and a test-salt slice draws only behind "
                         "allow_synthetic")
    # The document's **Salt:** line is the draw's hash prefix and the carve's CLI salt is that
    # literal minus the colon it joins to the group key: the carve's own gate decides, so the
    # meta's normalized salt and the document's literal cannot disagree unnoticed.
    try:
        tlog_fresh.require_approved_amendment(amendment, repo=repo, salt=salt)
    except ValueError as error:
        raise ValueError(f"{meta_path} draws under {salt!r}, not the approved carve's salt "
                         f"({error}); a synthetic or test-salt slice draws only behind "
                         "allow_synthetic") from error
    _require_draws(fresh_dir, salt, bounds)
    return recorded


def _require_draws(fresh_dir: Path, salt: str, bounds: list) -> None:
    """Refuse a look manifest whose rows are not the carve's own draws.

    Every row's ``u`` must be ``u'`` of its group under the recorded salt, and every group
    must lie in the look interval. An invented or renamed record cannot produce these rows."""
    from fractions import Fraction

    look = Path(fresh_dir) / "look.jsonl"
    cut = tlog_fresh._cuts([Fraction(bound) for bound in bounds])[0]
    for row in read_jsonl(look):
        drawn = tlog_fresh.u_prime(salt, row["group_key"])
        if row.get("u") != drawn:
            raise ValueError(f"{look}: {row['group_key']} records u {row.get('u')}, not its "
                             f"salted draw {drawn}; a test-salt slice draws only behind "
                             "allow_synthetic")
        if drawn >= cut:
            raise ValueError(f"{look}: {row['group_key']} is outside the look interval")


def _path_at(recorded: str, repo: Path) -> Path:
    """A producer record's path, resolved: relative entries are repository-relative."""
    path = Path(recorded)
    return path.resolve() if path.is_absolute() else (repo / path).resolve()


def _provenance_look_file(record: Mapping, fresh_dir: Path, repo: Path) -> str | None:
    """The digest the slice's producer binds for its look manifest, or ``None``."""
    look = (Path(fresh_dir) / "look.jsonl").resolve()
    for entry in record.get("label_files") or ():
        try:
            if _path_at(entry["path"], repo) == look:
                return entry["sha256"]
        except (KeyError, TypeError):
            continue
    return None


def _require_producer(fresh_dir: Path, approved: str, salt: str, bounds: list,
                      repo: Path) -> None:
    """Refuse a real slice whose own producer record does not authenticate its inputs."""
    path = Path(fresh_dir) / lineage.FILENAME
    if not path.is_file():
        raise ValueError(f"{path} is absent: a real draw needs the fresh slice's producer "
                         "record; a test-salt slice draws only behind allow_synthetic")
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, Mapping):
        raise ValueError(f"{path} is not a producer record")
    hits = lineage.forbidden_hits(record)
    if hits:
        raise ValueError(f"{path} names excluded lineage: {'; '.join(hits)}")
    if record.get("parents") != [lineage.base_parent(tlog_ident.BASE_REVISION)]:
        raise ValueError(f"{path}: the fresh slice is not the pinned base teacher's label run")
    look = Path(fresh_dir) / "look.jsonl"
    if _provenance_look_file(record, fresh_dir, repo) != sha256_file(look):
        raise ValueError(f"{path} does not bind {look}'s digest")
    carves = [entry for entry in record.get("data_slices") or ()
              if isinstance(entry, Mapping) and entry.get("amendment_sha256") == approved]
    if not carves:
        raise ValueError(f"{path} records no carve bound to the approved amendment")
    carve = carves[0]
    if carve.get("salt") != salt or list(carve.get("bounds") or ()) != list(bounds):
        raise ValueError(f"{path}: the carve salt or bounds are not the meta's")
    training = carve.get("training_v2")
    if (not isinstance(training, Mapping) or not isinstance(training.get("count"), int)
            or not _SHA256.fullmatch(str(training.get("rows_sha256")))):
        raise ValueError(f"{path}: the carve records no tlog.training.v2 facts")


def _bound_label_files(fresh_dir: Path, repo: Path) -> dict[str, str]:
    """The fresh producer's label files by resolved path: the only trees a draw may read."""
    record = json.loads((Path(fresh_dir) / lineage.FILENAME).read_text(encoding="utf-8"))
    bound = {}
    for entry in record.get("label_files") or ():
        bound[str(_path_at(entry["path"], repo))] = entry["sha256"]
    return bound


def _checked_ident(ident_dir: Path, role: str,
                   bound: Mapping[str, str]) -> list[dict]:
    """Refuse an identification tree the fresh slice's producer does not bind, and cite it.

    Both the identification run's own record and the committed fresh slice's label files must
    carry each tree's digest: the tree is scratch, and its word windows decide every reference
    a panel or a snip is aligned on."""
    _, ident_digests = tlog_fresh.ident_producer(Path(ident_dir))
    ident_paths = sorted((Path(ident_dir) / role).glob("*.jsonl.gz"))
    if not ident_paths:
        raise ValueError(f"no {role} identification tree under {ident_dir}")
    for tree in ident_paths:
        digest = sha256_file(tree)
        if ident_digests.get(str(tree.resolve())) != digest:
            raise ValueError(f"{tree}: the identification producer does not bind this tree")
        if bound and bound.get(str(tree.resolve())) != digest:
            raise ValueError(f"{tree}: the fresh slice's producer does not bind this "
                             "identification tree")
    return [{"role": f"{role}.ident", "path": str(tree), "sha256": sha256_file(tree)}
            for tree in ident_paths]


def _checked_inputs(decodes_dir: Path, ident_dir: Path, role: str,
                    look_rows: Sequence[Mapping], bound: Mapping[str, str],
                    repo: Path = ROOT) -> list[dict]:
    """Refuse decode/ident inputs the fresh slice's producer does not bind, and cite them.

    The ident tree's files must be among the fresh producer's label files with matching
    digests; the identification run must bind the decode files it read; and the decode rows
    must be exactly the look manifest's rows, with the same clip digests."""
    tlog_fresh._require_decode_producer(Path(decodes_dir), (role,))
    citations = _checked_ident(ident_dir, role, bound)
    record = json.loads((Path(ident_dir) / lineage.FILENAME).read_text(encoding="utf-8"))
    bound_decodes = {str(_path_at(entry["path"], repo)): entry["sha256"]
                     for entry in record.get("data_slices") or ()
                     if isinstance(entry, Mapping) and {"path", "sha256"} <= set(entry)}
    decodes_paths = sorted((Path(decodes_dir) / role).glob("*.jsonl.gz"))
    if not decodes_paths:
        raise ValueError(f"no {role} decode tree under {decodes_dir}")
    for tree in decodes_paths:
        digest = sha256_file(tree)
        if bound_decodes.get(str(tree.resolve())) != digest:
            raise ValueError(f"{tree}: the identification producer does not bind this decode "
                             "file; re-identify it (tlog_fresh.identify records its inputs)")
    wanted = {tlog_pool.row_key(row): row["audio_sha256"] for row in look_rows}
    for row in (row for tree in decodes_paths for row in read_jsonl_gz(tree)):
        key = tlog_pool.row_key(row)
        if wanted.get(key) != row.get("audio_sha256"):
            raise ValueError(f"{key}: the decode tree is not the look manifest's row")
    decode_meta = Path(decodes_dir) / role / "meta.json"
    return [
        *[{"role": f"{role}.decodes", "path": str(tree), "sha256": sha256_file(tree)}
          for tree in decodes_paths],
        *citations,
        {"role": f"{role}.decode-meta", "path": str(decode_meta),
         "sha256": sha256_file(decode_meta)},
    ]


def _draw_slice(out_dir: Path, *, fresh_dir: Path, decodes: Mapping[tuple, str],
                reference_of: Callable[[Mapping], tuple], seed: str, sizes: Mapping[str, int],
                is_flagged: Callable[[dict], bool], amendment_sha256: str, synthetic: bool,
                repo: Path, flag_rule: str, citations: Sequence[Mapping] = ()) -> dict:
    """Draw and write the manifest, the blind worklist and the run's provenance."""
    look_path = Path(fresh_dir) / "look.jsonl"
    look_rows = read_jsonl(look_path)
    frame, skipped = _phrase(look_rows, decodes, reference_of)
    manifest = {
        **draw_panel(frame, seed=seed, sizes=sizes, is_flagged=is_flagged),
        "synthetic": synthetic,
        "skipped": skipped,
        "flag_rule": flag_rule,
        "look_manifest_sha256": sha256_file(look_path),
        "amendment_sha256": amendment_sha256,
    }
    out_dir = Path(out_dir)
    lineage.write_provenance(
        out_dir, kind="label", source="tlog",
        parents=[lineage.base_parent(tlog_ident.BASE_REVISION)],
        data_slices=[{"role": "fresh.look", "rows": len(look_rows)}, *citations],
        label_files=[look_path], repo=repo)
    write_json(manifest, out_dir / "draw.json")
    by_id = {item["item_id"]: item for item in frame}
    write_jsonl([blind_row(by_id[item["item_id"]]) for item in manifest["items"]],
                out_dir / "worklist.jsonl", sort_keys=True)
    print(f"truth panel: {len(manifest['items'])} items "
          f"{json.dumps({name: manifest['strata'][name]['drawn'] for name in STRATA})}",
          flush=True)
    return manifest


def run_draw(out_dir: Path, *, fresh_dir: Path, decodes: Mapping[tuple, str],
             reference_of: Callable[[Mapping], tuple], seed: str, sizes: Mapping[str, int],
             is_flagged: Callable[[dict], bool], allow_synthetic: bool = False,
             amendment: Path = AMENDMENT_PATH, repo: Path = ROOT) -> dict:
    """Draw the panel from ``fresh_dir``'s look slice and write it under ``out_dir``.

    The gate runs first: a slice not bound to the approved amendment refuses before any look
    row is read and writes nothing. ``allow_synthetic`` marks a test-salt slice's manifest
    ``"synthetic": true``. Returns the manifest written to ``draw.json``."""
    amendment_sha256 = _slice_amendment(fresh_dir, amendment, repo, allow_synthetic)
    return _draw_slice(out_dir, fresh_dir=fresh_dir, decodes=decodes, reference_of=reference_of,
                       seed=seed, sizes=sizes, is_flagged=is_flagged,
                       amendment_sha256=amendment_sha256, synthetic=allow_synthetic, repo=repo,
                       flag_rule=getattr(is_flagged, "__name__", "callable"))


# --- the CLI ------------------------------------------------------------------------------------


MISMATCH_RULE = "teacher-decode-mismatch"


def _teacher_decode_mismatch(item: dict) -> bool:
    """The synthetic flag rule: the teacher's whole-clip decode differs from the reference.

    Whole-clip inequality flags every item of a clip when one mark differs, so a real draw may
    not use it: a real draw passes a per-item rule as ``module:function``
    (:func:`tadabur.panel_rules.teacher_disagrees_here`). The draw takes the rule as a
    parameter, and the CLI records the rule it used in the manifest."""
    return item["teacher"] != item["reference"]


def _flag_rule(spec: str) -> Callable[[dict], bool]:
    """The CLI's flag rule: the synthetic mismatch rule, or ``module:function``."""
    if spec == MISMATCH_RULE:
        return _teacher_decode_mismatch
    module_name, _, attribute = spec.partition(":")
    try:
        rule = getattr(importlib.import_module(module_name), attribute) if attribute else None
    except ImportError as error:
        raise ValueError(f"cannot import the flag rule {spec!r}: {error}") from error
    if not callable(rule):
        raise ValueError(f"{spec!r} is not a module:function flag rule")
    return rule




def _look_inputs(decodes_dir: Path, ident_dir: Path, look_rows: Sequence[Mapping],
                 bound: Mapping[str, str], repo: Path = ROOT,
                 *, role: str = tlog_fresh.FRESH_ROLES[0]
                 ) -> tuple[dict[tuple, str], Callable[[Mapping], tuple], list[dict]]:
    """The fresh look slice's teacher decodes, its clip reference provider and the checked
    inputs' citations.

    The decodes come from the **decode** tree ``tlog_fresh.decode`` writes
    (``<decodes-dir>/fresh.look``): its rows alone carry ``spans``. The labels and word windows
    come from the **identification** tree (``<ident-dir>/fresh.look``); the two are joined on
    the row key. Both producers are checked (:func:`_checked_inputs`). ``role`` names the
    fresh slice; it defaults to the look role."""
    citations = _checked_inputs(decodes_dir, ident_dir, role, look_rows, bound, repo=repo)
    decoded = _by_row_key(tlog_pool.read_ident_tree(role, ident_dir=Path(decodes_dir)),
                          "fresh decode tree")
    ident = _by_row_key(tlog_pool.read_ident_tree(role, ident_dir=Path(ident_dir)),
                        "fresh ident tree")
    decodes = {key: row["spans"] for key, row in decoded.items() if row.get("spans") is not None}

    def reference_of(row: Mapping) -> tuple:
        key = tlog_pool.row_key(row)
        facts = ident.get(key)
        if facts is None:
            raise UnphraseableRow(f"{key} is not in the fresh ident tree")
        try:
            return reference_from_ident(facts)
        except UnphraseableRow as error:
            raise UnphraseableRow(f"{key}: {error}") from error

    return decodes, reference_of, citations


def _by_row_key(rows: Iterable[Mapping], where: str) -> dict[tuple, Mapping]:
    """A tree's rows by their row key, refusing a row that appears twice."""
    by_key: dict[tuple, Mapping] = {}
    for row in rows:
        key = tlog_pool.row_key(row)
        if key in by_key:
            raise ValueError(f"{key} appears twice in the {where}")
        by_key[key] = row
    return by_key


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="truth_panel", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    draw = commands.add_parser("draw", help="draw the blind panel from a #337 look slice")
    draw.add_argument("--fresh-dir", type=Path, required=True,
                      help="the tlog/fresh directory holding look.jsonl and meta.json")
    draw.add_argument("--out-dir", type=Path, required=True,
                      help="where draw.json, worklist.jsonl and provenance.json are written")
    draw.add_argument("--decodes-dir", type=Path, default=None,
                      help="the fresh decode tree directory (tlog_fresh.decode's out-dir): "
                           "its fresh.look rows carry the teacher's spans")
    draw.add_argument("--ident-dir", type=Path, default=None,
                      help="the fresh identification tree directory (tlog_fresh.identify's "
                           "out-dir); required")
    draw.add_argument("--seed", default=None, help="the draw's salt; a re-draw needs it")
    draw.add_argument("--random", dest="random_size", type=int, default=None,
                      help="the random stratum's size")
    draw.add_argument("--teacher-flagged", dest="teacher_flagged_size", type=int, default=None,
                      help="the teacher-flagged stratum's size")
    draw.add_argument("--teacher-passed", dest="teacher_passed_size", type=int, default=None,
                      help="the teacher-passed stratum's size")
    draw.add_argument("--flag-rule", default=None,
                      help=f"the flag rule: {MISMATCH_RULE} (a synthetic-test choice only) or "
                           "module:function called with each frame item")
    draw.add_argument("--allow-synthetic", action="store_true",
                      help="draw a synthetic or test-salt slice (manifest synthetic: true)")
    draw.add_argument("--amendment", type=Path, default=AMENDMENT_PATH,
                      help=f"the approved fresh-slices amendment (default: {AMENDMENT_PATH})")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one command. ``draw`` gates the slice before it validates or reads anything else."""
    parser = build_parser()
    args = parser.parse_args(argv)
    amendment_sha256 = _slice_amendment(args.fresh_dir, args.amendment, ROOT,
                                        args.allow_synthetic)
    sizes = {"random": args.random_size, "teacher_flagged": args.teacher_flagged_size,
             "teacher_passed": args.teacher_passed_size}
    missing = [flag for flag, value in (("--seed", args.seed), ("--random", args.random_size),
                                        ("--teacher-flagged", args.teacher_flagged_size),
                                        ("--teacher-passed", args.teacher_passed_size),
                                        ("--decodes-dir", args.decodes_dir),
                                        ("--ident-dir", args.ident_dir),
                                        ("--flag-rule", args.flag_rule))
               if value is None]
    if missing:
        parser.error(f"draw needs {', '.join(missing)}")
    if not args.allow_synthetic and args.flag_rule == MISMATCH_RULE:
        parser.error(f"{MISMATCH_RULE} flags every item of a clip for one difference; a real "
                     "draw needs a per-item rule, e.g. --flag-rule "
                     "tadabur.panel_rules:teacher_disagrees_here")
    look_rows = read_jsonl(Path(args.fresh_dir) / "look.jsonl")
    provenance = Path(args.fresh_dir) / lineage.FILENAME
    bound = _bound_label_files(args.fresh_dir, ROOT) if provenance.is_file() else {}
    decodes, reference_of, citations = _look_inputs(args.decodes_dir, args.ident_dir,
                                                    look_rows, bound, repo=ROOT)
    _draw_slice(args.out_dir, fresh_dir=args.fresh_dir, decodes=decodes,
                reference_of=reference_of, seed=args.seed, sizes=sizes,
                is_flagged=_flag_rule(args.flag_rule), amendment_sha256=amendment_sha256,
                synthetic=args.allow_synthetic, repo=ROOT, flag_rule=args.flag_rule,
                citations=citations)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
