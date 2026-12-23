"""Cross-check the #340 truth panel against the base teacher and h448 (#340).

The owner listens to the truth panel's drawn items and notes where the text shown differs from
the recitation. This tool asks the same question of the models: for every drawn clip it decodes
the audio with **h448** (the base teacher's decode and identification already exist in #337's
committed trees), identifies each decode with the same S5 engine the slices were identified by,
and measures how much of the panel's reference each decode contains.

It is analysis tooling, not a pipeline stage: it writes a JSON record of every drawn item, a
census of the whole ``fresh.look`` slice from the committed #337 identification, and a markdown
evidence file. Nothing here writes a manifest, a verdict or a decode tree.

The panel reference. A panel row's text is the ident tree's ``assigned_label`` window
(``tadabur.truth_panel``'s provider). For a **clean** row that label is the tlog filename
whenever the label rule kept it, so the panel can show an ayah the model did not hear; for an
**unclean** row there is no filename and the label is the model's own assignment, so the panel
shows what the model identified. The per-item record keeps that distinction (``label_source``).

What "the model hears different text" means here. Each decode is identified with S5's engine:
the best-matching window becomes a text class and an ayah span. A model **supports** the panel
text when its best class is the panel reference's text class; it **hears different text** when
the best class is another ayah and the match is strong (score at least :data:`TRUST`); a weak
match is **unclear** (the model is not confidently hearing any ayah). Separately,
:func:`reference_alignment` aligns the normalised reference inside the normalised decode, which
shows the extra recitation before/after the panel window and the reference characters the clip
lacks: the shape of a trimmed or boundary-shifted clip.

Usage (on cuda-dev, from ``tools/`` with the ``hifzguide`` env)::

  python -m tadabur.truth_panel_xcheck \\
      --panel-dir tadabur/truth_panel \\
      --fresh-dir tadabur/tlog/fresh \\
      --decodes-dir /root/scratch/issue-337-fresh/decodes \\
      --ident-dir /root/scratch/issue-337-fresh/ident \\
      --clip-cache /root/scratch/tlog/fresh-clips \\
      --h448-checkpoint runs/h448_stream/checkpoint.pt \\
      --verdicts /root/scratch/issue-340-xcheck/verdicts-snapshot.jsonl \\
      --out-dir /root/scratch/issue-340-xcheck

``--verdicts`` is optional; without it the drawn items are still cross-checked, the owner's
notes are simply absent. The clip cache holds each clip's source bytes as
``<audio_sha256>.audio``; every file is checked against its name before it is decoded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import edlib

from . import tlog_ident
from .listening_session import SALT
from .panel_rules import _align, _normalised
from .tashkeel_audit_ui import panel_reference
from .tlog_index import read_jsonl
from .tlog_pass1 import read_jsonl_gz
from .truth_panel_worklist import panel_text, read_panel_worklist

#: A model's best ayah is trusted when its S5 score reaches this. Below it the identifier has
#: aligned less than 60% of the decode: the model may be hearing speech, but not this ayah, so a
#: differing class is reported as unclear rather than as an ayah it hears.
TRUST = 0.60
#: The reference's share of the decode alignment below which the model hears only part of the
#: panel's text (a missing head or tail). Above it the panel's words are all there.
COMPLETE = 0.60
#: Extra recitation around the panel window, as a share of the normalised decode, above which the
#: clip is reported as holding more than the panel text (the boundary/trim shape).
EXTRA = 0.25
_LABEL = re.compile(r"(\d+):(\d+)")


def _key(row: Mapping[str, Any]) -> tuple[str, str, int]:
    return row["split"], row["shard_file"], row["row"]


def page_key(site_id: str) -> str:
    """The listening page's opaque key for a worklist id (``tashkeel_audit_ui.page_key``)."""
    return hashlib.sha256(f"{SALT}:page:{site_id}".encode("utf-8")).hexdigest()[:16]


def reference_alignment(reference: str, decode: str, offsets: Sequence[int] = (),
                        site: tuple[int, int] | None = None) -> dict:
    """The normalised reference aligned inside the normalised decode, as comparable shares.

    ``reference_alignment("...", "")`` on an empty decode is all zeros with ``distance`` None:
    there is nothing to align. Shares are over the normalised lengths, the same texts the panel
    flag rule compares, so madd length and the marks Muraja ignores cannot move them.
    ``words_missing`` names the reference words (from ``offsets``) that the decode does not
    contain at all: the shape of a clip trimmed at its head or tail. ``site_present`` is whether
    any character of ``site`` (a half-open reference-character range) survives in the decode;
    a questioned place whose characters are all deleted is not audible in the clip at all.
    """
    norm_reference, origins = _normalised(reference)
    norm_decode, _ = _normalised(decode)
    if not norm_reference or not norm_decode:
        return {"similarity": 0.0, "covered": 0.0, "lead": 0.0, "tail": 0.0,
                "distance": None, "reference": len(norm_reference), "decode": len(norm_decode),
                "words_missing": [], "site_present": None if site is None else False}
    result = edlib.align(norm_reference, norm_decode, mode="HW", task="locations")
    start, end = result["locations"][0]
    length = len(norm_decode)
    edits, _inserts, _read = _align(reference, decode)
    words_missing = []
    for index, (low, high) in enumerate(zip(offsets, offsets[1:])):
        positions = [position for position, origin in enumerate(origins) if low <= origin < high]
        if positions and all(edits.get(position) == "D" for position in positions):
            words_missing.append({"word": reference[low:high], "index": index})
    site_present = None
    if site is not None:
        positions = [position for position, origin in enumerate(origins)
                     if site[0] <= origin < site[1]]
        site_present = bool(positions) and any(edits.get(position) != "D"
                                               for position in positions)
    return {
        "similarity": 1.0 - result["editDistance"] / len(norm_reference),
        "covered": (end - start + 1) / length,
        "lead": start / length,
        "tail": (length - 1 - end) / length,
        "distance": result["editDistance"],
        "reference": len(norm_reference),
        "decode": length,
        "words_missing": words_missing,
        "site_present": site_present,
    }


def _class_of(database, label: str) -> int:
    match = _LABEL.fullmatch(label)
    if match is None:
        raise ValueError(f"{label!r} is not an ayah label")
    return database.text_class(int(match.group(1)), int(match.group(2)))


def _identification_summary(row: Mapping[str, Any]) -> dict:
    """The fields of a committed identification row this readout reads."""
    return {
        "class_label": row["class_label"],
        "score": row["score"],
        "decoy": row["decoy"],
        "delta": row["delta"],
        "margin": row["margin"],
        "floor_ok": row["id_floor_ok"],
        "overlaps_filename": row["overlaps_filename"],
        "label_source": row["label_source"],
        "span": None if row["surah"] is None else {
            "surah": row["surah"], "from": [row["ayah_from"], row["word_from"]],
            "to": [row["ayah_to"], row["word_to"]], "straddles": row["straddles"]},
    }


def _new_identification(identification: tlog_ident.Identification, database) -> dict:
    """One just-computed identification, in the committed row's terms."""
    match = identification.match
    return {
        "class_label": identification.class_label,
        "score": match.score if match is not None else None,
        "decoy": identification.decoy,
        "delta": identification.delta,
        "margin": identification.margin,
        "floor_ok": identification.floor_ok,
        "overlaps_filename": identification.overlaps_filename,
        "label_source": identification.label_source,
        "assigned_label": identification.assigned_label,
        "span": None if match is None else {
            "surah": match.surah, "from": [match.ayah_from, match.word_from],
            "to": [match.ayah_to, match.word_to], "straddles": match.straddles},
    }


def verdict(model: Mapping[str, Any], reference_class: int, database,
            alignment: Mapping[str, Any]) -> dict:
    """Whether one model hears the panel's text, the model's own words for it.

    ``yes`` is a strong match to another ayah class; ``no`` is a strong match to the panel's
    class with the whole reference present; ``partly`` is the panel's class with words missing
    or extra recitation around the window; ``unclear`` is no strong match either way.
    """
    best = model["class_label"]
    score = model["score"]
    if best is None or score is None:
        return {"hears": "unclear", "why": "the model produced no ayah match"}
    same = _class_of(database, best) == reference_class
    if not same and score >= TRUST:
        return {"hears": "yes", "why": f"best match is {best}, not the panel's ayah"}
    if not same:
        return {"hears": "unclear",
                "why": f"weak match to {best} (score {score:.2f}); no confident ayah"}
    missing = alignment["similarity"] < COMPLETE
    extra = alignment["lead"] + alignment["tail"] > EXTRA
    absent = alignment.get("words_missing") or []
    if missing or extra or absent:
        reasons = []
        if missing:
            reasons.append(f"only {alignment['similarity']:.0%} of the reference found")
        if absent:
            reasons.append("reference words absent: " + ", ".join(
                f"{entry['word']!r}" for entry in absent))
        if extra:
            reasons.append(f"{alignment['lead'] + alignment['tail']:.0%} of the decode is "
                           "outside the panel window")
        return {"hears": "partly", "why": "; ".join(reasons)}
    return {"hears": "no", "why": f"best match is the panel's ayah (score {score:.2f})"}


def _read_trees(directory: Path, population: str,
                splits: Sequence[str] = ("clean", "unclean")) -> dict[tuple, dict]:
    return {_key(row): row for split in splits
            for row in read_jsonl_gz(directory / population / f"{split}.jsonl.gz")}


def _load_look(path: Path) -> dict[tuple, dict]:
    return {_key(row): row for row in read_jsonl(path)}


def _decode_clips(clips: Iterable[dict], clip_cache: Path, checkpoint: Path) -> dict[str, str]:
    """Each unique clip's audio decoded with h448, keyed by its SHA-256."""
    from tadabur.audio import decode_to_mono_16k_with_rate_and_decoder
    from training.decoding import Decoder
    from training.truth_baseline import BATCH_SIZE, WEIGHTS_DTYPE

    decoder = Decoder.load(checkpoint, "cuda", weights_dtype=WEIGHTS_DTYPE,
                           batch_size=BATCH_SIZE, evaluation_set="truth_panel")
    out = {}
    for position, clip in enumerate(clips, start=1):
        sha = clip["audio_sha256"]
        raw = (clip_cache / f"{sha}.audio").read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"{sha}: the cached clip is not the drawn clip")
        samples, _, _ = decode_to_mono_16k_with_rate_and_decoder(raw)
        out[sha] = decoder.decode_spans([samples])[0]
        print(f"  h448 decode {position}/{len(clips)} {sha[:12]}", flush=True)
    return out


def _site_range(row: Mapping[str, Any]) -> tuple[int, int] | None:
    """The reference characters the row questions: a site's carrier, or the whole word."""
    if row["mode"] == "tashkeel" and "reference_index" in row:
        return row["reference_index"], row["reference_index"] + 1
    if "word_index" in row:
        offsets = row["word_offsets"]
        return offsets[row["word_index"]], offsets[row["word_index"] + 1]
    return None


def _item_verdict(base_verdict: Mapping[str, Any], h448_verdict: Mapping[str, Any],
                  base_alignment: Mapping[str, Any]) -> str:
    """The plain reading of one item: different text, no recitation, the panel text partly off,
    or the models hearing the panel text. ``site_present`` stays a separate evidence field: a
    model can miss a letter it heard, so an absent site alone does not overrule the match."""
    if "yes" in (base_verdict["hears"], h448_verdict["hears"]):
        return "different text"
    if (base_verdict["hears"] == "unclear" and h448_verdict["hears"] == "unclear"
            and base_alignment["similarity"] < 0.4):
        return "not a recitation"
    if "partly" in (base_verdict["hears"], h448_verdict["hears"]):
        return "panel text partly off"
    return "no"


def _panel_rows(panel_dir: Path, decodes: Mapping[tuple, dict], ident: Mapping[tuple, dict],
                look: Mapping[tuple, dict], database, h448: Mapping[str, str],
                verdicts: Mapping[str, dict]) -> list[dict]:
    draw = json.loads((panel_dir / "draw.json").read_text(encoding="utf-8"))
    worklist = {row["id"]: row for row in read_jsonl(panel_dir / "worklist.jsonl")}
    page_rows = {row.site.site_id: row
                 for row in read_panel_worklist(panel_dir / "worklist.jsonl")}
    page_text = {site_id: panel_reference(row, panel_text(row))
                 for site_id, row in page_rows.items()}
    rows = []
    for item in draw["items"]:
        key = _key(item)
        panel_row = worklist[item["item_id"]]
        base_row = ident[key]
        look_row = look[key]
        reference_label = panel_row["surah_ayah"]
        reference_class = _class_of(database, reference_label)
        base = _identification_summary(base_row)
        clip_sha = item["audio_sha256"]
        base_decode = decodes[key]["spans"]
        h448_decode = h448[clip_sha]
        offsets = panel_row["word_offsets"]
        site = _site_range(panel_row)
        base_alignment = reference_alignment(panel_row["reference"], base_decode, offsets, site)
        h448_alignment = reference_alignment(panel_row["reference"], h448_decode, offsets, site)
        h448_identification = tlog_ident.identify(
            h448_decode, database=database,
            filename_ayah=look_row["filename_label"])
        h448_row = _new_identification(h448_identification, database)
        owner = verdicts.get(item["item_id"], {})
        base_verdict = verdict(base, reference_class, database, base_alignment)
        h448_verdict = verdict(h448_row, reference_class, database, h448_alignment)
        overall = _item_verdict(base_verdict, h448_verdict, base_alignment)
        rows.append({
            "item_id": item["item_id"],
            "page_key": page_key(item["item_id"]),
            "split": item["split"],
            "shard_file": item["shard_file"],
            "row": item["row"],
            "stratum": item["strata"],
            "kind": item["kind"],
            "question": item["question"],
            "prescribed": item.get("prescribed"),
            "reference_index": item.get("reference_index"),
            "surah_ayah": reference_label,
            "reference": panel_row["reference"],
            "page_text": dict(zip(("before", "carrier", "after"),
                                  page_text[item["item_id"]])),
            "reference_class": reference_class,
            "label_source": base_row["label_source"],
            "filename_label": look_row["filename_label"],
            "owner": {"heard": owner.get("heard"), "note": owner.get("note", "")},
            "base": {**base, "decode": base_decode, "alignment": base_alignment},
            "h448": {**h448_row, "decode": h448_decode, "alignment": h448_alignment},
            "base_verdict": base_verdict,
            "h448_verdict": h448_verdict,
            "overall": overall,
        })
    return rows


def _panel_census(rows: Sequence[dict]) -> dict:
    """The drawn items' model screen, split by the label's provenance and the panel split."""

    def tally(subset: Sequence[dict]) -> dict:
        answer = {
            "items": len(subset),
            "base_hears": dict(Counter(r["base_verdict"]["hears"] for r in subset)),
            "h448_hears": dict(Counter(r["h448_verdict"]["hears"] for r in subset)),
            "either_hears": sum(r["base_verdict"]["hears"] == "yes"
                                or r["h448_verdict"]["hears"] == "yes" for r in subset),
            "both_hear": sum(r["base_verdict"]["hears"] == "yes"
                             and r["h448_verdict"]["hears"] == "yes" for r in subset),
            "overall": dict(Counter(r["overall"] for r in subset)),
            "base_floor_fail": sum(r["base"]["floor_ok"] is False for r in subset),
            "h448_floor_fail": sum(r["h448"]["floor_ok"] is False for r in subset),
        }
        return answer

    by_source = defaultdict(list)
    for row in rows:
        by_source[row["label_source"]].append(row)
    by_split = defaultdict(list)
    for row in rows:
        by_split[row["split"]].append(row)
    return {
        "drawn": len(rows),
        "all": tally(rows),
        "by_label_source": {source: tally(subset) for source, subset in sorted(by_source.items())},
        "by_split": {split: tally(subset) for split, subset in sorted(by_split.items())},
    }


def _fresh_census(look: Mapping[tuple, dict], ident: Mapping[tuple, dict], database) -> dict:
    """The base teacher's committed screen over the whole look slice.

    The row's filename label is the tlog text; the model supports it when its best class is the
    filename ayah's text class (repeated ayat share a class). An unclean row carries no filename,
    so its text cannot be checked against a label at all: the number is reported, never folded
    into a "wrong" count.
    """
    def tally(subset: Sequence[dict]) -> dict:
        agree = disagree = unlabelled = straddles = floor_fail = weak = 0
        previous = following = other = 0
        for row in subset:
            facts = ident[_key(row)]
            straddles += bool(facts["straddles"])
            floor_fail += facts["id_floor_ok"] is False
            weak += facts["score"] is not None and facts["score"] < TRUST
            if row["filename_label"] is None or facts["class_label"] is None:
                unlabelled += 1
            elif _class_of(database, facts["class_label"]) == _class_of(
                    database, row["filename_label"]):
                agree += 1
            else:
                disagree += 1
                surah, ayah = (int(part) for part in row["filename_label"].split(":"))
                best = set(database.class_ayat(_class_of(database, facts["class_label"])))
                if (surah, ayah - 1) in best:
                    previous += 1
                elif (surah, ayah + 1) in best:
                    following += 1
                else:
                    other += 1
        return {
            "rows": len(subset), "supports_filename": agree, "another_ayah": disagree,
            "previous_ayah": previous, "next_ayah": following, "other_ayah": other,
            "no_label_or_match": unlabelled, "straddles": straddles,
            "floor_fail": floor_fail, "weak_match": weak,
        }

    clean = [row for row in look.values() if row["split"] == "clean"]
    unclean = [row for row in look.values() if row["split"] == "unclean"]
    gating = [row for row in clean if row["stratum"] == "gating"]
    gating_ids = {_key(row) for row in gating}
    gating_both = sum(ident[key]["label_source"] == "both" for key in gating_ids)
    return {
        "look": {
            "clean": tally(clean), "unclean": tally(unclean),
            "label_source": dict(Counter(ident[_key(row)]["label_source"]
                                         for row in look.values())),
        },
        "gating": {
            "rows": len(gating), "label_source_both": gating_both,
            "model_another_ayah": sum(
                ident[_key(row)]["label_source"] != "both" for row in gating),
        },
    }


def _missing_words(alignment: Mapping[str, Any]) -> str:
    words = [entry["word"] for entry in alignment["words_missing"]]
    return ", ".join(repr(word) for word in words) if words else "—"


def _match(model: Mapping[str, Any]) -> str:
    """The model's best ayah match, or that it made none: an empty decode has no ``score``."""
    if model["score"] is None:
        return "no ayah match"
    return f"best {model['class_label']} (score {model['score']:.3f})"


def _markdown(census: Mapping[str, Any], fresh: Mapping[str, Any],
              verdict_rows: Sequence[dict]) -> str:
    """The evidence document: one block per answered item, then the two screens."""
    lines = ["# #340 truth panel — model cross-check evidence", "",
             "Generated by `python -m tadabur.truth_panel_xcheck`. Numbers are this run's;",
             "the owner-facing readout is the task's `readout.md`.", ""]
    lines += ["## Answered items", ""]
    for row in verdict_rows:
        owner = row["owner"]
        lines += [
            f"### {row['item_id']} — owner: {owner['heard'] or '—'}"
            f"{' / ' + repr(owner['note']) if owner['note'] else ''}",
            "",
            f"- Page text: {row['surah_ayah']} (label source `{row['label_source']}`)"
            f"{' — tlog label ' + row['filename_label'] if row['filename_label'] else ''}",
            f"- Page shows: {row['page_text']['before']} **[{row['page_text']['carrier']}]**"
            f" {row['page_text']['after']}",
            f"- Reference: `{row['reference']}`",
            f"- Base teacher: {_match(row['base'])}, floor "
            f"{'pass' if row['base']['floor_ok'] else 'FAIL'};"
            f" reference similarity {row['base']['alignment']['similarity']:.2f},"
            f" lead {row['base']['alignment']['lead']:.2f},"
            f" tail {row['base']['alignment']['tail']:.2f},"
            f" missing {_missing_words(row['base']['alignment'])}",
            f"- h448: {_match(row['h448'])}, floor "
            f"{'pass' if row['h448']['floor_ok'] else 'FAIL'};"
            f" reference similarity {row['h448']['alignment']['similarity']:.2f},"
            f" lead {row['h448']['alignment']['lead']:.2f},"
            f" tail {row['h448']['alignment']['tail']:.2f},"
            f" missing {_missing_words(row['h448']['alignment'])}",
            f"- Base verdict: **{row['base_verdict']['hears']}** — "
            f"{row['base_verdict']['why']}; questioned place "
            f"{'present' if row['base']['alignment']['site_present'] else 'ABSENT'}",
            f"- h448 verdict: **{row['h448_verdict']['hears']}** — "
            f"{row['h448_verdict']['why']}; questioned place "
            f"{'present' if row['h448']['alignment']['site_present'] else 'ABSENT'}",
            f"- Overall: **{row['overall']}**",
            "", "Base decode:", "", f"    {row['base']['decode']}", "",
            "h448 decode:", "", f"    {row['h448']['decode']}", "",
        ]
    lines += [
        "## Drawn items screen (all 120)", "",
        "```json", json.dumps(census, ensure_ascii=False, indent=1), "```", "",
        "## fresh.look screen (base teacher, committed #337 identification)", "",
        "```json", json.dumps(fresh, ensure_ascii=False, indent=1), "```", "",
    ]
    return "\n".join(lines)


def _attach_verdicts(rows: Sequence[dict], verdicts: Mapping[str, dict]) -> list[dict]:
    return [row for row in rows if row["item_id"] in verdicts]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--panel-dir", type=Path, required=True,
                        help="holds draw.json and worklist.jsonl")
    parser.add_argument("--fresh-dir", type=Path, required=True, help="holds look.jsonl")
    parser.add_argument("--decodes-dir", type=Path, required=True,
                        help="the #337 fresh decode tree's parent (holds fresh.look/)")
    parser.add_argument("--ident-dir", type=Path, required=True,
                        help="the #337 fresh ident tree's parent (holds fresh.look/)")
    parser.add_argument("--clip-cache", type=Path, required=True,
                        help="clips as <audio_sha256>.audio")
    parser.add_argument("--h448-checkpoint", type=Path, required=True)
    parser.add_argument("--verdicts", type=Path,
                        help="a verdicts.jsonl snapshot; without it no owner columns")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    database, _bars, _k = tlog_ident.load_identifier()
    look = _load_look(args.fresh_dir / "look.jsonl")
    decodes = _read_trees(args.decodes_dir, "fresh.look")
    ident = _read_trees(args.ident_dir, "fresh.look")
    verdicts = {}
    if args.verdicts is not None:
        verdicts = {row["site_id"]: row for row in read_jsonl(args.verdicts)}

    draw = json.loads((args.panel_dir / "draw.json").read_text(encoding="utf-8"))
    unique = {clip["audio_sha256"]: clip for clip in draw["items"]}
    print(f"decoding {len(unique)} clips with h448", flush=True)
    h448 = _decode_clips(unique.values(), args.clip_cache, args.h448_checkpoint)

    rows = _panel_rows(args.panel_dir, decodes, ident, look, database, h448, verdicts)
    census = _panel_census(rows)
    fresh = _fresh_census(look, ident, database)
    answered = _attach_verdicts(rows, verdicts)

    (args.out_dir / "panel.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (args.out_dir / "fresh.json").write_text(
        json.dumps(fresh, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (args.out_dir / "evidence.md").write_text(
        _markdown(census, fresh, answered), encoding="utf-8")
    print(f"wrote {args.out_dir}/panel.json, fresh.json, evidence.md", flush=True)


if __name__ == "__main__":
    main()
