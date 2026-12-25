"""Build the model-free realized take reference for every deliberate-take site (#409).

``sites.jsonl`` names 210 signed sites, each with the five-word Uthmani window and the exact
letter C1 that turns sakin under the drop. Every model decode of a take is graded against the
same realized reference, so it is built once on CPU, before any model sees a take, and written
beside the site list:

``tools/tadabur/deliberate_takes/references.jsonl``
    one row per site, in site-list order: ``site_id``, ``reference`` (the phonetizer's realized
    reference for the window), ``word_offsets`` (the start of each window word in that string,
    one per word), ``reference_index`` (C1's position: the site word's offset plus
    ``site_index``), ``prescribed`` (the haraka name after C1) and ``rule`` (``"plain"``, or
    ``"next_word_cut"`` for the two windows whose phonetization needs the ayah's next word
    appended before cutting it off, so the last window word keeps its wasl form).
``tools/tadabur/deliberate_takes/provenance.references.json``
    no model and no parent; binds the site list and the references file.

Regenerating reproduces both files byte for byte; the site list's own ``provenance.json`` is
never rewritten.

Usage (from ``tools/``)::

  python -m tadabur.take_references [--sites PATH] [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tadabur import waqf_segments
from tadabur.deliberate_sites import SITE_DIR, Site, read_sites
from tadabur.truth_sites import HARAKA_CHARS
from tadabur.tlog_index import sha256_file, write_jsonl

REPO_ROOT = Path(__file__).resolve().parents[2]
REFERENCES_NAME = "references.jsonl"
PROVENANCE_NAME = "provenance.references.json"
HARAKA_NAMES = {char: name for name, char in HARAKA_CHARS.items()}


def _row(site: Site, reference) -> dict:
    """One site's realized reference row (r13 §3, with ``word_offsets``)."""
    words = list(site.words)
    rule = "plain"
    try:
        text, offsets = reference(words)
    except KeyError:  # a waqf lands on a leen word at the window's end
        ayah = waqf_segments.uthmani_words(f"{site.surah}:{site.ayah}")
        text, offsets = reference([*words, ayah[site.window_end]])
        text = text[:offsets[len(words)]].rstrip(" ")
        rule = "next_word_cut"
    position = site.word_index - site.window_start
    index = offsets[position] + site.site_index
    following = site.site_word[site.site_index + 1]
    if following not in HARAKA_NAMES:
        raise ValueError(f"{site.site_id}: the carrier is followed by {following!r}, not a haraka")
    return {
        "site_id": site.site_id,
        "reference": text,
        "word_offsets": offsets[:len(words)],
        "reference_index": index,
        "prescribed": HARAKA_NAMES[following],
        "rule": rule,
    }


def build_references(sites: list[Site]) -> list[dict]:
    """One reference row per site, in site-list order; a repeated site id is refused."""
    seen: set[str] = set()
    for site in sites:
        if site.site_id in seen:
            raise ValueError(f"the site list repeats site {site.site_id}")
        seen.add(site.site_id)
    reference = waqf_segments.hafs_segment_reference()
    return [_row(site, reference) for site in sites]


def check_references(rows: list[dict], sites: list[Site]) -> None:
    """Refuse a duplicate row, a site with no row and a row for no site, naming the site."""
    site_ids = [site.site_id for site in sites]
    listed = set(site_ids)
    seen: set[str] = set()
    for row in rows:
        site_id = row.get("site_id")
        if site_id in seen:
            raise ValueError(f"the take references repeat site {site_id}")
        seen.add(site_id)
        if site_id not in listed:
            raise ValueError(f"the take references name a site not in the site list: {site_id}")
    for site_id in site_ids:
        if site_id not in seen:
            raise ValueError(f"the site list has no take reference for {site_id}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--sites", type=Path, default=SITE_DIR / "sites.jsonl",
                        help="the committed deliberate-take site list")
    parser.add_argument("--out-dir", type=Path, default=SITE_DIR,
                        help="the directory that holds the site list and its references")
    args = parser.parse_args(argv)

    from training import freeze_inputs
    from training.lineage import write_provenance

    expected = next(spec.sha256 for spec in freeze_inputs.INPUT_SPECS
                    if spec.name == "deliberate_sites")
    digest = sha256_file(args.sites)
    if digest != expected:
        raise ValueError(
            f"the site list {args.sites} has sha256 {digest}, not the signed {expected}")
    sites = read_sites(args.sites)
    rows = build_references(sites)
    check_references(rows, sites)
    out_dir = Path(args.out_dir)
    references_path = out_dir / REFERENCES_NAME
    write_jsonl(rows, references_path)
    write_provenance(
        out_dir,
        kind="deliberate-takes-references",
        parents=(),
        data_slices=(
            {"input": "quran-transcript Uthmani words and Hafs phonetizer"},
            {"rule": "plain, except next_word_cut for the two leen windows (principal r13 §3)"},
        ),
        label_files=(Path(args.sites), references_path),
        filename=PROVENANCE_NAME,
        repo=REPO_ROOT,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
