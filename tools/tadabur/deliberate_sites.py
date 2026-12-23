"""The deliberate-takes site list (#341): where the owner records a dropped vowel.

The primary dropped-vowel truth set for the clean tlog fine-tune replaces the synthetic
plants (#343, 0/116 caught) with the owner's own voice: one **correct** take and one **drop**
take per site, so the set reports the catch, the ``followed_text`` ceiling and the paired
false-sukun rate on correct recitation.

A **site** is the consonant C1 that turns sakin when its short vowel is dropped, named by its
index in the ayah's ``hafs_segment_reference`` reference, so its position is the one every
other pipeline aligns against. Two strata, never pooled:

* :data:`MID_WORD` — exactly :func:`tadabur.plant_sites.plant_sites`: the #335 oracle and the
  same rule the synthetic plants used, so a site means the same thing in both sets.
* :data:`FINAL_WASL` — a dropped word-final short vowel recited in wasl. A word is a site
  only when its last reference character is a plain haraka after a consonant, the next word
  exists and starts consonant + vowel (a join into hamzat wasl or a sakin letter makes the
  vowel a helping vowel, not a case ending), the Uthmani word carries no waqf sign, and the
  #335 oracle finds :data:`~tadabur.sukun_reference.WASL_FINAL` under the drop and nothing
  before it. The phrase always continues past the word, so the drop is heard in wasl and
  never confused with a legitimate pause.

The draw is fixed before any recording: a salted rank order (:func:`select_sites`), a cap per
surah, and a count per stratum, so :func:`build_site_list` over the in-scope ayat is
deterministic and extends as a nested prefix. Amendment A4 (2026-12-23) extends ``mid_word``
to 200 sites (:data:`EXTENSIONS`): the original cap 5 continues until every surah is full
(site 197), then the rest are drawn at cap 6. The committed 110 rows stay an exact prefix and
only ``mid_word`` grows. :func:`worklist` lays the takes out per site, one correct and one
drop, with which comes first alternating site by site (ADR-0006).

Usage (from ``tools/``)::

  python -m tadabur.deliberate_sites [--out-dir DIR]   # writes the committed site list

The output directory holds ``sites.jsonl`` (one row per site, in selection order),
``summary.json`` (salt, caps, extensions, counts, population and the skipped ayat) and
``provenance.json`` (no model, no parent). Regenerating reproduces them byte for byte.
"""

from __future__ import annotations

import argparse
import bisect
import dataclasses
import json
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .plant_sites import PlantSite, plant_sites, planted_reference
from .sukun_reference import WASL_FINAL, VOWELS, SukunSite, sukun_sites
from .synthetic_edit_plan import HARAKAT, rank
from .truth_sites import CONSONANTS
from .waqf_segments import uthmani_words

#: The salted order every draw in this work is made in, and the seed it records.
SALT = "issue-341-deliberate-takes-v1"

MID_WORD = "mid_word"
FINAL_WASL = "final_wasl"
#: The strata, in the order the site list and the readouts name them.
STRATA = (MID_WORD, FINAL_WASL)

#: How many sites each stratum's first draw takes (architect r5; the verb-prefix stratum was
#: dropped).
COUNTS = {MID_WORD: 100, FINAL_WASL: 10}
#: The per-surah cap each stratum's first draw applies independently, in salted-rank order.
CAPS = {MID_WORD: 5, FINAL_WASL: 2}
#: The A4 extension (owner amendment 2026-12-23): ``stratum -> (total count, raised cap)``.
#: The first draw continues at its own cap until no surah can take another, then the rest
#: are drawn at the raised cap. Only ``mid_word`` grows.
EXTENSIONS = {MID_WORD: (200, 6)}

#: The mushaf ranges the owner draws from (owner, 2026-12-06): juz 1-3 (1:1..3:92, juz 4
#: starts at 3:93) and juz 29-30 (67:1..114:6).
SCOPE_SPANS = (((1, 1), (3, 92)), ((67, 1), (114, 6)))

#: The two takes a site gets: the phrase as written, and the same phrase with the site's
#: vowel dropped.
INTENTS = ("correct", "drop")

#: Waqf signs U+06D6..U+06DC: a word carrying one can be paused on, so a dropped final vowel
#: there is legitimate waqf rather than a mistake.
WAQF_SIGNS = frozenset(chr(code) for code in range(0x06D6, 0x06DD))

SITE_DIR = Path(__file__).parent / "deliberate_takes"


def in_scope(surah: int, ayah: int) -> bool:
    """Whether ``surah:ayah`` is in juz 1-3, 29 or 30 (:data:`SCOPE_SPANS`)."""
    return any(start <= (surah, ayah) <= end for start, end in SCOPE_SPANS)


@dataclass(frozen=True)
class Site:
    """One consonant that turns sakin under the drop, and the phrase that surrounds it.

    ``site_id`` is ``"<stratum>:<surah>:<ayah>:<c1_index>"`` with ``c1_index`` a position in
    the ayah's ``hafs_segment_reference`` reference; ``word_index`` is the ayah word holding
    C1 and ``words`` the Uthmani words of the five-word phrase ``[window_start, window_end)``.

    ``site_word`` is the **reference** word C1 sits in and ``site_index`` C1's position in
    it, so the capture page can point at the exact letter: two sites can share a phrase and
    even a word, and without the letter the page's instruction would be identical for both.
    """

    site_id: str
    stratum: str
    surah: int
    ayah: int
    c1_index: int
    word_index: int
    window_start: int
    window_end: int
    words: tuple[str, ...]
    site_word: str = ""
    site_index: int = 0

    @property
    def site_char(self) -> str:
        """The consonant that turns sakin under the drop."""
        return self.site_word[self.site_index] if self.site_word else ""


@dataclass(frozen=True)
class WorkItem:
    """One take of one site, in the order the capture page serves it."""

    site: Site
    intent: str
    order: int


@dataclass(frozen=True)
class SiteList:
    """The whole draw: the selected sites, each stratum's every readable site, the ayat
    :func:`load_ayah` could not read or :func:`ayah_sites` refused, and the draw policy
    (first-draw caps and any extensions) that produced the selection."""

    selected: list[Site]
    population: dict[str, int]
    skipped: list[str]
    caps: dict[str, int]
    extensions: dict[str, tuple[int, int]]


def _window(index: int, count: int) -> tuple[int, int]:
    """The five-word phrase window around word ``index``, slid inside ``[0, count)``
    (the whole ayah when it has fewer than five words)."""
    start = max(0, min(index - 2, count - 5))
    return start, min(count, start + 5)


def _word_of(offsets: Sequence[int], index: int) -> int:
    """The word ``index`` lies in: the last offset not past it."""
    return bisect.bisect_right(offsets, index) - 1


def _site(surah: int, ayah: int, stratum: str, reference: str, offsets: Sequence[int],
          words: Sequence[str], c1_index: int) -> Site:
    word = _word_of(offsets, c1_index)
    start, end = _window(word, len(words))
    site_word = reference[offsets[word]:offsets[word + 1]].rstrip(" ")
    return Site(f"{stratum}:{surah}:{ayah}:{c1_index}", stratum, surah, ayah, c1_index,
                word, start, end, tuple(words[start:end]),
                site_word=site_word, site_index=c1_index - offsets[word])


def _final_wasl_sites(surah: int, ayah: int, reference: str, offsets: Sequence[int],
                      words: Sequence[str]) -> list[Site]:
    """Every ``final_wasl`` site of one ayah (module docstring), in word order."""
    unplanted = {site.index for site in sukun_sites(reference, offsets)}
    found = []
    for word in range(len(words) - 1):
        last = offsets[word + 1] - 1
        while last > offsets[word] and reference[last] == " ":
            last -= 1
        if (last < 2 or reference[last] not in HARAKAT
                or reference[last - 1] not in CONSONANTS
                or WAQF_SIGNS & set(words[word])):
            continue
        following = offsets[word + 1]
        if (following + 1 >= len(reference) or reference[following] not in CONSONANTS
                or reference[following + 1] not in VOWELS):
            continue
        c1 = last - 1
        planted, planted_offsets = planted_reference(reference, offsets, PlantSite(c1))
        if c1 in unplanted or SukunSite(c1, WASL_FINAL) not in sukun_sites(
                planted, planted_offsets):
            continue
        found.append(_site(surah, ayah, FINAL_WASL, reference, offsets, words, c1))
    return found


def ayah_sites(surah: int, ayah: int, reference: str, offsets: Sequence[int],
               words: Sequence[str]) -> list[Site]:
    """Every site of one ayah, in reference order.

    ``words`` are the ayah's Uthmani words, one per offset span: a count that disagrees with
    ``offsets`` is refused rather than guessed at. An ayah of fewer than three words has no
    site (the phrase must surround it).
    """
    if len(words) != len(offsets) - 1:
        raise ValueError(f"{surah}:{ayah}: {len(words)} Uthmani words but {len(offsets) - 1} "
                         "reference spans")
    if len(words) < 3:
        return []
    found = [_site(surah, ayah, MID_WORD, reference, offsets, words, plant.consonant)
             for plant in plant_sites(reference, offsets)]
    found += _final_wasl_sites(surah, ayah, reference, offsets, words)
    return sorted(found, key=lambda site: site.c1_index)


def select_sites(sites: Iterable[Site], stratum: str, count: int, cap: int) -> list[Site]:
    """``count`` sites of ``stratum`` in salted-rank order, at most ``cap`` per surah.

    The order is :func:`~tadabur.synthetic_edit_plan.rank` of the site id, independent of the
    input order. A site is skipped only when its surah already holds ``cap`` selected sites,
    so the first ``count`` are a nested prefix and the cap holds at every prefix length.
    """
    ranked = sorted((site for site in sites if site.stratum == stratum),
                    key=lambda site: rank(site.site_id, SALT))
    per_surah: Counter[int] = Counter()
    chosen = []
    for site in ranked:
        if len(chosen) == count:
            break
        if per_surah[site.surah] >= cap:
            continue
        per_surah[site.surah] += 1
        chosen.append(site)
    return chosen


def extend_sites(chosen: Sequence[Site], sites: Iterable[Site], stratum: str, count: int,
                 cap: int) -> list[Site]:
    """Continue a frozen ``chosen`` draw of ``stratum`` to ``count`` sites at ``cap`` per surah.

    ``chosen`` keeps its order and is never unseated: a ``count`` below its length is
    refused. The remaining sites are admitted in salted-rank order, each only while its
    surah, counting the chosen sites, holds fewer than ``cap``, so the result extends the
    frozen draw and nested counts are prefixes.
    """
    if len(chosen) > count:
        raise ValueError(f"a draw of {count} {stratum} sites cannot hold the frozen "
                         f"{len(chosen)}")
    per_surah: Counter[int] = Counter(site.surah for site in chosen)
    taken = {site.site_id for site in chosen}
    result = list(chosen)
    ranked = sorted((site for site in sites
                     if site.stratum == stratum and site.site_id not in taken),
                    key=lambda site: rank(site.site_id, SALT))
    for site in ranked:
        if len(result) == count:
            break
        if per_surah[site.surah] >= cap:
            continue
        per_surah[site.surah] += 1
        result.append(site)
    return result


def worklist(sites: Sequence[Site]) -> list[WorkItem]:
    """Each site's two takes, back to back, in ``sites`` order (ADR-0006).

    At a site's position ``k`` in its own stratum an even ``k`` records ``correct`` first and
    an odd ``k`` records ``drop`` first, so any prefix of the sitting is balanced.
    """
    positions: Counter[str] = Counter()
    items = []
    for site in sites:
        position = positions[site.stratum]
        positions[site.stratum] += 1
        first, second = INTENTS if position % 2 == 0 else INTENTS[::-1]
        items.append(WorkItem(site, first, 1))
        items.append(WorkItem(site, second, 2))
    return items


def load_ayah(surah: int, ayah: int) -> tuple[str, list[int], list[str]]:
    """An ayah's realized reference, its word offsets and its Uthmani words.

    Raises :class:`LookupError` on the ayat the phonetizer cannot read (the
    ``FALLBACK_PHONEMES`` waqf-on-leen ayat): a hand-made fallback string has no word
    offsets, so no position in it is a position in a real reference, and there is no
    fallback here either.
    """
    from .waqf_segments import hafs_segment_reference

    words = uthmani_words(f"{surah}:{ayah}")
    try:
        reference, offsets = hafs_segment_reference()(words)
    except (KeyError, IndexError) as exc:
        raise LookupError(f"{surah}:{ayah} cannot be phonetized") from exc
    return reference, offsets, words


def build_site_list(
    ayat: Iterable[tuple[int, int]],
    load: Callable[[int, int], tuple[str, list[int], list[str]]],
    counts: dict[str, int] = COUNTS,
    caps: dict[str, int] = CAPS,
    extensions: dict[str, tuple[int, int]] | None = None,
) -> SiteList:
    """The whole draw over the in-scope ``ayat``, each stratum to its count and its cap.

    An ayah ``load`` cannot read, or whose word count disagrees with its offsets, is skipped
    and listed in ``skipped`` (``"s:a"``, in the order given) rather than narrowed or
    guessed. ``population`` is every site of every readable in-scope ayah, per stratum.

    A stratum in ``extensions`` (``stratum -> (total count, raised cap)``) keeps its first
    draw, continues it at the original cap until every surah is full or the pool is exhausted,
    then appends the rest at the raised cap. The extension rows follow the first draw of
    every stratum.
    """
    extensions = extensions or {}
    found: dict[str, list[Site]] = {stratum: [] for stratum in STRATA}
    skipped = []
    for surah, ayah in ayat:
        if not in_scope(surah, ayah):
            continue
        try:
            reference, offsets, words = load(surah, ayah)
            sites = ayah_sites(surah, ayah, reference, offsets, words)
        except (LookupError, ValueError):
            skipped.append(f"{surah}:{ayah}")
            continue
        for site in sites:
            found[site.stratum].append(site)
    selected = []
    extended = []
    for stratum in STRATA:
        first = select_sites(found[stratum], stratum, counts[stratum], caps[stratum])
        selected.extend(first)
        if stratum not in extensions:
            continue
        total, raised_cap = extensions[stratum]
        if total < counts[stratum]:
            raise ValueError(f"an extension of {stratum} to {total} is under its first draw "
                             f"of {counts[stratum]}")
        grown = select_sites(found[stratum], stratum, total, caps[stratum])
        continued = extend_sites(grown, found[stratum], stratum, total, raised_cap)
        extended.extend(continued[len(first):])
    return SiteList(
        selected=selected + extended,
        population={stratum: len(found[stratum]) for stratum in STRATA},
        skipped=skipped,
        caps=dict(caps),
        extensions=dict(extensions),
    )


def _mushaf_ayat() -> list[tuple[int, int]]:
    """Every ``(surah, ayah)`` of the mushaf, in mushaf order."""
    from generate_phonemes import HAFS_AYAH_COUNTS

    return [(surah, ayah) for surah, count in enumerate(HAFS_AYAH_COUNTS, start=1)
            for ayah in range(1, count + 1)]


def _rows(result: SiteList) -> list[dict[str, object]]:
    """The site list rows: each :class:`Site` field, its position in its stratum, and the
    first take its position schedules."""
    positions: Counter[str] = Counter()
    rows = []
    for site in result.selected:
        position = positions[site.stratum]
        positions[site.stratum] += 1
        rows.append({**dataclasses.asdict(site), "position": position,
                     "first_intent": INTENTS[position % 2]})
    return rows


def read_sites(path: Path) -> list[Site]:
    """The site list at ``path``, in file order."""
    fields = {field.name for field in dataclasses.fields(Site)}
    sites = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row["words"] = tuple(row["words"])
            sites.append(Site(**{key: row[key] for key in fields}))
    return sites


def write_site_list(out_dir: Path, result: SiteList) -> None:
    """Write ``sites.jsonl``, ``summary.json`` and ``provenance.json`` into ``out_dir``."""
    from .tlog_index import write_json, write_jsonl
    from training.lineage import write_provenance

    out_dir = Path(out_dir)
    sites_path = out_dir / "sites.jsonl"
    write_jsonl(_rows(result), sites_path)
    write_json({
        "salt": SALT,
        "caps": result.caps,
        "extensions": {stratum: {"count": total, "cap": cap}
                       for stratum, (total, cap) in result.extensions.items()},
        "counts": {stratum: sum(site.stratum == stratum for site in result.selected)
                   for stratum in STRATA},
        "population": result.population,
        "skipped_ayat": result.skipped,
    }, out_dir / "summary.json")
    write_provenance(
        out_dir,
        kind="deliberate-takes-site-list",
        parents=(),
        data_slices=(
            {"input": "quran-transcript Uthmani words and Hafs phonetizer"},
            {"scope": "juz 1-3 (1:1-3:92) and juz 29-30 (67:1-114:6)"},
            *({"extension": f"{stratum}: cap {result.caps[stratum]} to exhaustion then "
                            f"cap {cap}, to {total} sites"}
              for stratum, (total, cap) in result.extensions.items()),
        ),
        label_files=(sites_path,),
        repo=Path(__file__).resolve().parents[2],
    )


def main(argv: list[str] | None = None) -> int:
    """Draw the site list over the in-scope ayat and write it (module docstring)."""
    parser = argparse.ArgumentParser(description="Draw the #341 deliberate-takes site list.")
    parser.add_argument("--out-dir", type=Path, default=SITE_DIR,
                        help="Where to write the site list (default: the committed directory).")
    args = parser.parse_args(argv)
    result = build_site_list(_mushaf_ayat(), load_ayah, extensions=EXTENSIONS)
    write_site_list(args.out_dir, result)
    print(json.dumps({"selected": {stratum: sum(site.stratum == stratum
                                                for site in result.selected)
                                   for stratum in STRATA},
                      "population": result.population,
                      "skipped": len(result.skipped)}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
