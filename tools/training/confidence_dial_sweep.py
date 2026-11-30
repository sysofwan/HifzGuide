"""The confidence dial's τ sweep (#338): where a dial flag still catches a labelled mistake.

A word's margin comes from :mod:`training.confidence_dial`; this module turns margins and the
Muraja harness's own flags into the table the readout reports. A word is flagged by the dial
only when the harness flags it **and** its margin exceeds τ, so the dial can only remove flags
the app would show. Margins can be negative -- the reference likelihood sums over alignments,
which can exceed the single best free path -- so τ = 0 is a real cut, not the harness baseline.
An unbounded τ (`-inf` in memory, written as JSON ``null``: "no floor") is exactly the harness's
own flag count.

The report has one row per model, scoring, FT fold set, population and τ:

* ``flags`` -- gated flags, over the ``pages`` the group read (``flags_per_page``). Every word
  is reported in the ``frame`` population, and the fresh slice's gating stratum alone in the
  ``gating`` population when it holds any word;
* ``kept_share`` -- the row's flags over its own group's flags at τ = −∞ (``null`` when the
  harness flags nothing there): the share of flags the dial keeps;
* ``catches`` -- per **label source**, never pooled: the labelled mistakes the gated flags
  reach, and their weights. A label source is a panel verdict (weighted by its HT weight), a
  planted mistake, a hard case, or ``none``; #345 chooses the headline source.
* ``false_flags`` -- per **label source**, the words a verdict calls correct that a gated flag
  shows anyway. Exact for the labelled words; unlabelled words are not counted as anything.
* ``false_flags_weighted`` -- the same per source, HT-weighted: ``correct_weight`` and
  ``flagged_weight`` always; ``false_flags_per_page`` only when the manifest declares that
  source's ``exposure`` (the pages its sampling population covers). Without a declaration the
  estimate is null, never inferred from which sampled words happen to be labelled.

``strict`` is the headline scoring and ``shipped_default`` the secondary; the FT fold test runs
each of :data:`training.muraja_policy.FT_FOLD_GROUPS` alone and all together beside no fold.
The Muraja commit is explicit in every report and the frozen pin (:data:`MURAJA_COMMIT`) is
refused: the sweep grades new work.

Only the two clean baselines may be measured (:func:`require_baseline_model`). A report carries
no numbers of its own -- they are the manifest's and the harness's -- and is written
deterministically, so a rerun reproduces its bytes.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from training import lineage
from training import muraja_policy as mp

#: The only models the dial measures: the clean baselines every trained arm must beat.
BASELINE_MODELS = ("base", "h448")
#: The fold-set labels a table row uses: none, each group alone (or a group set), all together.
NO_FOLD = "none"
ALL_FOLDS = "all"
FOLD_LABELS = (NO_FOLD, *mp.FT_FOLD_GROUPS, ALL_FOLDS)
#: A word label's verdict: a mistake to catch, or a word that is known correct.
MISTAKE = "mistake"
CORRECT = "correct"
VERDICTS = (MISTAKE, CORRECT)
NO_LABEL = "none"
NO_SOURCE = "none"
#: The scoring names the tables lead with.
HEADLINE_SCORING = mp.STRICT.name
SECONDARY_SCORING = mp.SHIPPED_DEFAULT.name
#: The two populations every row is reported in, headline first: the whole frame and (only
#: when some word is gating) the fresh slice's gating stratum alone.
POPULATION_FRAME = "frame"
POPULATION_GATING = "gating"
POPULATION_ORDER = (POPULATION_FRAME, POPULATION_GATING)


def require_baseline_model(model: str) -> str:
    """``model`` if it is one of :data:`BASELINE_MODELS`; ``ValueError`` otherwise."""
    if model not in BASELINE_MODELS:
        raise ValueError(f"the confidence dial measures only {BASELINE_MODELS}, not {model!r}")
    return model


def measured_margin(item: str, word: int, margin: float) -> float:
    """``margin`` if it is a finite number; ``ValueError`` naming the item and word otherwise.

    A measured margin is a difference of two finite log-likelihoods. NaN would make ``m > τ``
    false at every threshold, including the harness baseline, so a numerical failure would read
    as a cleanly suppressed flag; an infinity is not a measurement either.
    """
    if not math.isfinite(margin):
        raise ValueError(
            f"{item!r} word {word}: margin {margin!r} is not a finite number, so it cannot be "
            "gated; fix the posteriors or the reference rather than reporting a flag"
        )
    return margin


@dataclass(frozen=True)
class WordLabel:
    """One word's label: its verdict, the source that gives it, and the panel's weight.

    ``weight`` is the label's HT weight: how many words of the population it stands for (1 for a
    planted mistake). Both are validated here, at the label's own boundary, so a typo cannot
    quietly leave the catch denominator.
    """

    word: int
    label: str
    source: str = NO_SOURCE
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.label not in VERDICTS:
            raise ValueError(
                f"word {self.word}: {self.label!r} is not a verdict; expected one of {VERDICTS}"
            )
        if not math.isfinite(self.weight) or self.weight <= 0:
            raise ValueError(
                f"word {self.word}: HT weight must be a positive finite number, got {self.weight!r}"
            )


@dataclass(frozen=True)
class DialItem:
    """One item to grade: its checks, every word's margin, and the words whose verdict is known.

    ``key`` names the item's audio in the slice manifest; ``checks`` are the Muraja checks
    (:mod:`training.muraja_policy`) and ``margins`` maps 1-based phoneme word to the dial margin
    (:func:`training.confidence_dial.word_margins`). A word with no label is gauged only for
    flags, never for a catch.
    """

    key: str
    surah: int
    ayah: int
    start_word: int
    checks: tuple[dict, ...]
    margins: Mapping[int, float]
    labels: tuple[WordLabel, ...] = ()
    #: The fresh slice's frozen ``gating`` stratum: every one of the item's words is then also
    #: reported in the ``gating`` population beside the whole frame.
    gating: bool = False


@dataclass(frozen=True)
class DialWord:
    """One word under one model, scoring and fold set: its margin, the harness flag, its label."""

    model: str
    scoring: str
    fold: str
    item: str
    page: int
    word: int
    margin: float
    flagged: bool
    label: str = NO_LABEL
    label_source: str = NO_SOURCE
    weight: float = 1.0
    gating: bool = False


def labels_by_word(item: DialItem) -> dict[int, WordLabel]:
    """The item's one authoritative verdict per word; a repeated word is refused.

    The sweep reports each source separately, so a word labelled twice would otherwise lose
    one verdict to the dictionary and its catch would vanish from the denominator.
    """
    labels: dict[int, WordLabel] = {}
    for label in item.labels:
        if label.word in labels:
            raise ValueError(
                f"{item.key!r} word {label.word}: more than one label; a word has one verdict"
            )
        labels[label.word] = label
    return labels


def _fold_label(folds: Sequence[str]) -> str:
    if not folds:
        return NO_FOLD
    if tuple(folds) == mp.FT_FOLD_GROUPS:
        return ALL_FOLDS
    return folds[0]


def _flagged(kept: Mapping | None, scoring: mp.Scoring) -> bool:
    """The app shows the word as not correct (a pending grade is not a flag)."""
    if kept is None or kept["quality"] == mp.PENDING:
        return False
    return mp.displayed(kept["quality"], scoring) != mp.CORRECT


def dial_words(items: Sequence[DialItem], harness: mp.Harness | None, *, model: str) -> list[DialWord]:
    """Every word of every item, graded under both scorings and all four fold sets.

    One harness run grades the whole manifest: one request per item, one engine run per
    scoring and fold set. ``model`` is recorded on every word; only the baselines are measured.
    """
    require_baseline_model(model)
    if harness is None:
        raise ValueError("the confidence dial needs a built Muraja harness")
    bases = (mp.STRICT, mp.SHIPPED_DEFAULT)
    graded = [(base.name, scoring) for base in bases for scoring in mp.ft_fold_scorings(base)]
    scorings = [scoring for _, scoring in graded]
    requests = [
        mp.request(
            mp.Item(item.key, (), tuple(item.checks)),
            mp.Placement(item.surah, item.ayah, item.start_word, {
                str(word): mp.MurajaSite(item.surah, item.ayah, word, None)
                for word in item.margins
            }),
            scorings,
        )
        for item in items
    ]
    _, results = harness.run(requests)
    by_engine = {(result["item"], result["scoring"]): result for result in results}
    words: list[DialWord] = []
    for item in items:
        labels = labels_by_word(item)
        for base_name, scoring in graded:
            result = by_engine[(item.key, scoring.engine_name)]
            kept = {grade["word"]: grade for grade in result["final"]}
            for word, margin in sorted(item.margins.items()):
                label = labels.get(word)
                words.append(DialWord(
                    model=model, scoring=base_name, fold=_fold_label(scoring.ft_folds),
                    item=item.key, page=result["page"], word=word, margin=margin,
                    flagged=_flagged(kept.get(word), scoring),
                    label=label.label if label else NO_LABEL,
                    label_source=label.source if label else NO_SOURCE,
                    weight=label.weight if label else 1.0,
                    gating=item.gating,
                ))
    return words


def _gated(word: DialWord, tau: float) -> bool:
    return word.flagged and word.margin > tau


def _catches(group: Sequence[DialWord], tau: float) -> dict[str, dict]:
    """Per label source, the mistakes and the gated flags that reach them."""
    by_source: dict[str, list[DialWord]] = defaultdict(list)
    for word in group:
        if word.label == MISTAKE:
            by_source[word.label_source].append(word)
    return {
        source: {
            "mistakes": len(words),
            "caught": sum(1 for word in words if _gated(word, tau)),
            "mistake_weight": math.fsum(word.weight for word in words),
            "caught_weight": math.fsum(word.weight for word in words if _gated(word, tau)),
        }
        for source, words in sorted(by_source.items())
    }


def _false_flags(group: Sequence[DialWord], tau: float) -> dict[str, dict]:
    """Per label source, the verdict-correct words a gated flag still shows."""
    by_source: dict[str, list[DialWord]] = defaultdict(list)
    for word in group:
        if word.label == CORRECT:
            by_source[word.label_source].append(word)
    return {
        source: {
            "correct": len(words),
            "flagged": sum(1 for word in words if _gated(word, tau)),
            "rate": sum(1 for word in words if _gated(word, tau)) / len(words),
        }
        for source, words in sorted(by_source.items())
    }


def _weighted_false_flags(
    group: Sequence[DialWord], tau: float, exposure: Mapping[str, int] | None
) -> dict[str, dict]:
    """Per label source, the HT-weighted false flags and, only if declared, the estimate per page.

    A label's ``weight`` is how many words of the population it stands for, so the sum over the
    flagged correct words estimates the false flags among that population. The estimate needs the
    sampling design's page exposure, which no sampled word can supply: ``exposure[source]`` is the
    pages the population was sampled over. Without it ``exposure_pages`` and
    ``false_flags_per_page`` are null -- the weighted totals stay, but no population rate is
    inferred from which sampled words happened to be labelled.
    """
    by_source: dict[str, list[DialWord]] = defaultdict(list)
    for word in group:
        if word.label in VERDICTS:
            by_source[word.label_source].append(word)
    declared = exposure or {}
    out = {}
    for source, labeled in sorted(by_source.items()):
        correct = [word for word in labeled if word.label == CORRECT]
        flagged = math.fsum(word.weight for word in correct if _gated(word, tau))
        pages = declared.get(source)
        out[source] = {
            "correct_weight": math.fsum(word.weight for word in correct),
            "flagged_weight": flagged,
            "exposure_pages": pages,
            "false_flags_per_page": flagged / pages if pages else None,
        }
    return out


def _checked_exposure(
    exposure: Mapping[str, int] | None, sources: Iterable[str]
) -> dict[str, int] | None:
    """The declared per-source exposure, refused unless it is counts of real label sources.

    A count must be a positive integer; a key no sampled label uses is refused rather than
    silently ignored, because a misspelled source would otherwise read as "no declaration" and
    the typo would hide the missing population denominator.
    """
    if exposure is None:
        return None
    if not isinstance(exposure, Mapping):
        raise ValueError(f"exposure must map each label source to its page count, got {exposure!r}")
    known = set(sources)
    for source, pages in exposure.items():
        if isinstance(pages, bool) or not isinstance(pages, int) or pages <= 0:
            raise ValueError(
                f"{source!r}: exposure_pages must be a positive integer, got {pages!r}")
    if unknown := sorted(set(exposure) - known):
        raise ValueError(
            f"exposure names {unknown}, which no labelled word uses; a misspelled source would "
            f"hide its population denominator (label sources here: {sorted(known)})"
        )
    return dict(exposure)


def sweep_rows(
    words: Iterable[DialWord], taus: Iterable[float], *,
    exposure: Mapping[str, int] | None = None,
) -> list[dict]:
    """One row per model, scoring, fold set, population and τ; sorted, order-independent.

    Every word is reported in the ``frame`` population (the whole fresh.look frame, the
    readout's headline); when any word is ``gating``, the gating words alone are reported
    beside it in the ``gating`` population, with their own pages and their own baseline.
    ``kept_share`` is a row's flags over its own group's flags at τ = −∞ (``None`` when the
    harness flags nothing there): the share of flags the dial keeps.

    ``exposure`` maps a label source to the pages its sampling population covers
    (:func:`training.confidence_dial_run.run` reads it from the manifest). A source without a
    declared count gets weighted totals but no population false-flags-per-page estimate.
    """
    groups: dict[tuple[str, str, str], list[DialWord]] = defaultdict(list)
    sources: set[str] = set()
    for word in words:
        measured_margin(word.item, word.word, word.margin)
        if word.label not in (NO_LABEL, *VERDICTS):
            raise ValueError(
                f"{word.item!r} word {word.word}: {word.label!r} is not a verdict; "
                f"expected {NO_LABEL!r} or one of {VERDICTS}"
            )
        if word.label in VERDICTS:
            sources.add(word.label_source)
        groups[(word.model, word.scoring, word.fold)].append(word)
    declared = _checked_exposure(exposure, sources)
    taus = list(taus)
    rows = []
    for (model, scoring, fold), group in sorted(groups.items()):
        populations = [(POPULATION_FRAME, group)]
        gating = [word for word in group if word.gating]
        if gating:
            populations.append((POPULATION_GATING, gating))
        for population, members in populations:
            pages = len({word.page for word in members})
            baseline = sum(1 for word in members if _gated(word, -math.inf))
            for tau in taus:
                flags = sum(1 for word in members if _gated(word, tau))
                rows.append({
                    "model": model,
                    "scoring": scoring,
                    "fold": fold,
                    "population": population,
                    "tau": tau,
                    "flags": flags,
                    "pages": pages,
                    "flags_per_page": flags / pages if pages else 0.0,
                    "kept_share": flags / baseline if baseline else None,
                    "catches": _catches(members, tau),
                    "false_flags": _false_flags(members, tau),
                    "false_flags_weighted": _weighted_false_flags(members, tau, declared),
                })
    rows.sort(key=lambda row: (row["model"], row["scoring"], row["fold"],
                               POPULATION_ORDER.index(row["population"]), row["tau"]))
    return rows


def sweep_report(
    words: Iterable[DialWord], taus: Sequence[float], *, model: str, commit: str,
    producer: Mapping | None = None, audio: Mapping[str, str] | None = None,
    exposure: Mapping[str, int] | None = None, frame: Mapping | None = None,
) -> dict:
    """The report of one model at one Muraja commit, guarded by :func:`training.lineage.require_clean`.

    ``-inf`` is the harness baseline and is written as JSON ``null`` (no floor); a NaN or
    ``+inf`` τ is refused, because no gate means either. ``producer`` is the record the
    manifest's weights and decode protocol were measured under (``confidence_dial_run``); it
    and ``audio`` (item key → the audio's SHA-256) are persisted with the report so the
    numbers stay bound to the thing that produced them. ``frame`` is the fresh-look carve's
    :meth:`training.confidence_dial_fresh.Frame.summary`, kept beside the rows so the page
    says which look rows the populations came from and why the others were skipped.
    ``exposure`` is the sampling population's declared page count per label source; only a
    source it names gets a population false-flags-per-page estimate, and it must name real
    label sources.
    """
    require_baseline_model(model)
    taus = list(taus)
    if any(math.isnan(tau) or tau == math.inf for tau in taus):
        raise ValueError(
            f"τ must be a number or -inf (the harness baseline), got {taus}"
        )
    if commit == mp.MURAJA_COMMIT:
        raise ValueError(
            f"the sweep grades new work at {mp.CURRENT_COMMIT}, not the frozen pin "
            f"{mp.MURAJA_COMMIT[:7]}"
        )
    rows = sweep_rows(words, taus, exposure=exposure)
    for row in rows:
        if row["tau"] == -math.inf:
            row["tau"] = None
    report = {
        "muraja_commit": commit,
        "model": model,
        "taus": [None if tau == -math.inf else tau for tau in taus],
        "rows": rows,
    }
    if producer is not None:
        report["producer"] = dict(producer)
    if audio is not None:
        report["audio_sha256"] = dict(sorted(audio.items()))
    if frame is not None:
        report["frame"] = dict(frame)
    lineage.require_clean(report)
    return report


def write_report(report: Mapping, path: Path) -> Path:
    """Write ``report`` as deterministic, sorted JSON; returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path


def _catches_cell(catches: Mapping[str, Mapping]) -> str:
    if not catches:
        return "—"
    return "; ".join(
        f"{source} {entry['caught']}/{entry['mistakes']} "
        f"({entry['caught_weight']:g}/{entry['mistake_weight']:g})"
        for source, entry in catches.items()
    )


def _false_cell(false_flags: Mapping[str, Mapping], weighted: Mapping[str, Mapping]) -> str:
    if not false_flags:
        return "—"
    cells = []
    for source, entry in false_flags.items():
        estimate = weighted[source]
        pages = estimate["exposure_pages"]
        rate = ("est. unavailable (no declared exposure)" if pages is None else
                f"est. {estimate['false_flags_per_page']:.3f}/page over {pages} pages")
        cells.append(f"{source} {entry['flagged']}/{entry['correct']} ({rate})")
    return "; ".join(cells)


def _identity_cell(identity: Mapping) -> str:
    """The weights identity: a checkpoint's SHA-256 or a hub model's revision."""
    if digest := identity.get("checkpoint_sha256"):
        return f"checkpoint {digest}"
    if revision := identity.get("hub_revision"):
        return f"hub revision {revision}"
    return "no weights identity"


def _tau_cell(tau: float | None) -> str:
    """None is the harness baseline (JSON null): no floor, so the table is the harness's own."""
    return "−∞" if tau is None else f"{tau:g}"


def _kept_cell(kept_share: float | None) -> str:
    return "—" if kept_share is None else f"{kept_share:.3f}"


def _population_line(frame: Mapping) -> str:
    reasons = ", ".join(f"{reason} {count}" for reason, count in frame["skipped"].items())
    return (f"Population: the panel's frame — {frame['items']} items of {frame['look_rows']} "
            f"fresh.look rows, {frame['gating_items']} gating. "
            f"Skipped: {reasons or 'none'}.")


def _fold_table(report: Mapping) -> list[str]:
    """The fold test at τ = −∞: every scoring and fold set, strict first, frame first."""
    at_floor = [row for row in report["rows"] if row["tau"] is None]
    lines = ["| scoring | population | fold | flags | pages | flags/page |",
             "|---|---|---|---|---|---|"]
    for scoring in sorted({row["scoring"] for row in at_floor},
                          key=lambda name: (name != HEADLINE_SCORING, name)):
        for population in POPULATION_ORDER:
            for fold in FOLD_LABELS:
                row = next((row for row in at_floor
                            if (row["scoring"], row["population"], row["fold"])
                            == (scoring, population, fold)), None)
                if row is not None:
                    lines.append(f"| {scoring} | {population} | {fold} | {row['flags']} "
                                 f"| {row['pages']} | {row['flags_per_page']:.3f} |")
    return lines


def render_markdown(report: Mapping) -> str:
    """The phase-1 readout page: flags per page, the fold test, strict first, frame first.

    Phase 1 measures flags only: no fresh.look word carries a verdict yet, so catches are
    marked "not yet measured" rather than written as zeros, and a flag is a flag -- an upper
    bound on false flags -- until the panel's verdicts land (#340, #343).
    """
    model, commit = report["model"], report["muraja_commit"]
    lines = [
        f"# Confidence dial τ sweep — {model}",
        "",
        f"Graded through the Muraja harness at `{commit}`. A flag is a harness flag the dial "
        "keeps (`m > τ`), so the dial only removes flags; τ = −∞ (the first row) is exactly "
        "the harness.",
        "The dial's headline number is **flags per page (an upper bound on false flags)**: a "
        "fresh.look flag is not known to be false until the panel's verdicts land.",
        "Catches: not yet measured (phase 2: needs the #340 verdicts and the #343 planted run).",
        "Catches and false flags are reported per label source, never pooled. A source's "
        "`est.` false flags/page is its HT-weighted false-flag total over its exposure pages.",
        "",
    ]
    if producer := report.get("producer"):
        lines += [f"Produced by `{producer['model_ref']}` "
                  f"(`{_identity_cell(producer['identity'])}`).", ""]
    lines += [
        "FYI for the owner: v1.0.28 already grades madd length the same way, so the madd "
        "collapse group's expected change is about zero; it is measured, not assumed.",
        "",
    ]
    if frame := report.get("frame"):
        lines += [
            _population_line(frame),
            "The headline population is the whole frame; the gating subset follows as a "
            "secondary row, with its own pages and its own baseline. `kept share` is a row's "
            "flags over its flags at τ = −∞.",
            "",
        ]
    lines += [
        "## Fold test",
        "",
        "The fold sets at τ = −∞ (the harness alone): the folds are a grading change "
        "separate from the dial, so this is where the fold test leads.",
        "",
        *_fold_table(report),
        "",
    ]
    scorings = sorted(
        {row["scoring"] for row in report["rows"]},
        key=lambda name: (name != HEADLINE_SCORING, name),
    )
    for index, scoring in enumerate(scorings):
        heading = "headline" if scoring == HEADLINE_SCORING else "secondary"
        lines += [f"## {scoring} ({heading})", ""]
        lines += ["| τ | population | fold | flags | pages | flags/page | kept share | catches "
                  "| false flags |",
                  "|---|---|---|---|---|---|---|---|---|"]
        rows = [row for row in report["rows"] if row["scoring"] == scoring]
        rows.sort(key=lambda row: (FOLD_LABELS.index(row["fold"])
                                   if row["fold"] in FOLD_LABELS else len(FOLD_LABELS),
                                   POPULATION_ORDER.index(row["population"]),
                                   -math.inf if row["tau"] is None else row["tau"]))
        lines += [
            f"| {_tau_cell(row['tau'])} | {row['population']} | {row['fold']} | {row['flags']} "
            f"| {row['pages']} | {row['flags_per_page']:.3f} | {_kept_cell(row['kept_share'])} "
            f"| {_catches_cell(row['catches'])} "
            f"| {_false_cell(row['false_flags'], row['false_flags_weighted'])} |"
            for row in rows
        ]
        if index < len(scorings) - 1:
            lines.append("")
    return "\n".join(lines) + "\n"


def _margins(entry: Mapping) -> dict[int, float]:
    return {
        int(word): measured_margin(str(entry.get("key")), int(word), float(margin))
        for word, margin in entry["margins"].items()
    }


def manifest_items(manifest: Mapping) -> list[DialItem]:
    """The dial items a slice manifest describes (the format ``confidence_dial_run`` documents).

    Raises ``ValueError`` for a label on a word with no margin (such a label would never be
    counted, and a manifest typo would then read as a clean result), a word labelled twice (its
    verdicts would fight for one slot), and a NaN or infinite margin (it cannot be gated).
    """
    items = []
    for entry in manifest["items"]:
        margins = _margins(entry)
        labels = tuple(WordLabel(**label) for label in entry.get("labels", ()))
        unmeasured = sorted({label.word for label in labels} - set(margins))
        if unmeasured:
            raise ValueError(
                f"{entry.get('key')!r} labels words {unmeasured} that have no margin; "
                "every labelled word needs an entry in margins"
            )
        item = DialItem(
            key=str(entry["key"]),
            surah=int(entry["surah"]),
            ayah=int(entry["ayah"]),
            start_word=int(entry["start_word"]),
            checks=tuple(entry["checks"]),
            margins=margins,
            labels=labels,
            gating=bool(entry.get("gating", False)),
        )
        labels_by_word(item)
        items.append(item)
    return items
