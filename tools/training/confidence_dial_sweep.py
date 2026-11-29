"""The confidence dial's τ sweep (#338): where a dial flag still catches a labelled mistake.

A word's margin comes from :mod:`training.confidence_dial`; this module turns margins and the
Muraja harness's own flags into the table the readout reports. A word is flagged by the dial
only when the harness flags it **and** its margin exceeds τ, so the dial can only remove flags
the app would show. Margins can be negative -- the reference likelihood sums over alignments,
which can exceed the single best free path -- so τ = 0 is a real cut, not the harness baseline.
An unbounded τ (`-inf` in memory, written as JSON ``null``: "no floor") is exactly the harness's
own flag count.

The report has one row per model, scoring, FT fold set and τ:

* ``flags`` -- gated flags, over the ``pages`` the group read (``flags_per_page``);
* ``catches`` -- per **label source**, never pooled: the labelled mistakes the gated flags
  reach, and their weights. A label source is a panel verdict (weighted by its HT weight), a
  planted mistake, a hard case, or ``none``; #345 chooses the headline source.
* ``false_flags`` -- per **label source**, the words a verdict calls correct that a gated flag
  shows anyway. Exact for the labelled words; unlabelled words are not counted as anything.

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
NO_LABEL = "none"
NO_SOURCE = "none"
#: The scoring names the tables lead with.
HEADLINE_SCORING = mp.STRICT.name
SECONDARY_SCORING = mp.SHIPPED_DEFAULT.name


def require_baseline_model(model: str) -> str:
    """``model`` if it is one of :data:`BASELINE_MODELS`; ``ValueError`` otherwise."""
    if model not in BASELINE_MODELS:
        raise ValueError(f"the confidence dial measures only {BASELINE_MODELS}, not {model!r}")
    return model


@dataclass(frozen=True)
class WordLabel:
    """One word's label: its verdict, the source that gives it, and the panel's weight."""

    word: int
    label: str
    source: str = NO_SOURCE
    weight: float = 1.0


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
        labels = {label.word: label for label in item.labels}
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


def sweep_rows(words: Iterable[DialWord], taus: Iterable[float]) -> list[dict]:
    """One row per model, scoring, fold set and τ; sorted, independent of the words' order."""
    groups: dict[tuple[str, str, str], list[DialWord]] = defaultdict(list)
    for word in words:
        groups[(word.model, word.scoring, word.fold)].append(word)
    rows = []
    for (model, scoring, fold), group in sorted(groups.items()):
        pages = len({word.page for word in group})
        for tau in taus:
            flags = sum(1 for word in group if _gated(word, tau))
            rows.append({
                "model": model,
                "scoring": scoring,
                "fold": fold,
                "tau": tau,
                "flags": flags,
                "pages": pages,
                "flags_per_page": flags / pages if pages else 0.0,
                "catches": _catches(group, tau),
                "false_flags": _false_flags(group, tau),
            })
    rows.sort(key=lambda row: (row["model"], row["scoring"], row["fold"], row["tau"]))
    return rows


def sweep_report(
    words: Iterable[DialWord], taus: Sequence[float], *, model: str, commit: str
) -> dict:
    """The report of one model at one Muraja commit, guarded by :func:`training.lineage.require_clean`.

    ``-inf`` is the harness baseline and is written as JSON ``null`` (no floor); a NaN or
    ``+inf`` τ is refused, because no gate means either.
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
    rows = sweep_rows(words, taus)
    for row in rows:
        if row["tau"] == -math.inf:
            row["tau"] = None
    report = {
        "muraja_commit": commit,
        "model": model,
        "taus": [None if tau == -math.inf else tau for tau in taus],
        "rows": rows,
    }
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


def _false_cell(false_flags: Mapping[str, Mapping]) -> str:
    if not false_flags:
        return "—"
    return "; ".join(
        f"{source} {entry['flagged']}/{entry['correct']}"
        for source, entry in false_flags.items()
    )


def _tau_cell(tau: float | None) -> str:
    """None is the harness baseline (JSON null): no floor, so the table is the harness's own."""
    return "−∞" if tau is None else f"{tau:g}"


def render_markdown(report: Mapping) -> str:
    """The τ tables as the readout page, strict first, with the madd-length note."""
    model, commit = report["model"], report["muraja_commit"]
    lines = [
        f"# Confidence dial τ sweep — {model}",
        "",
        f"Graded through the Muraja harness at `{commit}`. A flag is a harness flag the dial "
        "keeps (`m > τ`), so the dial only removes flags; τ = −∞ (the first row) is exactly "
        "the harness.",
        "Catches and false flags are reported per label source, never pooled.",
        "",
        "FYI for the owner: v1.0.28 already grades madd length the same way, so the madd "
        "collapse group's expected change is about zero; it is measured, not assumed.",
        "",
    ]
    scorings = sorted(
        {row["scoring"] for row in report["rows"]},
        key=lambda name: (name != HEADLINE_SCORING, name),
    )
    for index, scoring in enumerate(scorings):
        heading = "headline" if scoring == HEADLINE_SCORING else "secondary"
        lines += [f"## {scoring} ({heading})", ""]
        lines += ["| τ | fold | flags | pages | flags/page | catches | false flags |",
                  "|---|---|---|---|---|---|---|"]
        rows = [row for row in report["rows"] if row["scoring"] == scoring]
        rows.sort(key=lambda row: (FOLD_LABELS.index(row["fold"])
                                   if row["fold"] in FOLD_LABELS else len(FOLD_LABELS),
                                   -math.inf if row["tau"] is None else row["tau"]))
        lines += [
            f"| {_tau_cell(row['tau'])} | {row['fold']} | {row['flags']} | {row['pages']} "
            f"| {row['flags_per_page']:.3f} | {_catches_cell(row['catches'])} "
            f"| {_false_cell(row['false_flags'])} |"
            for row in rows
        ]
        if index < len(scorings) - 1:
            lines.append("")
    return "\n".join(lines) + "\n"


def _margins(raw: Mapping) -> dict[int, float]:
    return {int(word): float(margin) for word, margin in raw.items()}


def manifest_items(manifest: Mapping) -> list[DialItem]:
    """The dial items a slice manifest describes (the format ``confidence_dial_run`` documents).

    Raises ``ValueError`` for a label on a word with no margin: such a label would never be
    counted, and a manifest typo would then read as a clean result.
    """
    items = []
    for entry in manifest["items"]:
        margins = _margins(entry["margins"])
        labels = tuple(WordLabel(**label) for label in entry.get("labels", ()))
        unmeasured = sorted({label.word for label in labels} - set(margins))
        if unmeasured:
            raise ValueError(
                f"{entry.get('key')!r} labels words {unmeasured} that have no margin; "
                "every labelled word needs an entry in margins"
            )
        items.append(DialItem(
            key=str(entry["key"]),
            surah=int(entry["surah"]),
            ayah=int(entry["ayah"]),
            start_word=int(entry["start_word"]),
            checks=tuple(entry["checks"]),
            margins=margins,
            labels=labels,
        ))
    return items
