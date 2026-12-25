"""X2's text-prior artifact (#348): the ambiguous skeletons and the context prior.

The clean-tlog pre-registration's X2 ceiling reads the strongest text-only prior from the
``tlog.training.v2`` references. Those references are not stored in the row set: each row
carries only its audio key and, when it has one, its ayah label. This module rebuilds the
prior from the verified rows and commits it as a deterministic, model-free artifact bound to
the frozen exposure stub's ``rows_sha256``.

Every labelled row contributes one whole-ayah segment; an unlabelled row contributes
nothing. An ayah the phonetizer refuses is listed in ``unphraseable_ayat`` and adds nothing.
Each ayah's vowel-bearing word sites are counted once per row that names the ayah, which is
exactly :func:`training.minimal_pairs.text_prior` over one segment per labelled row.

The committed artifact (``tools/training/x2/text_prior.json.gz``) stores the ambiguous
skeletons and, for those skeletons only, the unigram and (prev, skeleton, next) context
counters, so its reader needs no phonetizer, no audio and no model.

Usage (from ``tools/``)::

    python -m training.x2_text_prior build
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from tadabur import tlog_pool
from tadabur.truth_panel import UnphraseableRow
from training.minimal_pairs import TextPriors, reference_sites

PathType = str | Path

ARTIFACT_PATH = Path(__file__).parent / "x2" / "text_prior.json.gz"


def whole_ayah_reference(label: str) -> tuple[str, list[int]]:
    """The realized whole-ayah reference of ``"surah:ayah"`` and its word offsets.

    The one source the truth panel uses (:func:`tadabur.truth_panel.reference_from_ident`),
    so an ayah's training reference and a look item's window agree on the phonetizer's text.
    """
    from tadabur.truth_panel import reference_from_ident
    from tadabur.waqf_segments import uthmani_words

    words = uthmani_words(label)
    reference, offsets, _tanween = reference_from_ident({
        "assigned_label": label,
        "word_from": 1,
        "word_to": len(words),
        "straddles": False,
    })
    return reference, offsets


def _counts_json(counter: Counter) -> list[list]:
    return [[vowel, int(count)] for vowel, count in sorted(counter.items())]


def _counter_json(pairs: Sequence[Sequence]) -> Counter:
    return Counter({vowel: int(count) for vowel, count in pairs})


def _prior(
    ayah_rows: Mapping[str, int],
    reference_of_ayah: Callable[[str], tuple[str, list[int]]],
) -> tuple[dict[str, Counter], dict[tuple[str, str, str], Counter], list[str]]:
    """The prior over one segment per labelled row, grouped by ayah for the phonetizer cache."""
    unigram: dict[str, Counter] = defaultdict(Counter)
    context: dict[tuple[str, str, str], Counter] = defaultdict(Counter)
    unphraseable: list[str] = []
    for label in sorted(ayah_rows):
        try:
            reference, offsets = reference_of_ayah(label)
        except UnphraseableRow:
            unphraseable.append(label)
            continue
        weight = ayah_rows[label]
        for _, _, site in reference_sites(reference, offsets):
            unigram[site.skeleton][site.reference_vowels] += weight
            context[site.context_key][site.reference_vowels] += weight
    return dict(unigram), dict(context), unphraseable


def build(
    rows: Sequence[Mapping],
    use,
    reference_of_ayah: Callable[[str], tuple[str, list[int]]],
) -> dict:
    """Build the artifact from ``rows``, refusing any set that is not the frozen stub's."""
    if len(rows) != use.count:
        raise ValueError(
            f"the rows number {len(rows)}, not the stub's count {use.count}"
        )
    digest = tlog_pool.rows_digest(rows)
    if digest != use.rows_sha256:
        raise ValueError(
            f"the rows' rows_sha256 is {digest}, not the stub's {use.rows_sha256}"
        )

    ayah_rows: Counter = Counter()
    unlabelled = 0
    for row in rows:
        label = row.get("filename_label")
        if label is None:
            unlabelled += 1
        else:
            ayah_rows[label] += 1
    labelled = len(rows) - unlabelled

    unigram, context, unphraseable = _prior(ayah_rows, reference_of_ayah)
    ambiguous = sorted(sk for sk, counts in unigram.items() if len(counts) > 1)
    ambiguous_set = set(ambiguous)
    return {
        "rows_sha256": use.rows_sha256,
        "rows": len(rows),
        "labelled_rows": labelled,
        "unlabelled_rows": unlabelled,
        "unphraseable_ayat": sorted(unphraseable),
        "ambiguous_skeletons": ambiguous,
        "unigram": [[sk, _counts_json(unigram[sk])] for sk in ambiguous],
        "context": [
            [[prev, sk, nxt], _counts_json(counts)]
            for (prev, sk, nxt), counts in sorted(context.items())
            if sk in ambiguous_set
        ],
    }


def priors(artifact: Mapping) -> TextPriors:
    """The artifact's :class:`~training.minimal_pairs.TextPriors`."""
    unigram = {
        sk: _counter_json(pairs) for sk, pairs in artifact["unigram"]
    }
    context = {
        tuple(key): _counter_json(pairs) for key, pairs in artifact["context"]
    }
    return TextPriors(unigram=unigram, context=context)


def write_artifact(artifact: Mapping, path: PathType) -> Path:
    """Write ``artifact`` as deterministic bytes, returning the path.

    Sorted keys, UTF-8 Arabic, gzip ``mtime=0`` with no file name and the canonical OS byte,
    so equal artifacts are equal bytes whatever they are called.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(artifact, ensure_ascii=False, sort_keys=True, allow_nan=False)
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0, compresslevel=9) as out:
        out.write(payload.encode("utf-8"))
    path.write_bytes(buffer.getvalue())
    return path


def read_artifact(path: PathType = ARTIFACT_PATH) -> dict:
    """An artifact as :func:`write_artifact` writes it (gzip), or as plain JSON."""
    path = Path(path)
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    return json.loads(data.decode("utf-8"))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=["build"], default="build",
                        help="build the artifact from the verified tlog.training.v2 rows")
    parser.add_argument("--out", type=Path, default=ARTIFACT_PATH,
                        help="where to write the artifact (default: the committed path)")
    args = parser.parse_args(argv)

    from tadabur import tlog_fresh

    rows = tlog_fresh.load_training_v2_rows()
    use = tlog_fresh.training_v2_use()
    artifact = build(rows, use, whole_ayah_reference)
    path = write_artifact(artifact, args.out)
    print(
        f"x2 text prior -> {path} ({artifact['rows']} rows, "
        f"{artifact['labelled_rows']} labelled, "
        f"{len(artifact['ambiguous_skeletons'])} ambiguous skeletons, "
        f"{len(artifact['unphraseable_ayat'])} unphraseable ayat)",
        flush=True,
    )


if __name__ == "__main__":
    main()
