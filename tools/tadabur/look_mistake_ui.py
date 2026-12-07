"""The look-mistake blind page (#380): the S5 listening UI with the look-mistake vocabulary.

:mod:`tadabur.followalong_audit.s5_ui` is parametrised, not copied: this module is its
look-mistake entry, serving the same blind word question with ``unclear`` in place of ``not
sure`` and no sub-reasons. The page is told one drawn word at a time (ADR-0007), its ayah with
the word highlighted, and the answer already given — never its stratum, weight or either model's
grade.

The audio is the item's snip, or the whole clip, as WAVs named ``<audio_sha256>.wav`` (the
``look.jsonl`` file digest) and verified against a digest manifest before the server starts.

Usage, from ``tools/`` on cuda-dev (``scripts/issue-380-look-mistake.sh`` stages it)::

  python -m tadabur.look_mistake_ui --wav-dir runs/wav --wav-manifest runs/audio_manifest.jsonl.gz \\
      --verdicts runs/verdicts.jsonl --port 8000 --host 0.0.0.0
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

from tadabur.audit_http import serve
from tadabur.followalong_audit import s5_ui, s5_score
from tadabur.followalong_audit.s5_score import Vocabulary
from tadabur.followalong_audit.s5_ui import SessionState
from tadabur.look_mistake_frame import DIR
from tadabur.waqf_segments import uthmani_words

#: The word question for a real recitation: ``unclear`` is S5's "not sure".
VERDICTS = ("correct", "mistake", "unclear", "different text")
#: What a mistake's kind may be, the same vocabulary S5's scorer reads.
MISTAKE_KINDS = s5_score.MISTAKE_KINDS
#: This page has no sub-reason and no unusable-audio verdict.
VOCABULARY = Vocabulary(VERDICTS, MISTAKE_KINDS)


class LookSessionState(SessionState):
    """The S5 session with the word question's carrier trimmed to the word itself.

    S5's word sample highlights its following space; the look page asks about one printed word,
    and an extra space in the highlight is not the word. The separator moves into ``after``, so
    ``before + carrier + after`` is still the whole ayah.
    """

    def _site(self, row) -> dict:
        site = super()._site(row)
        carrier = site["carrier"]
        tight = carrier.rstrip()
        site["carrier"] = tight
        site["after"] = carrier[len(tight):] + site["after"]
        return site


def load_session(*, worklist: Path, snips: Path, order: Path, wav_dir: Path,
                 wav_manifest: Path, verdicts: Path,
                 uthmani_words: Callable[[str], list[str]]) -> SessionState:
    """The draw's served words, their verified WAVs, their snips and the answers already given."""
    return LookSessionState.load(
        worklist=worklist, snips=snips, orders={"look": order}, sittings=("look",),
        wav_dir=wav_dir, wav_manifest=wav_manifest, verdicts=verdicts,
        uthmani_words=uthmani_words, vocabulary=VOCABULARY)


class Handler(s5_ui.Handler):
    """The S5 routes, the same page, the look-mistake title."""

    title = "Look mistake listening"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--worklist", type=Path, default=DIR / "worklist.jsonl",
                        help="The draw's blind worklist (default: the committed one).")
    parser.add_argument("--snips", type=Path, default=DIR / "snips.jsonl",
                        help="The draw's snip sidecar (default: the committed one).")
    parser.add_argument("--order", type=Path, default=DIR / "order.jsonl",
                        help="The served order (default: the committed one).")
    parser.add_argument("--wav-dir", type=Path, required=True,
                        help="The clips' WAVs, named <audio_sha256>.wav.")
    parser.add_argument("--wav-manifest", type=Path, required=True,
                        help="The digest manifest every WAV is verified against.")
    parser.add_argument("--verdicts", type=Path, required=True,
                        help="Where the answers are written, one row per id.")
    parser.add_argument("--port", type=int, default=8000, help="Port to serve on (default: 8000).")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Interface to bind (default: loopback; 0.0.0.0 for the LAN).")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    state = load_session(worklist=args.worklist, snips=args.snips, order=args.order,
                         wav_dir=args.wav_dir, wav_manifest=args.wav_manifest,
                         verdicts=args.verdicts, uthmani_words=uthmani_words)
    progress = state.payload()["progress"]
    httpd = serve(Handler, state, args.port, args.host)
    print(f"Look mistake listening: {progress['answered']} of {progress['total']} answered; "
          f"http://{args.host}:{args.port}/  (Ctrl-C to stop)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
