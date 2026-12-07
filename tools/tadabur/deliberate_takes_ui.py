"""The deliberate-takes capture page (#341), served on loopback for the owner's sitting.

The page is one take at a time, in :func:`tadabur.deliberate_sites.worklist` order: it shows
the phrase with the site's word highlighted and the intent — recite it correctly, or drop the
vowel — records, replays, and asks keep or redo. The browser holds the take until the choice,
so the server sees the bytes once, with ``kept`` already decided; the order the take was
recorded in comes from the schedule, never from the client.

The microphone needs a secure context, so the page is served at ``127.0.0.1``: a LAN
``http://`` address leaves ``navigator.mediaDevices`` undefined on the iPhone. To record from
another device, SSH-forward the port (``ssh -L 8765:127.0.0.1:8765 host``) rather than binding
a routable address.

The page encodes 16 kHz mono RIFF itself (``soundfile`` cannot read ``MediaRecorder``'s
WebM/Opus and there is no ffmpeg here), and :class:`tadabur.deliberate_takes.TakeStore`
refuses anything the pipeline could not decode before it writes a byte. Audio goes to
``--out-dir`` outside the repository — the store refuses one inside it — and the owner rsyncs
it to the NAS after the sitting.

Usage::

    python -m tadabur.deliberate_takes_ui [--sites <jsonl>] [--out-dir <dir>] [--port 8765]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from .audit_http import AuditHandler, serve
from .deliberate_sites import SITE_DIR, WorkItem, read_sites, worklist
from .deliberate_takes import DEFAULT_OUT_DIR, TakeStore, kept_rows

_PAGE_PATH = Path(__file__).parent / "deliberate_takes_ui_page.html"

#: The committed site list the page serves by default.
SITES_PATH = SITE_DIR / "sites.jsonl"


def entry(item: WorkItem) -> dict[str, object]:
    """One take as the page needs it: what to say, which word, and its schedule slot."""
    site = item.site
    return {
        "site_id": site.site_id,
        "stratum": site.stratum,
        "intent": item.intent,
        "order": item.order,
        "words": list(site.words),
        "word_index": site.word_index - site.window_start,
        "site_word": site.site_word,
        "site_index": site.site_index,
        "site_char": site.site_char,
    }


@dataclass
class DeliberateSession:
    """Server state: the scheduled takes and the store the owner's choices land in."""

    items: list[WorkItem]
    store: TakeStore

    def __post_init__(self) -> None:
        self._by_key = {(item.site.site_id, item.intent): item for item in self.items}

    def _kept(self) -> set[tuple[str, str]]:
        return {(row["site_id"], row["intent"]) for row in kept_rows(self.store.rows())}

    def _progress(self, kept: set[tuple[str, str]]) -> dict[str, int]:
        return {"takes": len(self.items),
                "kept": sum((item.site.site_id, item.intent) in kept for item in self.items)}

    def state(self) -> dict[str, object]:
        """The scheduled takes with their done flags, and how many are kept."""
        kept = self._kept()
        return {
            "worklist": [{**entry(item),
                          "done": (item.site.site_id, item.intent) in kept}
                         for item in self.items],
            "progress": self._progress(kept),
        }

    def save_take(self, site_id: str, intent: str, data: bytes, device: str,
                  kept: bool) -> dict[str, object]:
        """Store one take the owner decided on, returning its row and refreshed progress.

        A take outside the worklist is a :class:`KeyError` — a stray request must not add a
        row the sitting never asked for — and bad audio or an empty device is the store's
        :class:`ValueError`.
        """
        item = self._by_key.get((site_id, intent))
        if item is None:
            raise KeyError(f"no scheduled take {site_id!r} {intent!r}")
        row = self.store.save_take(site_id, intent, item.order, device, data, kept)
        return {"row": row, "progress": self._progress(self._kept())}


class DeliberateHandler(AuditHandler):
    """Routes ``/`` (page), ``/api/state``, ``/api/take/<site>/<intent>`` and ``/record.js``."""

    state: DeliberateSession  # bound onto the subclass by serve()

    def do_GET(self) -> None:
        path = unquote(urlparse(self.path).path)
        if path == "/":
            self.send_bytes(_PAGE_PATH.read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/state":
            self.send_json(self.state.state())
        elif self.serve_static(path):
            pass
        else:
            self.send_json({"error": "not found"}, status=404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        parts = unquote(parsed.path).strip("/").split("/")
        if parts[:2] != ["api", "take"] or len(parts) != 4:
            self.send_json({"error": "not found"}, status=404)
            return
        query = parse_qs(parsed.query)
        device = (query.get("device") or [""])[0]
        choice = (query.get("kept") or [""])[0]
        if choice not in ("true", "false"):
            self.send_json({"error": "kept must be exactly 'true' or 'false'"}, status=400)
            return
        kept = choice == "true"
        length = int(self.headers.get("Content-Length", 0))
        data = self.rfile.read(length) if length else b""
        try:
            self.send_json(self.state.save_take(parts[2], parts[3], data, device, kept))
        except KeyError as exc:
            # KeyError's str() is a repr; the page shows this text to the owner verbatim.
            self.send_json({"error": exc.args[0]}, status=400)
        except ValueError as exc:
            self.send_json({"error": str(exc)}, status=400)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sites", type=Path, default=SITES_PATH,
                        help="The committed site list (JSONL).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="Where the takes are written; must be outside the repository "
                             f"(default: {DEFAULT_OUT_DIR}).")
    parser.add_argument("--port", type=int, default=8765, help="Port to serve on (default: 8765).")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Interface to bind. Keep the default: the browser microphone "
                             "needs a secure context, so a LAN address cannot record. "
                             "SSH-forward the port instead.")
    args = parser.parse_args(argv)
    try:
        store = TakeStore(args.out_dir)
    except ValueError as exc:
        parser.error(str(exc))
    session = DeliberateSession(worklist(read_sites(args.sites)), store)
    progress = session.state()["progress"]
    httpd = serve(DeliberateHandler, session, args.port, args.host)
    print(f"{progress['takes']} takes scheduled, {progress['kept']} kept; "
          f"audio in {store.out_dir}.")
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print("WARNING: the microphone only works in a secure context (https, localhost or "
              "127.0.0.1). On a non-loopback address the browser will report no microphone.")
    print(f"Capture page on http://{args.host}:{args.port}  (Ctrl-C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
