"""The look-mistake blind page (#380): the S5 listening UI with the look-mistake vocabulary.

Committed before ``tadabur/look_mistake_ui.py`` exists and **locked**: later turns may add tests
but never weaken or rewrite these. ``followalong_audit/s5_ui.py`` is parametrised, not copied
(its own tests stay green); this module is the look-mistake entry onto it.

The page asks one drawn word at a time, blind (ADR-0007): the word question and, for a mistake,
its kind. The audio is the item's snip, or the whole clip, WAVs named ``<audio_sha256>.wav``
(the ``look.jsonl`` file digest) and verified against a digest manifest before the server starts.

Contract this file pins (``tadabur.look_mistake_ui``)
-----------------------------------------------------
* ``VERDICTS == ("correct", "mistake", "unclear", "different text")``; ``MISTAKE_KINDS`` is
  ``s5_score.MISTAKE_KINDS``. There is no "unusable audio" and no sub-reason: ``unclear`` takes
  the place of S5's "not sure".
* ``load_session(*, worklist, snips, order, wav_dir, wav_manifest, verdicts, uthmani_words)``:
  the worklist (``catch_loss_worklist`` shape) served in the ``order`` file's order
  (``{"id", "position"}`` rows, each id once), the snips sidecar, the WAVs verified against the
  manifest (``{"audio_sha256", "wav_sha256", "samples"}`` gzip JSONL). The state it returns has
  S5's surface: ``payload()``, ``record(key, verdict, kinds, sub_reason, note, previous)`` and
  ``audio(key, whole)``. Its payload's ``vocabulary`` is ``{"verdicts": [...], "kinds": [...],
  "sub_reasons": []}``. A verdict row is exactly ``{"id", "verdict", "kinds", "sub_reason",
  "whole_played", "note"}`` with kinds non-empty exactly for a ``mistake`` and ``sub_reason``
  always ``None``; a verdict outside :data:`VERDICTS` (S5's "not sure", "unusable audio"), a
  sub-reason, or kinds on a non-mistake is ``ValueError`` and writes nothing.
* ``Handler``: the HTTP handler for ``tadabur.audit_http.serve``, with S5's routes.
* ``build_parser()``: ``--worklist --snips --order --wav-dir --wav-manifest --verdicts --port
  --host``.
"""

from __future__ import annotations

import gzip
import hashlib
import http.client
import io
import json
import threading
import wave
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest

from tadabur.audit_http import serve
from tadabur.followalong_audit import s5_score
from tadabur.look_mistake_ui import (
    MISTAKE_KINDS,
    VERDICTS,
    Handler,
    build_parser,
    load_session,
)
from tadabur.tashkeel_audit_ui import page_key
from tadabur.word_snips import ALIGNMENT, WHOLE_CLIP, Snip, write_snips

WORDS = ["ٱلْحَمْدُ", "لِلَّهِ", "رَبِّ", "ٱلْعَـٰلَمِينَ", "ٱلرَّحْمَـٰنِ"]
LABEL = "1:2"
CLIP_SAMPLES = 40_000
SNIP = (10_000, 22_000)
IDS = ["00000000000000a1", "00000000000000b2", "00000000000000c3"]


def uthmani(label: str) -> list[str]:
    assert label == LABEL
    return list(WORDS)


def samples(n: int) -> list[int]:
    return ((np.arange(CLIP_SAMPLES) * 7 + n) % 20_000).tolist()


def samples_of(wav: bytes) -> list[int]:
    with wave.open(io.BytesIO(wav), "rb") as handle:
        assert (handle.getnchannels(), handle.getsampwidth(), handle.getframerate()) == (
            1, 2, 16_000)
        return np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2").tolist()


class Draw:
    """Three drawn words, the third playing its whole clip; their WAVs, manifest and order."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.wavs = root / "wav"
        self.wavs.mkdir()
        self.rows = []
        manifest = []
        for n, ident in enumerate(IDS):
            digest = hashlib.sha256(f"look-clip{n}".encode()).hexdigest()
            path = self.wavs / f"{digest}.wav"
            with wave.open(str(path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(16_000)
                handle.writeframes(np.asarray(samples(n), dtype="<i2").tobytes())
            manifest.append({"audio_sha256": digest,
                             "wav_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                             "samples": CLIP_SAMPLES})
            self.rows.append({"id": ident, "split": "clean", "shard_file": f"clean-0000{n}-of-00411",
                              "row": n, "audio_filename": f"1_2_{100 + n}.flac",
                              "audio_sha256": digest, "start_sample": 0,
                              "end_sample": CLIP_SAMPLES, "surah_ayah": LABEL, "word_index": n,
                              "word": WORDS[n]})
        self.worklist = root / "worklist.jsonl"
        self.worklist.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                                         for r in self.rows), encoding="utf-8")
        self.snips = root / "snips.jsonl"
        write_snips([Snip(row["id"], row["audio_sha256"], *(
            (None, None) if n == 2 else SNIP), WHOLE_CLIP if n == 2 else ALIGNMENT)
            for n, row in enumerate(self.rows)], self.snips)
        self.order = root / "order.jsonl"
        self.order.write_text("".join(json.dumps({"id": ident, "position": place}) + "\n"
                                      for place, ident in enumerate(
                                          [IDS[2], IDS[0], IDS[1]], 1)), encoding="utf-8")
        self.manifest = root / "audio_manifest.jsonl.gz"
        with gzip.open(self.manifest, "wt", encoding="utf-8") as sink:
            sink.write("".join(json.dumps(line) + "\n" for line in manifest))
        self.verdicts = root / "verdicts.jsonl"

    def load(self):
        return load_session(worklist=self.worklist, snips=self.snips, order=self.order,
                            wav_dir=self.wavs, wav_manifest=self.manifest,
                            verdicts=self.verdicts, uthmani_words=uthmani)


@pytest.fixture
def draw(tmp_path) -> Draw:
    return Draw(tmp_path)


def answer(state, ident, verdict="mistake", kinds=("letter",), sub_reason=None, note="",
           previous=None):
    return state.record(page_key(ident), verdict, list(kinds), sub_reason, note, previous)


# --- the vocabulary ---------------------------------------------------------------------------
def test_the_verdicts_are_the_word_question_with_unclear_for_not_sure():
    assert VERDICTS == ("correct", "mistake", "unclear", "different text")
    assert MISTAKE_KINDS == s5_score.MISTAKE_KINDS
    assert "not sure" not in VERDICTS and "unusable audio" not in VERDICTS


def test_s5s_own_vocabulary_is_unchanged():
    assert s5_score.VERDICTS == ("correct", "mistake", "not sure", "different text",
                                 "unusable audio")


def test_the_page_is_told_the_vocabulary_and_no_sub_reasons(draw):
    assert draw.load().payload()["vocabulary"] == {
        "verdicts": list(VERDICTS), "kinds": list(MISTAKE_KINDS), "sub_reasons": []}


# --- serving ----------------------------------------------------------------------------------
def test_the_words_are_served_in_the_order_files_order(draw):
    sites = draw.load().payload()["sites"]
    assert [site["key"] for site in sites] == [page_key(ident) for ident in
                                               (IDS[2], IDS[0], IDS[1])]


def test_the_page_gets_the_ayah_split_around_the_highlighted_word_and_nothing_else(draw):
    payload = draw.load().payload()
    assert payload["progress"] == {"answered": 0, "total": 3}
    for site in payload["sites"]:
        assert set(site) == {"key", "surah_ayah", "before", "carrier", "after", "answer"}
        assert site["answer"] is None
    first = payload["sites"][1]            # IDS[0], the ayah's word 0
    assert (first["carrier"], first["surah_ayah"]) == (WORDS[0], LABEL)


# --- answers ----------------------------------------------------------------------------------
@pytest.mark.parametrize("verdict, kinds", [
    ("mistake", ["letter"]), ("mistake", ["haraka", "shaddah"]), ("correct", []),
    ("unclear", []), ("different text", []),
])
def test_an_answer_of_the_four_verdicts_is_stored_as_the_scorer_row(draw, verdict, kinds):
    state = draw.load()
    result = answer(state, IDS[0], verdict, kinds, note="n")
    assert result["answer"] == {"verdict": verdict, "kinds": kinds, "sub_reason": None,
                                "note": "n"}
    (row,) = [json.loads(line) for line in draw.verdicts.read_text(encoding="utf-8").splitlines()]
    assert set(row) == {"id", "verdict", "kinds", "sub_reason", "whole_played", "note"}
    assert (row["id"], row["verdict"], row["kinds"]) == (IDS[0], verdict, kinds)


@pytest.mark.parametrize("verdict, kinds, sub_reason", [
    ("not sure", [], None),
    ("unusable audio", [], None),
    ("unusable audio", [], "not_in_clip"),
    ("unclear", [], "not_in_clip"),
    ("mistake", [], None),
    ("correct", ["letter"], None),
    ("mistake", ["letter", "letter"], None),
    ("mistake", ["bogus"], None),
])
def test_an_answer_outside_the_look_mistake_schema_is_refused_and_writes_nothing(
        draw, verdict, kinds, sub_reason):
    state = draw.load()
    with pytest.raises(ValueError):
        answer(state, IDS[0], verdict, kinds, sub_reason)
    assert not draw.verdicts.exists()


def test_a_session_resumes_from_its_file(draw):
    answer(draw.load(), IDS[1], "unclear", [])
    state = draw.load()
    assert state.payload()["progress"] == {"answered": 1, "total": 3}
    site = next(s for s in state.payload()["sites"] if s["key"] == page_key(IDS[1]))
    assert site["answer"]["verdict"] == "unclear"


def test_a_re_answer_must_name_the_answer_the_page_saw(draw):
    state = draw.load()
    answer(state, IDS[0], "mistake", ["letter"])
    with pytest.raises(Exception, match="answer"):
        answer(state, IDS[0], "correct", [], previous=None)
    seen = {"verdict": "mistake", "kinds": ["letter"], "sub_reason": None, "note": ""}
    assert answer(state, IDS[0], "correct", [], previous=seen)["answer"]["verdict"] == "correct"


# --- audio ------------------------------------------------------------------------------------
def test_a_snip_plays_its_excerpt_and_the_whole_control_plays_the_clip(draw):
    state = draw.load()
    key = page_key(IDS[0])
    assert samples_of(state.audio(key, False)) == samples(0)[SNIP[0]:SNIP[1]]
    assert samples_of(state.audio(key, True)) == samples(0)


def test_a_whole_clip_snip_plays_whole_and_the_verdict_says_so(draw):
    state = draw.load()
    key = page_key(IDS[2])
    assert samples_of(state.audio(key, False)) == samples(2)
    answer(state, IDS[2], "correct", [])
    row = json.loads(draw.verdicts.read_text(encoding="utf-8").splitlines()[0])
    assert row["whole_played"] is True


def test_a_snip_verdict_records_the_whole_clip_only_once_it_has_played(draw):
    state = draw.load()
    answer(state, IDS[0], "correct", [])
    assert json.loads(draw.verdicts.read_text(encoding="utf-8"))["whole_played"] is False
    state.audio(page_key(IDS[0]), True)
    assert json.loads(draw.verdicts.read_text(encoding="utf-8"))["whole_played"] is True


def test_a_wav_the_manifest_does_not_vouch_for_stops_startup(draw):
    victim = draw.wavs / f"{draw.rows[0]['audio_sha256']}.wav"
    victim.write_bytes(victim.read_bytes()[:-2])
    with pytest.raises(ValueError):
        draw.load()


def test_a_snip_for_another_clip_stops_startup(draw):
    write_snips([Snip(IDS[0], "00" * 32, *SNIP, ALIGNMENT),
                 Snip(IDS[1], draw.rows[1]["audio_sha256"], *SNIP, ALIGNMENT),
                 Snip(IDS[2], draw.rows[2]["audio_sha256"], None, None, WHOLE_CLIP)], draw.snips)
    with pytest.raises(ValueError):
        draw.load()


def test_an_order_that_repeats_a_word_stops_startup(draw):
    draw.order.write_text("".join(json.dumps({"id": ident, "position": place}) + "\n"
                                  for place, ident in enumerate([IDS[0], IDS[0]], 1)),
                          encoding="utf-8")
    with pytest.raises(ValueError):
        draw.load()


# --- the HTTP routes and the command line -----------------------------------------------------
@pytest.fixture
def server(draw):
    httpd = serve(Handler, draw.load(), 0, "127.0.0.1")
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def call(port, method, path, body=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    connection.request(method, path, None if body is None else json.dumps(body),
                       {"Content-Type": "application/json"})
    response = connection.getresponse()
    return response.status, response.read()


def test_the_routes_serve_the_page_the_sites_the_audio_and_an_answer(server):
    status, page = call(server, "GET", "/")
    assert status == 200 and page
    status, body = call(server, "GET", "/api/sites")
    sites = json.loads(body)
    assert status == 200 and sites["vocabulary"]["verdicts"] == list(VERDICTS)
    key = sites["sites"][0]["key"]
    status, wav = call(server, "GET", f"/api/audio?key={key}")
    assert status == 200 and samples_of(wav)
    status, body = call(server, "POST", "/api/verdict",
                        {"key": key, "verdict": "unclear", "kinds": [], "sub_reason": None,
                         "note": "", "previous": None})
    assert status == 200 and json.loads(body)["progress"]["answered"] == 1
    status, _ = call(server, "POST", "/api/verdict",
                     {"key": key, "verdict": "not sure", "kinds": [], "sub_reason": None,
                      "note": "", "previous": json.loads(body)["answer"]})
    assert status == 400


def parsed_tags(page: str) -> list[tuple[str, dict]]:
    class Tags(HTMLParser):
        def __init__(self):
            super().__init__()
            self.tags: list[tuple[str, dict]] = []

        def handle_starttag(self, tag, attrs):
            self.tags.append((tag, dict(attrs)))

    tags = Tags()
    tags.feed(page)
    return tags.tags


def attribute(tags: list[tuple[str, dict]], *, ident: str | None = None,
              name: str | None = None) -> dict:
    (found,) = [attrs for tag, attrs in tags
                if (name is None or tag == name) and (ident is None or attrs.get("id") == ident)]
    return found


def test_the_page_keeps_the_english_chrome_ltr_and_only_the_ayah_rtl(server):
    """Owner's report on the served page: a page-wide ``dir="rtl"`` flipped "n of 150 answered"
    and the note field. The document is English and left-to-right; the ayah is the one
    right-to-left region, and the chrome isolates its own text with ``dir="auto"``."""
    status, page = call(server, "GET", "/")
    assert status == 200
    tags = parsed_tags(page.decode("utf-8"))
    root = attribute(tags, name="html")
    assert root["lang"] == "en" and "dir" not in root
    ayah = attribute(tags, ident="ayah")
    assert (ayah["dir"], ayah["lang"]) == ("rtl", "ar")
    for ident in ("note", "progress", "status"):
        assert attribute(tags, ident=ident)["dir"] == "auto", ident


def test_the_footer_offers_next_only_and_no_save_button(server):
    """Owner: "lets have 'Next' button also save the current input. Save button is not
    necessary" — Next is the one commit control on the page."""
    status, page = call(server, "GET", "/")
    assert status == 200
    tags = parsed_tags(page.decode("utf-8"))
    assert "save" not in [attrs.get("id") for _, attrs in tags]
    assert attribute(tags, ident="next")["title"].startswith("Save")


def test_the_command_line_takes_the_files_a_port_and_a_host(tmp_path):
    args = build_parser().parse_args([
        "--worklist", "w", "--snips", "s", "--order", "o", "--wav-dir", "d",
        "--wav-manifest", "m", "--verdicts", "v", "--port", "8123", "--host", "0.0.0.0"])
    assert (args.port, args.host) == (8123, "0.0.0.0")
    assert (args.worklist, args.snips, args.order) == (Path("w"), Path("s"), Path("o"))
    assert (args.wav_dir, args.wav_manifest, args.verdicts) == (Path("d"), Path("m"), Path("v"))
