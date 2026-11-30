"""Acceptance tests for the owner truth panel's blind page and verdict save, phase 1 (#339).

Committed before the code exists and **locked**: later turns may add tests but never weaken or
rewrite these. The panel is served by the existing listening UI (:mod:`tadabur.tashkeel_audit_ui`),
extended additively: ``SessionState.load_panel(worklist, verdicts, clip_cache, review=None)`` serves
the draw's ``worklist.jsonl`` (see :mod:`test_truth_panel_draw` for the draw's contract) from the
look clip cache, where each clip's source bytes are ``<audio_sha256>.audio`` (the shape
:func:`tadabur.catch_loss_worklist.verify_clips` checks). Synthetic clips and a synthetic look slice
only: no tlog audio, no GPU, no server beyond a loopback one on an ephemeral port.

Pinned:

* a mid-word sukun or haraka site asks the tashkeel question (fatha, damma, kasra, sukun, unclear,
  the same five for every site) and any other item the word question (correct, mistake, unclear);
* the page gets the UI's blind fields only, and never a stratum, a weight, a teacher decode, an id,
  a group or where a clip came from; the reference mark is hidden, in the site's own word and in the
  other word of the same ayah;
* one seeded queue independent of the worklist's order, the word questions after the site questions;
* every clip is verified against its row's ``audio_sha256`` before the session loads, and plays whole
  at 16 kHz;
* an answer is stored under the item's id (what the verdicts join on), validated against the item's
  own question, refused when stale, resumed on relaunch, and answered the same over HTTP;
* the launch is documented, and the panel's files are tracked by git.
"""

from __future__ import annotations

import io
import json
import subprocess
import threading
import wave
from http.client import HTTPConnection
from pathlib import Path

import pytest

from tadabur import tashkeel_audit_ui, truth_panel
from tadabur import truth_panel_fixtures as fx
from tadabur.audit_http import serve
from tadabur.listening_session import TASHKEEL_MODE, read_verdicts
from tadabur.tashkeel_audit_ui import (
    SessionHandler,
    SessionState,
    StaleAnswer,
    build_parser,
    page_key,
)
from tadabur.word_sample import WORD_MODE

ROOT = Path(__file__).resolve().parents[2]
SEED = "test-seed-not-a-real-seed"
SIZES = {"random": 10, "teacher_flagged": 12, "teacher_passed": 12}
BLIND_FIELDS = {"key", "mode", "surah_ayah", "before", "carrier", "after", "choices", "heard",
                "note", "review"}
TASHKEEL_CHOICES = ["fatha", "damma", "kasra", "sukun", "unclear"]
WORD_CHOICES = ["correct", "mistake", "unclear"]
MARKED_WORD = "يَكذِب"
BLANKED_WORD = "يكذب"  # the same word with every mark the page hides


class Panel:
    """A drawn synthetic panel on disk, its look clip cache, and its draw manifest."""

    def __init__(self, root: Path):
        self.root = root
        self.cache = fx.write_clip_cache(root / "clips")
        fresh = fx.write_fresh_dir(root / "fresh")
        self.manifest = truth_panel.run_draw(
            root / "panel", fresh_dir=fresh, decodes=fx.decodes(), reference_of=fx.reference_of,
            seed=SEED, sizes=SIZES, is_flagged=fx.is_flagged, allow_synthetic=True)
        self.worklist = root / "panel" / "worklist.jsonl"
        self.verdicts = root / "panel" / "verdicts.jsonl"
        self.review = root / "panel" / "review.jsonl"
        self.items = {item["item_id"]: item for item in self.manifest["items"]}

    def load(self) -> SessionState:
        return SessionState.load_panel(self.worklist, self.verdicts, self.cache, self.review)

    def item(self, view: dict) -> dict:
        (found,) = [item for item_id, item in self.items.items()
                    if page_key(item_id) == view["key"]]
        return found

    def of_question(self, question: str) -> str:
        return next(item_id for item_id, item in self.items.items()
                    if item["question"] == question)


@pytest.fixture
def panel(tmp_path) -> Panel:
    return Panel(tmp_path)


# --- the questions ------------------------------------------------------------------------------


def test_the_fixture_draws_both_kinds_of_item(panel):
    questions = {item["question"] for item in panel.items.values()}

    assert questions == {TASHKEEL_MODE, WORD_MODE}


def test_a_site_asks_which_mark_with_the_same_five_answers_and_a_word_asks_the_word_question(panel):
    views = panel.load().payload()["sites"]

    assert len(views) == len(panel.items)
    for view in views:
        item = panel.item(view)
        assert view["mode"] == item["question"]
        assert view["choices"] == (TASHKEEL_CHOICES if item["question"] == TASHKEEL_MODE
                                   else WORD_CHOICES)
        assert view["surah_ayah"] == fx.look_rows()[item["row"]]["assigned_label"]


# --- what the page is told ----------------------------------------------------------------------


def test_the_page_is_sent_the_blind_fields_and_nothing_else(panel):
    payload = panel.load().payload()

    assert set(payload) == {"sites", "progress"}
    assert payload["progress"] == {"answered": 0, "total": len(panel.items)}
    assert all(set(view) == BLIND_FIELDS for view in payload["sites"])


def test_nothing_the_draw_knows_reaches_the_served_json(panel):
    page = json.dumps([{name: value for name, value in view.items() if name != "key"}
                       for view in panel.load().payload()["sites"]], ensure_ascii=False)

    for word in ("random", "flagged", "passed", "teacher", "stratum", "weight", "population",
                 "prescribed", "synthetic", fx.TEACHER_SENTINEL):
        assert word not in page
    for item_id, item in panel.items.items():
        for secret in (item_id, item["group_key"], item["shard_file"]):
            assert secret not in page
    for row in fx.look_rows():
        assert row["audio_sha256"] not in page and row["audio_path"] not in page


def test_nothing_the_draw_knows_reaches_the_served_json_over_http(panel):
    server = serve(SessionHandler, panel.load(), 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        connection = HTTPConnection("127.0.0.1", server.server_address[1])
        connection.request("GET", "/api/sites")
        body = connection.getresponse().read().decode("utf-8")
    finally:
        server.shutdown()
        server.server_close()

    for word in ("random", "flagged", "passed", "teacher", "weight", fx.TEACHER_SENTINEL):
        assert word not in body
    assert not [item_id for item_id in panel.items if item_id in body]


def test_the_reference_mark_is_hidden_in_the_site_s_word_and_the_other_word_of_its_ayah(panel):
    for view in panel.load().payload()["sites"]:
        if view["mode"] != TASHKEEL_MODE:
            continue  # a word item's page shows the word it asks about, as the word question does
        shown = view["before"] + view["carrier"] + view["after"]
        assert BLANKED_WORD in shown
        assert MARKED_WORD not in shown


def test_a_site_is_one_bare_letter_and_a_prescribed_sukun_looks_like_a_prescribed_haraka(panel):
    sites = [(panel.item(view), view) for view in panel.load().payload()["sites"]
             if view["mode"] == TASHKEEL_MODE]
    carriers = {item["reference_index"]: view["carrier"] for item, view in sites}

    assert {item["prescribed"] for item, _ in sites} == {"sukun", "fatha", "kasra"}
    assert set(carriers) == {3, 5, 6}
    assert {carrier for carrier in carriers.values()} <= {"ي", "ك", "ذ"}
    for index, carrier in carriers.items():
        assert carrier == fx.REFERENCE[index]


def test_the_queue_is_one_seeded_order_with_the_word_questions_last(panel):
    views = panel.load().payload()["sites"]

    modes = [view["mode"] for view in views]
    assert modes == sorted(modes, key=lambda mode: mode == WORD_MODE)
    assert modes.count(WORD_MODE) and modes.count(TASHKEEL_MODE)
    assert [view["key"] for view in views] != sorted(view["key"] for view in views)


def test_the_queue_does_not_depend_on_the_worklist_files_order(panel):
    first = [view["key"] for view in panel.load().payload()["sites"]]
    lines = panel.worklist.read_text(encoding="utf-8").splitlines()

    panel.worklist.write_text("\n".join(reversed(lines)) + "\n", encoding="utf-8")

    assert [view["key"] for view in panel.load().payload()["sites"]] == first


# --- the clips are verified before the session loads --------------------------------------------


def _clip(panel: Panel, n: int) -> Path:
    return panel.cache / f"{fx.look_rows()[n]['audio_sha256']}.audio"


def _drawn_clip(panel: Panel) -> int:
    return next(iter(panel.items.values()))["row"]


def test_a_clip_whose_checksum_does_not_match_refuses_at_startup(panel):
    n = _drawn_clip(panel)
    _clip(panel, n).write_bytes(fx.clip_bytes(n + 1))

    with pytest.raises(ValueError, match="sha256|checksum"):
        panel.load()


def test_a_clip_missing_from_the_cache_refuses_at_startup(panel):
    _clip(panel, _drawn_clip(panel)).unlink()

    with pytest.raises((ValueError, OSError)):
        panel.load()


def _wav(data: bytes) -> tuple[int, int]:
    with wave.open(io.BytesIO(data)) as handle:
        return handle.getframerate(), handle.getnframes()


def test_the_whole_clip_plays_at_16_khz_for_every_item(panel):
    state = panel.load()

    for item_id, item in panel.items.items():
        key = page_key(item_id)
        for whole in (False, True):
            rate, frames = _wav(state.audio(key, whole=whole))
            assert rate == 16000
            assert frames == pytest.approx(1600 + 16 * item["row"], abs=2)


# --- the answers --------------------------------------------------------------------------------


def test_an_answer_is_stored_under_the_items_id_and_counts_in_the_progress(panel):
    state = panel.load()
    item_id = panel.of_question(TASHKEEL_MODE)

    state.record(page_key(item_id), "sukun", "slurred", None)

    stored = read_verdicts(panel.verdicts)
    assert (stored[item_id].heard, stored[item_id].note) == ("sukun", "slurred")
    assert set(stored) <= set(panel.items)
    assert state.progress() == {"answered": 1, "total": len(panel.items)}
    assert panel.load().progress() == {"answered": 1, "total": len(panel.items)}  # resumed
    resumed = [view for view in panel.load().payload()["sites"]
               if view["key"] == page_key(item_id)]
    assert (resumed[0]["heard"], resumed[0]["note"]) == ("sukun", "slurred")


def test_each_question_accepts_only_its_own_answers(panel):
    state = panel.load()
    site, word = panel.of_question(TASHKEEL_MODE), panel.of_question(WORD_MODE)

    state.record(page_key(site), "kasra", "", None)
    state.record(page_key(word), "mistake", "", None)
    with pytest.raises(ValueError):
        state.record(page_key(site), "correct", "", "kasra")
    with pytest.raises(ValueError):
        state.record(page_key(word), "sukun", "", "mistake")
    with pytest.raises(ValueError):
        state.record(page_key(site), "kasra", "", "kasra", natural="natural")  # no second question

    stored = read_verdicts(panel.verdicts)
    assert (stored[site].heard, stored[word].heard) == ("kasra", "mistake")


def test_an_answer_that_replaces_one_the_client_did_not_see_is_refused(panel):
    state = panel.load()
    key = page_key(panel.of_question(TASHKEEL_MODE))
    state.record(key, "fatha", "", None)

    with pytest.raises(StaleAnswer):
        state.record(key, "damma", "", None)

    state.record(key, "damma", "", "fatha")


def test_an_answer_posted_over_http_is_saved_and_the_page_is_told_the_progress(panel):
    state = panel.load()
    item_id = panel.of_question(WORD_MODE)
    server = serve(SessionHandler, state, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        connection = HTTPConnection("127.0.0.1", server.server_address[1])
        connection.request("POST", "/api/verdict", json.dumps(
            {"key": page_key(item_id), "heard": "correct", "note": "", "previous": None}),
            {"Content-Type": "application/json"})
        response = connection.getresponse()
        body = json.loads(response.read())
    finally:
        server.shutdown()
        server.server_close()

    assert response.status == 200
    assert body == {"progress": {"answered": 1, "total": len(panel.items)}}
    assert read_verdicts(panel.verdicts)[item_id].heard == "correct"


# --- the launch ---------------------------------------------------------------------------------


def test_the_listening_ui_serves_a_panel_worklist_from_a_clip_cache(panel, monkeypatch):
    served = []
    monkeypatch.setattr(tashkeel_audit_ui, "serve",
                        lambda handler, state, port, host: served.append((state, port, host))
                        or type("Server", (), {"serve_forever": lambda self: None})())
    monkeypatch.setattr("sys.argv", [
        "tashkeel_audit_ui", "--panel", str(panel.worklist), "--clip-cache", str(panel.cache),
        "--host", "0.0.0.0", "--port", "8123"])

    tashkeel_audit_ui.main()

    ((state, port, host),) = served
    assert (port, host) == (8123, "0.0.0.0")
    assert state.progress() == {"answered": 0, "total": len(panel.items)}
    state.record(page_key(panel.of_question(WORD_MODE)), "unclear", "", None)
    assert read_verdicts(panel.worklist.parent / "verdicts.jsonl")  # beside the worklist, by default


def test_a_panel_needs_its_clip_cache(panel, monkeypatch):
    monkeypatch.setattr("sys.argv", ["tashkeel_audit_ui", "--panel", str(panel.worklist)])

    with pytest.raises(SystemExit):
        tashkeel_audit_ui.main()


def test_the_ui_parses_the_panel_worklist_and_its_clip_cache(panel):
    parser = build_parser()

    args = parser.parse_args(["--panel", str(panel.worklist), "--clip-cache", str(panel.cache)])

    assert args.panel == panel.worklist and args.clip_cache == panel.cache


def test_the_readme_gives_the_cuda_dev_launch_with_the_listening_uis_conventions():
    text = (truth_panel.PANEL_DIR / "README.md").read_text(encoding="utf-8")

    for needed in ("cuda-dev", "tashkeel_audit_ui", "--panel", "--clip-cache", "--host 0.0.0.0",
                   "verdicts.jsonl", "git add", "--allow-synthetic"):
        assert needed in text


@pytest.mark.parametrize("name", ["draw.json", "worklist.jsonl", "verdicts.jsonl", "review.jsonl"])
def test_the_panels_files_are_tracked_not_ignored(name):
    path = Path("tools") / "tadabur" / "truth_panel" / name

    ignored = subprocess.run(["git", "check-ignore", "-q", str(path)], cwd=ROOT).returncode

    assert ignored == 1  # 0 is ignored, 1 is not ignored (128 is an error)


# --- two clips of one ayah keep their own letters ----------------------------------------------


def test_two_clips_of_one_ayah_with_different_windows_show_their_own_letters(tmp_path):
    """Two site items labelled with the same ayah but different word windows must not blank
    each other: the page shows each one's letters, not a row of ◌."""
    from tadabur.truth_panel_worklist import PanelClip, PanelRow

    windows = [("هُوَ", (0, 4)), ("قَالَ", (0, 5))]
    rows = [PanelRow(PanelClip(f"clip{n}", "1:1", reference, "0" * 64, 0), TASHKEEL_MODE,
                     "site", offsets, None)
            for n, (reference, offsets) in enumerate(windows)]
    state = SessionState(rows=rows, verdicts_path=tmp_path / "verdicts.jsonl",
                         audio_dir=tmp_path)

    shown = {view["key"]: view["before"] + view["carrier"] + view["after"]
             for view in state.payload()["sites"]}

    for row, (reference, _) in zip(rows, windows):
        text = shown[page_key(row.site.site_id)]
        assert "◌" not in text
        assert reference[0] in text


def test_a_panel_site_shows_every_letter_of_its_word_unvocalized(tmp_path):
    """`قَالَ` reaches the page as `قال`: blanking a site's marks keeps the madd alef."""
    from tadabur.truth_panel_worklist import PanelClip, PanelRow

    reference, offsets = "قَالَ", (0, 5)
    row = PanelRow(PanelClip("clip-alef", "1:1", reference, "0" * 64, 0), TASHKEEL_MODE,
                   "site", offsets, None)
    state = SessionState(rows=[row], verdicts_path=tmp_path / "verdicts.jsonl",
                         audio_dir=tmp_path)

    (view,) = state.payload()["sites"]

    assert view["before"] + view["carrier"] + view["after"] == "قال"


def test_the_served_committed_panel_keeps_every_letter_of_its_reference(tmp_path):
    """On the committed draw, blanking the marks never drops a letter (alef, ghunna, …)."""
    from tadabur.tashkeel_audit_ui import queue_panel
    from tadabur.truth_panel_worklist import read_panel_worklist
    from tadabur.truth_sites import CONSONANTS

    rows = queue_panel(read_panel_worklist(truth_panel.PANEL_DIR / "worklist.jsonl"))
    state = SessionState(rows=rows, verdicts_path=tmp_path / "verdicts.jsonl",
                         audio_dir=tmp_path)
    shown = {view["key"]: view["before"] + view["carrier"] + view["after"]
             for view in state.payload()["sites"]}
    # The letters the page shows unvocalized: the core consonants and the madd alef / ghunna
    # spellings. The phonetizer's ۥ/ۦ madd marks are blanked with the other marks.
    letters = CONSONANTS | frozenset("اٲں۾")

    for row in rows:
        text = shown[page_key(row.site.site_id)]
        assert [char for char in text if char in letters] == [
            char for char in row.site.reference if char in letters]


def test_a_word_item_does_not_show_a_same_clip_site_s_marks(tmp_path):
    """The word item keeps its own word's vocalization but blanks the surrounding reference,
    so the fatha/kasra a site on the same clip asks about never reach the page."""
    from tadabur.truth_panel_worklist import PanelClip, PanelRow

    reference, offsets = fx.REFERENCE, tuple(fx.OFFSETS)
    site = PanelRow(PanelClip("clip-site", "1:1", reference, "0" * 64, 3), TASHKEEL_MODE,
                    "site", offsets, None)
    word = PanelRow(PanelClip("clip-word", "1:1", reference, "0" * 64, None), WORD_MODE,
                    "word", offsets, 0)
    state = SessionState(rows=[site, word], verdicts_path=tmp_path / "verdicts.jsonl",
                         audio_dir=tmp_path)
    views = {view["mode"]: view for view in state.payload()["sites"]}

    word_view = views[WORD_MODE]
    context = word_view["before"] + word_view["after"]
    assert "\u064e" not in context and "\u0650" not in context  # no site's mark in context
    assert "\u064e" in word_view["carrier"]  # the queried word keeps its own mark
    site_view = views[TASHKEEL_MODE]
    assert "\u064e" not in site_view["before"] + site_view["after"]
