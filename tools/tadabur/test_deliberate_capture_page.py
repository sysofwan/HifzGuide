"""Executable tests for the capture page's transitions (#341 r1).

The page is one HTML file. These run its inline script in Node with only the DOM, ``fetch``,
``localStorage`` and ``Recorder`` stubbed, so the navigation guards, the entry bound to each
take and the next-open-only recording rule are exercised on the page's own state — not a
reimplementation of it. Node is a test dependency (``tools/README.md``, Tests): a missing
binary fails these tests instead of skipping the page's only behavioural regressions.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

PAGE = Path(__file__).parent / "deliberate_takes_ui_page.html"


def node() -> str:
    """The Node binary; a test dependency, never a reason to skip a page-script regression."""
    binary = shutil.which("node")
    assert binary is not None, (
        "node is required to run the capture page's own script (tools/README.md, Tests): "
        "install Node 18+ (fnm/nvm on the Mac) rather than running the suite without the "
        "page regression")
    return binary

STUBS = r"""
const elements = {};
function fakeElement(id) {
  if (!elements[id]) {
    elements[id] = {
      id, innerHTML: "", textContent: "", value: id === "device" ? "mic" : "",
      style: {}, children: [], className: "", onclick: null,
      classList: { add() {}, remove() {} },
      appendChild(child) { this.children.push(child); },
    };
  }
  return elements[id];
}
globalThis.document = {
  getElementById: fakeElement,
  createElement: () => ({
    innerHTML: "", className: "", onclick: null, children: [],
    appendChild(child) { this.children.push(child); },
  }),
  addEventListener: () => {},
  querySelector: () => null,
};
globalThis.localStorage = { getItem: () => "mic", setItem: () => {} };
globalThis.location = { origin: "http://127.0.0.1" };

const payload = {
  worklist: [
    { site_id: "mid_word:3:77:144", stratum: "mid_word", intent: "correct", order: 1,
      words: ["a", "b", "c"], word_index: 1, site_word: "بَدَرَ", site_index: 2,
      site_char: "د", done: false },
    { site_id: "mid_word:3:77:144", stratum: "mid_word", intent: "drop", order: 2,
      words: ["a", "b", "c"], word_index: 1, site_word: "بَدَرَ", site_index: 2,
      site_char: "د", done: false },
    { site_id: "mid_word:67:19:2", stratum: "mid_word", intent: "correct", order: 1,
      words: ["x", "y", "z"], word_index: 1, site_word: "يَرَوْا۟", site_index: 0,
      site_char: "ي", done: false },
    { site_id: "mid_word:67:19:2", stratum: "mid_word", intent: "drop", order: 2,
      words: ["x", "y", "z"], word_index: 1, site_word: "يَرَوْا۟", site_index: 0,
      site_char: "ي", done: false },
  ],
  progress: { takes: 4, kept: 0 },
};
const posted = [];
let stopWaiters = [];
let postResolver = null;
let deferPost = false;
let refusePost = null;     // { status, error } the next POST is answered with
let forceKeptRow = false;  // the server persisted keep even though redo was requested
let deferState = false;    // hold the next GET /api/state until stateResolver()
let stateResolver = null;
globalThis.URL = { createObjectURL: () => "blob:take", revokeObjectURL: () => {} };
globalThis.Recorder = {
  micAvailable: () => true,
  start: async () => ({
    stop: () => new Promise((resolve) => stopWaiters.push(resolve)),
  }),
};
globalThis.fetch = async (url, options) => {
  if (options && options.method === "POST") {
    posted.push({ url, body: options.body });
    if (deferPost) {
      deferPost = false;
      await new Promise((resolve) => { postResolver = resolve; });
    }
    const tail = decodeURIComponent(url.split("/api/take/")[1].split("?")[0]).split("/");
    if (refusePost) {
      const refusal = refusePost;
      refusePost = null;
      if (refusal.kept) {
        payload.worklist.forEach((entry) => {
          if (entry.site_id === tail[0] && entry.intent === tail[1]) entry.done = true;
        });
      }
      return { ok: false, status: refusal.status,
               json: async () => ({ error: refusal.error }) };
    }
    const persisted = forceKeptRow || url.includes("kept=true");
    if (persisted) {
      payload.worklist.forEach((entry) => {
        if (entry.site_id === tail[0] && entry.intent === tail[1]) entry.done = true;
      });
    }
    return { ok: true,
             json: async () => ({ row: { kept: persisted }, progress: payload.progress }) };
  }
  if (deferState) {
    deferState = false;
    await new Promise((resolve) => { stateResolver = resolve; });
  }
  // A real GET parses a fresh JSON body; returning the stub's live payload would let the
  // simulated server mutate the page's state before any refresh, hiding stale-state windows.
  const snapshot = JSON.parse(JSON.stringify(payload));
  return { ok: true, json: async () => snapshot };
};
"""

DRIVER = r"""
await (async () => {
  const out = {};
  const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
  try {
    for (let i = 0; i < 100 && state.worklist.length === 0; i++) await settle();
    out.bootIndex = index;
    out.firstOpen = state.worklist[0].site_id;

    // R1.2: browsing to a later take is fine; recording it out of schedule is not.
    go(1);
    out.canRecordSecond = canRecord();
    await toggleRecording();
    out.recordingOnSecond = recording;
    out.statusOnSecond = status.text;
    go(0);

    // R1.1: navigation during a deferred stop is refused and the take keeps its entry.
    await toggleRecording();
    out.recordingEntry = recording && recording.entry.site_id;
    const stopping = toggleRecording();
    await settle();
    go(1);
    out.indexDuringStop = index;
    out.statusDuringStop = status.text;
    stopWaiters.shift()({ blob: { tag: "audio-A" }, seconds: 1 });
    await stopping;
    out.pendingEntry = pending && pending.entry.site_id;
    go(1);
    out.indexDuringPending = index;
    out.statusDuringPending = status.text;
    await submit(true);
    out.postedAfterKeep = posted.map((item) => item.url);
    out.postedTags = posted.map((item) => item.body && item.body.tag);
    out.indexAfterKeep = index;
    out.nextOpenAfterKeep = nextOpen();

    // R1.1: navigation during a deferred save is refused; the save then completes cleanly.
    await toggleRecording();
    const stopping2 = toggleRecording();
    await settle();
    stopWaiters.shift()({ blob: { tag: "audio-B" }, seconds: 1 });
    await stopping2;
    deferPost = true;
    const saving = submit(false);
    await settle();
    go(2);
    out.indexDuringSave = index;
    out.statusDuringSave = status.text;
    postResolver();
    await saving;
    out.indexAfterRedo = index;
    out.pendingAfterRedo = pending;
    out.statusAfterRedo = status.text;
    out.finished = "ok";
  } catch (err) {
    out.error = String(err);
  }
  process.stdout.write(JSON.stringify(out));
})();
"""


DRIVER_REJECT = r"""
await (async () => {
  const out = {};
  const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
  try {
    for (let i = 0; i < 100 && state.worklist.length === 0; i++) await settle();

    // R2.3: a take the server refuses cannot be kept or redone — both post the same
    // bytes — so the page must offer an explicit discard that keeps the scheduled slot.
    await toggleRecording();
    const stopping = toggleRecording();
    await settle();
    stopWaiters.shift()({ blob: { tag: "audio-short" }, seconds: 0.2 });
    await stopping;

    refusePost = { status: 400, error: "take is only 0.20s long; recite the whole phrase" };
    await submit(true);
    out.statusAfterKeep = status.text;
    out.pendingAfterKeep = pending !== null;
    out.canRecordAfterKeep = canRecord();

    refusePost = { status: 400, error: "take is only 0.20s long; recite the whole phrase" };
    await submit(false);
    out.statusAfterRedo = status.text;
    out.pendingAfterRedo = pending !== null;
    out.rejected = rejected;

    await discardPending();
    out.pendingAfterDiscard = pending;
    out.canRecordAfterDiscard = canRecord();
    out.indexAfterDiscard = index;

    await toggleRecording();
    const stopping2 = toggleRecording();
    await settle();
    stopWaiters.shift()({ blob: { tag: "audio-good" }, seconds: 1.2 });
    await stopping2;
    await submit(true);
    out.statusAfterValidKeep = status.text;
    out.indexAfterValidKeep = index;
    out.postedTags = posted.map((item) => item.body && item.body.tag);
    out.finished = "ok";
  } catch (err) {
    out.error = String(err);
  }
  process.stdout.write(JSON.stringify(out));
})();
"""

DRIVER_PERSISTED = r"""
await (async () => {
  const out = {};
  const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
  try {
    for (let i = 0; i < 100 && state.worklist.length === 0; i++) await settle();
    await toggleRecording();
    const stopping = toggleRecording();
    await settle();
    stopWaiters.shift()({ blob: { tag: "audio-A" }, seconds: 1 });
    await stopping;
    forceKeptRow = true;
    await submit(false);   // the owner asked for a redo; the server persisted a keep
    out.status = status.text;
    out.index = index;
    out.pending = pending;
    out.finished = "ok";
  } catch (err) {
    out.error = String(err);
  }
  process.stdout.write(JSON.stringify(out));
})();
"""


DRIVER_ALREADY_KEPT = r"""
await (async () => {
  const out = {};
  const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
  try {
    for (let i = 0; i < 100 && state.worklist.length === 0; i++) await settle();
    await toggleRecording();
    const stopping = toggleRecording();
    await settle();
    stopWaiters.shift()({ blob: { tag: "audio-A" }, seconds: 1 });
    await stopping;
    // The keep landed on the server but its response was lost; the owner then asks to redo.
    refusePost = { status: 400, kept: true,
                   error: "mid_word:3:77:144 correct is already kept; a redo is no longer offered" };
    await submit(false);
    out.statusAfterRedo = status.text;
    out.rejected = rejected;
    await discardPending();
    out.pending = pending;
    out.done = state.worklist[0].done;
    out.canRecord = canRecord();
    out.finished = "ok";
  } catch (err) {
    out.error = String(err);
  }
  process.stdout.write(JSON.stringify(out));
})();
"""


DRIVER_DISCARD_REFRESH = r"""
await (async () => {
  const out = {};
  const settle = () => new Promise((resolve) => setTimeout(resolve, 0));
  try {
    for (let i = 0; i < 100 && state.worklist.length === 0; i++) await settle();
    // The keep landed on the server but the page never saw it; the redo is refused.
    await toggleRecording();
    const stopping = toggleRecording();
    await settle();
    stopWaiters.shift()({ blob: { tag: "audio-A" }, seconds: 1 });
    await stopping;
    refusePost = { status: 400, kept: true,
                   error: "mid_word:3:77:144 correct is already kept; a redo is no longer offered" };
    await submit(false);
    out.doneBeforeDiscard = state.worklist[0].done;
    out.rejected = rejected;

    // Discard reconciles against the log; hold that response to probe the transition guard.
    deferState = true;
    const discarded = discardPending();
    await settle();
    out.busyStatus = status.text;
    out.recordDisabled = /class="rec[^>]*disabled[^>]*>\s*● record/.test(
      document.getElementById("card").innerHTML);
    await toggleRecording();          // the documented r shortcut's action
    out.recordingDuringDiscard = recording !== null;
    go(1);
    out.indexDuringDiscard = index;
    stateResolver();
    await discarded;
    out.doneAfterRefresh = state.worklist[0].done;
    out.pendingAfterRefresh = pending;
    out.recordingAfterRefresh = recording !== null;
    out.canRecordAfterRefresh = canRecord();
    out.finished = "ok";
  } catch (err) {
    out.error = String(err);
  }
  process.stdout.write(JSON.stringify(out));
})();
"""


def _page_script() -> str:
    text = PAGE.read_text(encoding="utf-8")
    match = re.search(r"<script>\n(.*?)\n</script>", text, re.S)
    assert match, "the page has no inline script"
    return match.group(1)


def _run(driver: str) -> dict:
    program = STUBS + "\n" + _page_script() + "\n" + driver
    result = subprocess.run([node(), "--input-type=module", "-e", program],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_the_narrow_layout_puts_the_recording_card_first_and_within_the_viewport():
    css = PAGE.read_text(encoding="utf-8").split("<style>", 1)[1].split("</style>", 1)[0]
    mobile = css.split("@media (max-width:760px)", 1)[1]
    assert re.search(r"body\s*\{[^}]*display\s*:\s*flex;[^}]*flex-direction\s*:\s*column",
                     mobile)
    assert re.search(r"main\s*\{[^}]*order\s*:\s*1", mobile)
    assert re.search(r"\.card,\s*\.banner,\s*\.legend\s*\{[^}]*max-width\s*:\s*100%", mobile)
    assert re.search(r"\.card\s*\{[^}]*overflow-wrap\s*:\s*anywhere", mobile)
    assert re.search(r"\.device input\s*\{[^}]*width\s*:\s*100%[^}]*min-height\s*:\s*44px",
                     mobile)
    assert re.search(r"\.phrase\s*\{[^}]*font-size\s*:\s*24px", mobile)
    assert re.search(r"\.row\s*\{[^}]*min-height\s*:\s*44px", mobile)
    assert re.search(r"button\s*\{[^}]*min-height\s*:\s*44px", mobile)


def test_a_stop_in_flight_cannot_be_navigated_past_and_keeps_its_entry():
    result = _run(DRIVER)
    assert "error" not in result, result.get("error")
    assert result["bootIndex"] == 0
    first = result["firstOpen"]
    assert result["indexDuringStop"] == 0 and result["statusDuringStop"]
    assert result["pendingEntry"] == first
    assert result["indexDuringPending"] == 0 and result["statusDuringPending"]
    assert result["postedTags"] == ["audio-A"]
    assert result["postedAfterKeep"] == [
        f"/api/take/{first.replace(':', '%3A')}/correct?device=mic&kept=true"]
    assert result["indexAfterKeep"] == 1 and result["nextOpenAfterKeep"] == 1


def test_a_save_in_flight_cannot_be_navigated_past_and_completes_cleanly():
    result = _run(DRIVER)
    assert "error" not in result, result.get("error")
    assert result["indexDuringSave"] == 1 and result["statusDuringSave"]
    assert result["indexAfterRedo"] == 1
    assert result["pendingAfterRedo"] is None
    assert result["statusAfterRedo"]
    assert result["finished"] == "ok"


def test_only_the_next_open_take_may_be_recorded():
    result = _run(DRIVER)
    assert "error" not in result, result.get("error")
    assert result["canRecordSecond"] is False
    assert result["recordingOnSecond"] is None
    assert "next open" in result["statusOnSecond"]


def test_a_rejected_take_can_be_discarded_and_recorded_again():
    result = _run(DRIVER_REJECT)
    assert "error" not in result, result.get("error")
    assert "rejected" in result["statusAfterKeep"]
    assert result["pendingAfterKeep"] is True and result["canRecordAfterKeep"] is False
    assert "rejected" in result["statusAfterRedo"] and result["rejected"] is True
    assert result["pendingAfterDiscard"] is None
    assert result["canRecordAfterDiscard"] is True and result["indexAfterDiscard"] == 0
    assert result["postedTags"] == ["audio-short", "audio-short", "audio-good"]
    assert result["indexAfterValidKeep"] == 1
    assert result["finished"] == "ok"


def test_the_page_presents_the_persisted_decision_not_the_requested_one():
    result = _run(DRIVER_PERSISTED)
    assert "error" not in result, result.get("error")
    assert "kept" in result["status"] and "redo" not in result["status"]
    assert result["index"] == 1 and result["pending"] is None
    assert result["finished"] == "ok"


def test_discarding_after_a_lost_keep_response_follows_the_log():
    result = _run(DRIVER_ALREADY_KEPT)
    assert "error" not in result, result.get("error")
    assert "already kept" in result["statusAfterRedo"] and result["rejected"] is True
    # Discarding re-reads the log: the slot is complete, so there is nothing to re-record.
    assert result["pending"] is None and result["done"] is True
    assert result["canRecord"] is False
    assert result["finished"] == "ok"


def test_discard_blocks_capture_and_navigation_until_the_log_arrives():
    result = _run(DRIVER_DISCARD_REFRESH)
    assert "error" not in result, result.get("error")
    assert result["doneBeforeDiscard"] is False and result["rejected"] is True
    assert result["busyStatus"] == "discarding the take…"
    assert result["recordDisabled"] is True
    # The stale slot is open in the page's state, so only the guard can refuse these.
    assert result["recordingDuringDiscard"] is False
    assert result["indexDuringDiscard"] == 0
    assert result["doneAfterRefresh"] is True
    assert result["pendingAfterRefresh"] is None
    assert result["recordingAfterRefresh"] is False
    assert result["canRecordAfterRefresh"] is False
    assert result["finished"] == "ok"
