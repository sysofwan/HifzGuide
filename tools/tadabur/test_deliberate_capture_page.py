"""Executable tests for the capture page's transitions (#341 r1).

The page is one HTML file. These run its inline script in Node with only the DOM, ``fetch``,
``localStorage`` and ``Recorder`` stubbed, so the navigation guards, the entry bound to each
take and the next-open-only recording rule are exercised on the page's own state — not a
reimplementation of it.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).parent / "deliberate_takes_ui_page.html"
NODE = shutil.which("node")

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
    if (url.includes("kept=true")) {
      payload.worklist.forEach((entry) => {
        if (entry.site_id === tail[0] && entry.intent === tail[1]) entry.done = true;
      });
    }
    return { ok: true, json: async () => ({ row: {}, progress: payload.progress }) };
  }
  return { ok: true, json: async () => payload };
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


def _page_script() -> str:
    text = PAGE.read_text(encoding="utf-8")
    match = re.search(r"<script>\n(.*?)\n</script>", text, re.S)
    assert match, "the page has no inline script"
    return match.group(1)


def _run(driver: str) -> dict:
    program = STUBS + "\n" + _page_script() + "\n" + driver
    result = subprocess.run([NODE, "--input-type=module", "-e", program],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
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


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_a_save_in_flight_cannot_be_navigated_past_and_completes_cleanly():
    result = _run(DRIVER)
    assert "error" not in result, result.get("error")
    assert result["indexDuringSave"] == 1 and result["statusDuringSave"]
    assert result["indexAfterRedo"] == 1
    assert result["pendingAfterRedo"] is None
    assert result["statusAfterRedo"]
    assert result["finished"] == "ok"


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_only_the_next_open_take_may_be_recorded():
    result = _run(DRIVER)
    assert "error" not in result, result.get("error")
    assert result["canRecordSecond"] is False
    assert result["recordingOnSecond"] is None
    assert "next open" in result["statusOnSecond"]
