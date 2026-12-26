"""The confirm.1 decode manifests behind the verdict readout's computed rows (#348, PR 3a).
Test support, not production code; nothing here is a measurement.

Since architect r30 the readout builds S1-S3's sukun slots and X2's ambiguous-word accuracy
itself, from each model's committed confirm.1 decode manifest, with the freeze's and
``x2_sizing``'s own code. This module makes those manifests for the synthetic run.

* The frame is the 30 items of ``verdict_readout_fixtures.items("fresh_confirm_1")`` (cluster =
  surah, ayah = k + 1, five items per cluster, the fifth not gating), ten words each, so the PR 2
  grade files' (key, word) universe is the frame's. Each item's text is the first ten words of
  a REAL ayah, found once with ``x2_sizing.quran_window_reference`` and chosen so the 24 gating
  items hold exactly ``X2_WORDS`` (100) ambiguous-skeleton words of the committed text prior.
* ``install`` points the readout's two reference providers, ``training.muraja_policy.MurajaText``
  (whole-ayah phonemes, printed words) and ``training.x2_sizing.quran_window_reference``
  (window reference), at that text. They are the brief's named providers; a readout must call
  them through the module (``muraja_policy.MurajaText(...)``, ``x2_sizing.quran_window_reference(...)``).
* A decode is the reference string with edits: a sukun or a haraka put after a carrier (the
  slot outcomes), a wrong vowel in an ambiguous word (X2). ``World.s3`` and ``World.x2`` are the
  expected rows BY CONSTRUCTION; ``test_verdict_site_world.py`` checks them against the real
  engines, so the readout tests compare with the spec, never with the readout's own helpers.
"""

from __future__ import annotations

import functools
import hashlib
import json
import sqlite3
from bisect import bisect_right
from pathlib import Path

import pytest

from tadabur import sukun_reference
from tadabur.truth_sites import HARAKA_CHARS
from training import freeze_calc
from training import verdict_readout_fixtures as fx
from training import x2_sizing, x2_text_prior
from training.minimal_pairs import reference_sites
from training.tashkeel_eval import SUKUN_MARK

REPO = Path(__file__).resolve().parents[2]
_REAL_WINDOW_REFERENCE = x2_sizing.quran_window_reference  # ``install`` replaces the module's
CONFIRM_1 = fx.CONFIRM_1
X2_WORDS = 100
#: Ambiguous-word counts that are right, per model (the first ones in (key, word) order).
#: labels_sukun's STRIPPED stream (the one X2 scores) is 4 points over base: a fail; its `checks`
#: stream (reported beside) is 4 under: scoring the wrong stream flips the verdict.
X2_DEFAULT = {"base": 70, "h448": 60, "control": 70, "labels_sukun": 74}
#: base is the less accurate: control passes against h448 and fails against base.
X2_H448_ABOVE_BASE = {"base": 60, "h448": 70, "control": 65, "labels_sukun": 59}
#: base is the more accurate: control passes against base and would fail against h448.
X2_BASE_ABOVE_H448 = {"base": 70, "h448": 60, "control": 62, "labels_sukun": 58}
SEEN_POSITIONS = (0, 1)  # the first two items of each cluster sit on seen ayat
TAUS = {"0.1": 2, "0.9": 8}  # labels_sukun commits a sukun every n-th slot at each tau_s
KNOBS = {
    "x2_correct": X2_DEFAULT,
    "labels_checks_correct": 66,   # labels_sukun's `checks` stream (the stripped one scores above)
    "seen_every": 10,              # labels_sukun's sukun on every n-th seen pool slot (main decode)
    "unseen_every": 4,
    "cut": None,                   # (key, word): that word is missing from every decode
    "model_cuts": {},              # model -> [(key, word)]: words missing from that decode only
    "seen_positions": SEEN_POSITIONS,  # which items of each cluster sit on seen ayat
    "haraka_every": 6,             # base heard a haraka at every n-th slot outside an ambiguous word
    "whole_ayah": False,           # MurajaText gives the real whole-ayah phonemes, not the window
    "per_mark_extras": False,      # also give the sukun sites outside the S3 slots their own marks
}
HARAKAS = ("fatha", "damma", "kasra")


@functools.cache
def _db():
    return sqlite3.connect(f"{(REPO / 'data' / 'quran.db').resolve().as_uri()}?mode=ro", uri=True)


@functools.cache
def _ambiguous() -> frozenset:
    return frozenset(x2_text_prior.read_artifact()["ambiguous_skeletons"])


@functools.cache
def _candidates() -> tuple:
    window = _REAL_WINDOW_REFERENCE()
    out = []
    rows = _db().execute(
        "SELECT surah, ayah FROM word_map WHERE surah BETWEEN 2 AND 9 "
        "GROUP BY surah, ayah HAVING COUNT(DISTINCT text_word) BETWEEN 10 AND 13 "
        "ORDER BY surah, ayah LIMIT 140").fetchall()
    for surah, ayah in rows:
        try:
            reference, offsets = window({"key": "k", "surah": surah, "ayah": ayah,
                                         "start_word": 1, "margins": [0] * 10})
        except ValueError:
            continue
        if len(offsets) - 1 != 10:
            continue
        ambiguous = [bisect_right(offsets, start) for start, _, site in
                     reference_sites(reference, offsets) if site.skeleton in _ambiguous()]
        out.append({"reference": reference, "offsets": list(offsets), "ambiguous": ambiguous,
                    "surah": surah, "ayah": ayah})
    return tuple(out)


@functools.cache
def _assignment() -> dict:
    """Item key -> real text, the 24 gating items holding exactly ``X2_WORDS`` ambiguous words."""
    pool = list(_candidates())
    items = fx.items(CONFIRM_1)
    gating = [i for i in items if i["gating"]]
    for first in range(len(pool) - len(gating)):
        chosen = pool[first:first + len(gating) - 1]
        need = X2_WORDS - sum(len(c["ambiguous"]) for c in chosen)
        rest = pool[first + len(gating) - 1:]
        last = next((c for c in rest if len(c["ambiguous"]) == need), None)
        if last is None:
            continue
        rest.remove(last)
        spare = iter(rest)
        taken = iter([*chosen, last])
        return {item["key"]: next(taken) if item["gating"] else next(spare) for item in items}
    raise AssertionError("no choice of real ayat holds exactly the registered ambiguous words")


def reference_of(item_key: str) -> tuple[str, list[int]]:
    entry = _assignment()[item_key]
    return entry["reference"], list(entry["offsets"])


def frame() -> list[dict]:
    """The frame rows every manifest carries: (key, surah, ayah, start_word, margins, gating)."""
    return [{"key": item["key"], "surah": item["cluster"], "ayah": item["ayah"],
             "start_word": 1, "margins": {str(w): float(w) for w in range(1, 11)},
             "gating": item["gating"]} for item in fx.items(CONFIRM_1)]


def frame_list() -> list[dict]:
    """The committed frame list: key, placement and gating."""
    return [{"key": row["key"], "surah": row["surah"], "ayah": row["ayah"],
             "start_word": row["start_word"], "words": len(row["margins"]),
             "gating": row["gating"]} for row in frame()]


def seen_ayat(positions=SEEN_POSITIONS) -> list[str]:
    """The frozen seen-ayat list: the ayat of the items at these positions of each cluster."""
    return [f"{i['cluster']}:{i['ayah']}" for k, i in enumerate(fx.items(CONFIRM_1))
            if k % fx.ITEMS_PER_CLUSTER in positions]


def graded_words() -> dict[str, set]:
    rows = fx.make_rows(CONFIRM_1, "base", "strict", "off", "checks")
    out: dict[str, set] = {}
    for row in rows:
        if row["gating"] and row["graded"]:
            out.setdefault(row["key"], set()).add(row["word"])
    return out


def checks_of(text: str) -> list[dict]:
    return [{"flush": True, "hop": text, "overlap": ""}]


class _Text:
    """Stands in for ``muraja_policy.MurajaText``: the whole ayah is the ten-word item."""

    whole = False

    def __init__(self, _quran_db):
        self._by_ayah = {(i["cluster"], i["ayah"]): reference_of(i["key"])[0]
                         for i in fx.items(CONFIRM_1)}
        if self.whole:
            self._by_ayah = {
                (i["cluster"], i["ayah"]): whole_reference_of(i["key"])
                for i in fx.items(CONFIRM_1)}

    def phonemes(self, surah, ayah):
        return self._by_ayah[(int(surah), int(ayah))]

    def printed(self, surah, ayah, word):
        return ""


def whole_reference_of(item_key: str) -> str:
    """The REAL whole-ayah phonemes (``ayahs.phonemes``) of the ayah the item's window is cut
    from: what the freeze's S3 loop reads, where the window is the first ten words of it."""
    entry = _assignment()[item_key]
    (phonemes,) = _db().execute("SELECT phonemes FROM ayahs WHERE surah=? AND ayah=?",
                                (entry["surah"], entry["ayah"])).fetchone()
    return phonemes


def whole_offsets_of(item_key: str) -> list[int]:
    """The whole-ayah word offsets of ``whole_reference_of`` (space-separated words)."""
    offsets = [0]
    for word in whole_reference_of(item_key).split(" ")[:-1]:
        offsets.append(offsets[-1] + len(word) + 1)
    return [*offsets, len(whole_reference_of(item_key))]


def install(patch: pytest.MonkeyPatch, whole: bool = False) -> None:
    """Point the readout's reference providers at the world. With ``whole`` the whole-ayah
    provider (``MurajaText.phonemes``) gives the REAL whole-ayah phonemes, which differ from the
    window reference (``quran_window_reference``, X2's) the way the committed ones do."""
    from training import muraja_policy

    text = type("_WholeText", (_Text,), {"whole": True}) if whole else _Text
    patch.setattr(muraja_policy, "MurajaText", text)
    patch.setattr(x2_sizing, "quran_window_reference",
                  lambda _quran_db=None: lambda item: reference_of(item["key"]))


class World:
    """The decodes, slots and ambiguous words of one synthetic run."""

    def __init__(self, knobs: dict | None = None):
        self.knobs = {**KNOBS, **(knobs or {})}
        graded = graded_words()
        seen = set(seen_ayat(self.knobs["seen_positions"]))
        self.items = [i for i in fx.items(CONFIRM_1)]
        self.words: list[tuple] = []  # the ambiguous (key, word) universe, in order
        self.slots: list[dict] = []
        for item in self.items:
            reference, window_offsets = reference_of(item["key"])
            offsets = freeze_calc.word_offsets(reference)
            ambiguous = _assignment()[item["key"]]["ambiguous"]
            if item["gating"]:
                self.words += [(item["key"], w) for w in ambiguous]
            if not item["gating"]:
                continue
            waqf = {max(graded[item["key"]])} if graded.get(item["key"]) else set()
            for site in sukun_reference.sukun_sites(reference, offsets):
                word = bisect_right(offsets, site.index)
                if site.case not in sukun_reference.GRADED_CASES or word not in graded.get(
                        item["key"], ()):
                    continue
                if site.case == sukun_reference.WASL_FINAL and word in waqf:
                    continue
                self.slots.append({
                    "key": item["key"], "surah": item["cluster"], "ayah": item["ayah"],
                    "index": site.index, "word": word, "case": site.case,
                    "seen": f"{item['cluster']}:{item['ayah']}" in seen,
                    "in_x2_word": bisect_right(window_offsets, site.index) in ambiguous})
        every = self.knobs["haraka_every"]
        for n, slot in enumerate(self.slots):
            slot["n"] = n
            slot["base_heard"] = (HARAKAS[0] if n % every == every - 1
                                  and not slot["in_x2_word"] else None)
        pool = [s for s in self.slots if s["base_heard"] is None]
        for m, slot in enumerate(pool):
            slot["pool_n"] = m
        self.extras = self._extras() if self.knobs["per_mark_extras"] else []

    def _extras(self) -> list[dict]:
        """The sukun sites of the gating items that are no S3 slot (a waqf-final carrier, a
        geminate, a site in an ungraded word), outside the ambiguous X2 words: the per-mark
        line reads them, so with ``per_mark_extras`` they get marks of their own."""
        taken = {(s["key"], s["index"]) for s in self.slots}
        out = []
        for item in self.items:
            if not item["gating"]:
                continue
            reference, offsets = reference_of(item["key"])
            ambiguous = _assignment()[item["key"]]["ambiguous"]
            for site in sukun_reference.sukun_sites(
                    reference, freeze_calc.word_offsets(reference)):
                if (item["key"], site.index) in taken \
                        or bisect_right(offsets, site.index) in ambiguous:
                    continue
                out.append({"key": item["key"], "index": site.index, "case": site.case,
                            "n": len(out)})
        return out

    def extra_mark(self, extra: dict, model: str) -> str | None:
        """What ``model`` commits at an extra site: a sukun, a haraka, ``"collapse"`` (a
        geminate decoded as one consonant) or nothing."""
        shift = fx.MODELS.index(model)
        if extra["case"] == sukun_reference.GEMINATE:
            return "collapse" if (extra["n"] + shift) % 3 == 0 else None
        if model == "labels_sukun":
            return "sukun" if extra["n"] % 2 == 0 else None
        return HARAKAS[0] if (extra["n"] + shift) % 4 == 0 else None

    # --- the spec -----------------------------------------------------------------------

    def committed(self, slot: dict, model: str, variant: str = "") -> str | None:
        """What ``model`` commits at ``slot``: a sukun, a haraka or nothing."""
        if model != "labels_sukun":
            return slot["base_heard"] if model in ("base", "h448") else None
        if slot["base_heard"] is not None:
            return "sukun" if slot["n"] % 3 == 0 else slot["base_heard"]
        if variant:
            return "sukun" if slot["pool_n"] % TAUS[variant.split("=")[1]] == 0 else None
        every = self.knobs["seen_every"] if slot["seen"] else self.knobs["unseen_every"]
        return "sukun" if slot["pool_n"] % every == 0 else None

    def s3(self, variant: str = "") -> dict:
        pool = [s for s in self.slots if s["base_heard"] is None]
        return {
            group: {"slots": [s for s in pool if s["seen"] == (group == "seen")],
                    "hits": [s for s in pool if s["seen"] == (group == "seen")
                             and self.committed(s, "labels_sukun", variant) == "sukun"]}
            for group in ("seen", "unseen")}

    def correct_words(self, model: str, stream: str = "checks") -> set:
        count = self.knobs["x2_correct"][model]
        if model == "labels_sukun" and stream == "checks":
            count = self.knobs["labels_checks_correct"]
        return set(self.words[:count])

    def reached_by(self, model: str, word: tuple) -> bool:
        """Whether ``model``'s own decode reaches the ambiguous word (``cut``, ``model_cuts``)."""
        return self.reached(word) and word not in self.knobs["model_cuts"].get(model, ())

    def reached(self, word: tuple) -> bool:
        """Whether every model's decode reaches the ambiguous word (only ``cut`` removes one)."""
        return word != self.knobs["cut"]

    def x2_sites(self) -> dict:
        """(key, word) -> the reference's ``WordSite`` for every ambiguous word of the frame."""
        out = {}
        for key in sorted({k for k, _ in self.words}):
            reference, offsets = reference_of(key)
            for start, _, site in reference_sites(reference, offsets):
                if (key, bisect_right(offsets, start)) in set(self.words):
                    out[(key, bisect_right(offsets, start))] = site
        return out

    # --- the decodes --------------------------------------------------------------------

    def decode(self, item_key: str, model: str, stream: str = "checks", variant: str = "") -> str:
        reference, offsets = reference_of(item_key)
        ops = []
        for slot in self.slots:
            if slot["key"] != item_key:
                continue
            mark = self.committed(slot, model, variant)
            if stream == "checks_sukun_stripped" and mark == "sukun":
                mark = None
            if mark == "sukun":
                ops.append(("insert", slot["index"] + 1, SUKUN_MARK))
            elif mark is not None:
                ops.append(("insert", slot["index"] + 1, HARAKA_CHARS[mark]))
        for extra in self.extras:
            mark = self.extra_mark(extra, model)
            if extra["key"] != item_key or mark is None:
                continue
            if mark == "collapse":
                ops.append(("cut", extra["index"] + 1, extra["index"] + 2))
            elif mark == "sukun" and stream != "checks_sukun_stripped":
                ops.append(("insert", extra["index"] + 1, SUKUN_MARK))
            elif mark != "sukun":
                ops.append(("insert", extra["index"] + 1, HARAKA_CHARS[mark]))
        right = self.correct_words(model, stream)
        for key, word in self.words:
            if key == item_key and (key, word) not in right:
                start, end = offsets[word - 1], offsets[word]
                at = next(i for i in range(start, end) if reference[i] in HARAKA_CHARS.values())
                wrong = HARAKA_CHARS["kasra"] if reference[at] != HARAKA_CHARS["kasra"] \
                    else HARAKA_CHARS["fatha"]
                ops.append(("replace", at, wrong))
        cuts = [self.knobs["cut"]] if self.knobs["cut"] is not None else []
        for key, word in [*cuts, *self.knobs["model_cuts"].get(model, ())]:
            if key == item_key:
                ops.append(("cut", offsets[word - 1], offsets[word]))
        text = reference
        for kind, at, payload in sorted(ops, key=lambda op: -op[1]):
            if kind == "insert":
                text = text[:at] + payload + text[at:]
            elif kind == "replace":
                text = text[:at] + payload + text[at + 1:]
            else:
                text = text[:at] + text[payload:]
        return text

    def manifest(self, model: str, identity: dict, fingerprint: dict) -> dict:
        """One model's confirm.1 decode manifest, items shaped like the producer's (the
        committed look manifests: ``audio_samples``, ``audio_sha256``, ``labels``, the model's
        own ``margins`` values; labels_sukun adds the streams ``decoding.app_check_streams``
        gives: ``checks_sukun_stripped`` and ``checks_reported_tau_s``, an ascending list)."""
        shift = 0.01 * (fx.MODELS.index(model) + 1)
        items = []
        for row in frame():
            margins = {word: value + shift for word, value in row["margins"].items()}
            item = {**row, "margins": margins, "audio_samples": 80000,
                    "audio_sha256": hashlib.sha256(row["key"].encode("utf-8")).hexdigest(),
                    "labels": [], "checks": checks_of(self.decode(row["key"], model))}
            if model == "labels_sukun":
                item["checks_sukun_stripped"] = checks_of(
                    self.decode(row["key"], model, "checks_sukun_stripped"))
                item["checks_reported_tau_s"] = [
                    {"tau_s": float(tau),
                     "checks": checks_of(self.decode(row["key"], model, variant=f"tau_s={tau}"))}
                    for tau in sorted(TAUS, key=float)]
            items.append(item)
        return {"producer": producer_block(model, identity, fingerprint), "items": items}


#: The hub reference of the base model, as the committed producer blocks name it.
BASE_MODEL_REF = "obadx/muaalem-model-v3_2"


def producer_block(model: str, identity: dict, checks: dict) -> dict:
    """A decode manifest's producer block with the keys and value types of the committed ones
    (``confidence_dial_produce.producer_record``): ``model``, ``model_ref``, ``identity`` (a hub
    revision for base, a checkpoint digest for the rest) and ``fingerprints`` with the ``checks``
    decode and the ``posteriors`` decode, both carrying the decoder's ``model`` and ``policy`` on
    top of the freeze record's five fields. ``identity`` is the header's model identity;
    ``checks`` the record's decode fingerprint (labels_sukun's with its tau_s fields)."""
    if model == "base":
        ref, real = BASE_MODEL_REF, {"hub_revision": identity.get("revision")}
        loaded = f"{ref}@{identity.get('revision')}"
    else:
        ref = f"/root/repos/HifzGuide/tools/runs/{model}/checkpoint.pt"
        real, loaded = {"checkpoint_sha256": identity.get("sha256")}, ref
    decoder = {"model": loaded, "policy": "fp32-features-v1"}
    posteriors = {name: value for name, value in checks.items()
                  if name not in ("tau_s", "reported_tau_s")}
    return {"model": model, "model_ref": ref, "identity": {**real, "model_ref": ref},
            "fingerprints": {"checks": {**checks, **decoder},
                             "posteriors": {**posteriors, **decoder, "mode": "whole-spans"}}}


def manifest_bytes(manifest: dict) -> bytes:
    return (json.dumps(manifest, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
