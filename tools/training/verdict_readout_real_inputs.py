"""The committed inputs the freeze record binds, read as the verdict readout reads them, and the
synthetic site files built over THEIR ids (#348, PR 3a). Test support, not production code.

Selfcheck r1's root cause: the synthetic fixtures were tidier than the committed inputs. These
helpers let a test derive each population the readout takes WITHOUT a model from the real files
the freeze record names, and run the readout's site computation over site files that hold exactly
those populations. Only base/h448 inputs are read: ``load_input`` refuses the confirm.1 manifest
and every arm file, so nothing here can open them. Decoded values (flags, margins, committed
marks) are synthetic; the ids, strata, verdicts, sites and clips are the committed ones.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from tadabur import substitution_sizing
from training import clean_tlog_freeze
from training import freeze_a8
from training import freeze_calc
from training import verdict_readout
from training import verdict_readout_fixtures as fx
from training import verdict_readout_site_fixtures as sfx
from training import verdict_sites
from training import verdict_stats
from training.verdict_grades import GradeKey

ROOT = Path(freeze_a8.REPO_ROOT)
RECORD = json.loads((ROOT / "docs" / "clean-tlog-freeze.json").read_text(encoding="utf-8"))
#: What a reader of the real record may never need: the sealed confirm.1 set and the arms.
SEALED_PREFIXES = ("arm_", "keeper_")
SEALED_NAMES = ("fresh_confirm_1_manifest",)


ZERO_MANIFEST = {"path": "tools/tadabur/verdict_decodes/none.json", "sha256": "0" * 64}


def load_input(name: str) -> bytes:
    """A frozen input's bytes, checked against the record (what ``verdict_readout`` does)."""
    assert name not in SEALED_NAMES and not name.startswith(SEALED_PREFIXES), (
        f"the readout opened {name}, which no one may open before the arms are decoded")
    return verdict_readout._load_frozen_input(RECORD, name)


def jsonl(name: str) -> list[dict]:
    return [json.loads(line) for line in load_input(name).decode("utf-8").splitlines()
            if line.strip()]


def path_of(name: str) -> Path:
    return ROOT / RECORD["inputs"][name]["path"]


# --- the populations, derived from the files by the signed procedures -------------------------


def a8_kept() -> tuple[list[dict], dict[str, list[dict]]]:
    """Amendment A8's kept worklist sites and their four lists (``freeze_a8.a8_section``'s own
    steps, which return only digests and counts)."""
    verdicts_file = ROOT / freeze_a8.VERDICTS
    verdicts = freeze_a8.read_verdicts(verdicts_file)
    excluded = freeze_a8.exclusions.Exclusions.of(
        waqf_realized=freeze_a8.waqf_guard.realized_ids(
            guard_path=ROOT / freeze_a8.WAQF_GUARD, verdicts_path=verdicts_file),
        onset_trimmed=freeze_a8.onset_guard.trimmed_ids(
            guard_path=ROOT / freeze_a8.ONSET_GUARD, verdicts_path=verdicts_file),
        not_hafs=freeze_a8.exclusions.not_hafs_ids(verdicts_path=verdicts_file),
    )
    staged = freeze_a8.load_staged_clips(ROOT / freeze_a8.STAGED)
    registry = freeze_a8.exposure.load_registry(ROOT / freeze_a8.EXPOSURE_DIR)
    unseen = freeze_a8.exposure.unseen_violations(staged, registry)
    kept = [row for row in freeze_a8.read_jsonl(ROOT / freeze_a8.WORKLIST)
            if row["site_id"] in verdicts and row["site_id"] not in excluded
            and verdicts[row["site_id"]].heard != freeze_a8.UNCLEAR
            and row["audio_filename"] not in unseen]
    members: dict[str, list[dict]] = {name: [] for name in freeze_a8.LISTS}
    for row in kept:
        heard = verdicts[row["site_id"]].heard
        if row["mark"] == freeze_a8.SHADDAH:
            name = ("shaddah_as_prescribed" if heard == row["prescribed"]
                    else "shaddah_not_prescribed")
        else:
            name = "mushaf_letter" if heard == row["prescribed"] else "letter_swap"
        members[name].append(row)
    return kept, members


def registered_take_sites() -> list[dict]:
    """The registered #341 sites: the first ``g2.n_mid_word`` mid-word sites in file order and
    every final-wasl site; ``freeze_calc.g2_n`` over the take log says where the first run ends."""
    sites = jsonl("deliberate_sites")
    mid = [row for row in sites if row["stratum"] == "mid_word"]
    n = freeze_calc.g2_n(freeze_calc.read_take_log(path_of("deliberate_take_log")),
                         [row["site_id"] for row in mid])
    return mid[:n] + [row for row in sites if row["stratum"] == "final_wasl"]


def panel_inputs() -> tuple[dict, dict[str, str], dict[str, dict[str, bool]]]:
    """The truth-panel draw, the owner's heard mark per item, and per model (base, h448) whether
    the strict harness grade drops the item's prescribed mark (``freeze_calc.s1_population``'s
    rule, on the sizing rows at the pin)."""
    draw = json.loads(load_input("truth_panel_draw"))
    heard = {row["site_id"]: row["heard"] for row in jsonl("truth_panel_verdicts")}
    dial = json.loads(gzip.decompress(load_input("dial_manifest_base_look")))
    start_words = {item["key"]: int(item["start_word"]) for item in dial["items"]}
    panel_sites = clean_tlog_freeze._panel_sites(
        draw, jsonl("truth_panel_worklist"), jsonl("truth_panel_verdicts"), start_words)
    rows = substitution_sizing.read_words(path_of("substitution_sizing_words"))
    dropped = {"base": set(), "h448": set()}
    for row in rows:
        if row.get("scoring") == "strict" and row.get("model") in dropped:
            for slot in row.get("slot_outcomes", []):
                if slot.get("outcome") == "dropped":
                    dropped[row["model"]].add((row["key"], row["word"], slot.get("mark")))
    flags = {model: {site["id"]: (site["key"], site["word"], site["prescribed"]) in dropped[model]
                     for site in panel_sites} for model in dropped}
    return draw, heard, flags


def admitted_plant_pairs() -> list[str]:
    """The #379 pairs whose plant and decoy the owner admitted (the 7 of the pilot's 20)."""
    return sfx.admitted_plant_pairs()


# --- site files over those populations --------------------------------------------------------


class FakeGrades:
    """The PR 2 grade run's ``rows``, served from the synthetic confirm.1 grade fixtures."""

    def rows(self, key: GradeKey) -> list[dict]:
        return fx.make_rows(key.set, key.model, key.scoring, key.flag, key.stream)


def frozen_take_rows(model: str, take_sites: list, knobs: dict) -> list[dict]:
    """Synthetic takes over the real sites, each carrying the mark the frozen references
    (``deliberate_take_references``) prescribe there: the readout checks it (selfcheck r2 S2.2)."""
    frozen = {row["site_id"]: row["prescribed"] for row in jsonl("deliberate_take_references")}
    rows = [sfx.take_row(model, site, intent, i, knobs)
            for i, site in enumerate(take_sites) for intent in ("correct", "drop")]
    for row in rows:
        if row["committed"] == row["prescribed"]:
            row["committed"] = frozen[row["site_id"]]
        row["prescribed"] = frozen[row["site_id"]]
    return rows


def site_files() -> verdict_sites.Sites:
    """Synthetic decodes over the real ids, shaped as the committed inputs force."""
    kept, _ = a8_kept()
    work = {row["site_id"]: row for row in kept}
    h448_committed = {row["site_id"]: row["h448_committed"] for row in jsonl("ship_a_sites")}
    draw, _, dropped = panel_inputs()
    knobs = sfx.KNOBS
    key_rows = jsonl("look_mistake_key")
    take_sites = registered_take_sites()
    pairs = admitted_plant_pairs()
    rows, manifests = {}, {}
    for model in sfx.MODELS:
        def put(kind, value, model=model):
            key = verdict_sites.SiteKey(kind, model, "")
            rows[key] = value
            manifests[key] = ZERO_MANIFEST

        put("look_words", [sfx.look_word_row(model, row, i) for i, row in enumerate(key_rows)])
        put("takes", frozen_take_rows(model, take_sites, knobs))
        put("panel", [{
            "site_id": item["item_id"], "prescribed": item.get("prescribed"),
            "committed": None, "carrier_aligned": True, "harness_heard_at_site": None,
            "harness_dropped": dropped.get(model, {}).get(item["item_id"], False)}
            for item in draw["items"]])
        if model in sfx.FLAG_TASHKEEL_MODELS:
            put("flag_tashkeel", [])
        put("ship_a", [{
            "site_id": site, "carrier_aligned": True, "clip_sha256": row["audio_sha256"],
            "committed": (h448_committed.get(site) if model == "h448" else row["prescribed"])}
            for site, row in work.items()])
        put("plants", [{"pair_id": pair, "role": role, "graded": True,
                        "flagged": role == "plant" and i % 2 == 0, "margin": float(i)}
                       for i, pair in enumerate(pairs) for role in ("plant", "decoy")])
    for variant in sfx.VARIANTS:  # labels_sukun's reported tau_s decodes
        base = verdict_sites.SiteKey
        for kind in ("takes", "panel"):
            rows[base(kind, "labels_sukun", variant)] = list(
                rows[base(kind, "labels_sukun", "")])
            manifests[base(kind, "labels_sukun", variant)] = ZERO_MANIFEST
        rows[base("tau_s_words", "labels_sukun", variant)] = sfx.tau_s_word_rows(variant)
        manifests[base("tau_s_words", "labels_sukun", variant)] = ZERO_MANIFEST
    return verdict_sites.Sites(rows, manifests)


def compute(*, sites=None):
    """``verdict_site_rows.compute`` on the real record and inputs, with the synthetic decodes.
    No confirm.1 decode manifest exists to open, so ``confirm_1`` is ``None``: the rows that need
    one (S2, S3, X2, TAU_S_REPORTED) come back unavailable, naming confirm.1."""
    from training import verdict_site_rows

    universe = sorted({item["cluster"] for item in sfx.gating_items()})
    return verdict_site_rows.compute(
        FakeGrades(), RECORD, site_files() if sites is None else sites,
        verdict_stats.SetDraw(universe), load_input,
        x2_comparator=verdict_readout.X2_COMPARATOR,
        x2_ceiling_pts=verdict_readout.X2_CEILING_PTS, confirm_1=None)
