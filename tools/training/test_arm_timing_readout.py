"""The committed #346 timing readout reproduces from the committed arm records.

The readout is a record, not hand-edited prose: every rate, CE/KL mean, step cap, weight and
clip count must be recomputable from the committed metrics and timing files.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from training import arm_timing_readout as readout

ROOT = Path(__file__).resolve().parent / "arm_timing" / "2026-12-18"


def _records(arm: str) -> list[dict]:
    path = ROOT / arm / "metrics.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_the_committed_readout_is_the_rendering_of_the_committed_records():
    assert readout.render_readout(ROOT) == (ROOT / "readout.md").read_text(encoding="utf-8")


def test_the_readout_numbers_match_the_raw_metrics_and_timing_files():
    control = readout.summarize_arm(ROOT / "control")
    labels = readout.summarize_arm(ROOT / "labels_sukun")
    labels_rows = _records("labels_sukun")
    window = [record for record in labels_rows if 100 <= record["step"] <= 200]

    assert control.rows_per_step == labels.rows_per_step == 9.07
    expected_cap = math.floor(0.9 * 149_543 / 9.07)
    assert control.step_cap == labels.step_cap == expected_cap == 14_838

    kl = sum(record["logit_loss"] for record in window) / len(window)
    pooled_ce = sum(record["sukun_ce_loss"] for record in window) / len(window)
    assert math.isclose(labels.window.logit_loss, kl)
    assert math.isclose(labels.window.pooled_ce, pooled_ce)
    assert math.isclose(control.window.logit_loss,
                        sum(record["logit_loss"] for record in _records("control")
                            if 100 <= record["step"] <= 200) / len(window))

    rule = readout.weight_rule(labels)
    assert math.isclose(rule.ratio, kl / pooled_ce)
    assert rule.one_sig_fig == 0.1
    assert rule.weight == 0.5

    assert control.clipped_steps == 0
    assert labels.clipped_steps == len(labels_rows) == 20
