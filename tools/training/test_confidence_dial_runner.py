"""The confidence dial's runner (#338): a manifest file in, the two readout files out.

``test_confidence_dial_sweep.py`` covers the tables from in-memory words; this exercises the
documented manifest schema (``training.confidence_dial_run``), ``--taus`` parsing, the sibling
markdown write, the model refusal, and the lineage guard on the manifest itself -- the text this
run reads from disk before anything is graded.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from muraja_harness.make_parity_fixtures import recited, words
from training import lineage
from training import muraja_policy as mp
from training import truth_baseline
from training.confidence_dial_run import DEFAULT_TAUS, main, run
from training.confidence_dial_sweep import manifest_items, sweep_report
from training.decoding import APP_CHECKS, SPANS, DecodeFingerprint

HARNESS = mp.Harness.locate(commit=mp.CURRENT_COMMIT)
needs_harness = pytest.mark.skipif(HARNESS is None, reason="the Muraja harness is not built here")
BASE_REF = truth_baseline.DEFAULT_MODELS["base"]


def _producer(model: str = "base") -> dict:
    """A base producer record, as ``training.confidence_dial_produce.produce`` writes one."""
    return {
        "model": model,
        "model_ref": BASE_REF,
        "identity": {"model_ref": BASE_REF, "hub_revision": "0123456789abcdef" * 2 + "01234567"},
        "fingerprints": {
            "checks": DecodeFingerprint(BASE_REF, APP_CHECKS, "bf16", 1, "cuda", True).as_dict(),
            "posteriors": DecodeFingerprint(BASE_REF, SPANS, "bf16", 1, "cuda", True).as_dict(),
        },
    }


def _manifest() -> dict:
    """The sweep's fixture items as the documented manifest: one clean, one planted mistake."""
    return {"producer": _producer(), "items": [
        {"key": "clean", "surah": 2, "ayah": 80, "start_word": 1,
         "checks": recited(words(1, 7)),
         "margins": {str(n): 0.1 for n in range(1, 8)},
         "audio_sha256": "0" * 64,
         "labels": [{"word": 3, "label": "correct", "source": "owner_panel", "weight": 2.0}]},
        {"key": "planted", "surah": 2, "ayah": 80, "start_word": 1,
         "checks": recited(words(1, 7, w3="تَمَسسنَ")),
         "margins": {**{str(n): 0.1 for n in range(1, 8)}, "3": 6.0},
         "audio_sha256": "1" * 64,
         "labels": [{"word": 3, "label": "mistake", "source": "planted", "weight": 1.0}]},
    ]}


def _written(tmp_path: Path) -> Path:
    path = tmp_path / "slice.json"
    path.write_text(json.dumps(_manifest(), ensure_ascii=False), encoding="utf-8")
    return path


def test_the_default_grid_starts_at_the_no_floor_baseline():
    assert DEFAULT_TAUS[0] == -math.inf
    assert all(math.isfinite(tau) for tau in DEFAULT_TAUS[1:])


def test_a_label_for_a_word_without_a_margin_is_refused():
    manifest = {"items": [{
        "key": "x", "surah": 2, "ayah": 80, "start_word": 1, "checks": [],
        "margins": {"1": 0.1},
        "labels": [{"word": 2, "label": "mistake", "source": "planted"}],
    }]}
    with pytest.raises(ValueError, match="no margin"):
        manifest_items(manifest)


def test_only_a_baseline_model_runs(tmp_path):
    with pytest.raises(ValueError, match="base|h448"):
        run(tmp_path / "missing.json", model="candidate", out=tmp_path / "out.json")


def test_the_manifest_is_lineage_checked_before_anything_is_graded(tmp_path):
    manifest = _manifest()
    manifest["items"][0]["key"] = lineage.FORBIDDEN_ALIASES[0]
    path = tmp_path / "slice.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "base.json"
    with pytest.raises(SystemExit):
        run(path, model="base", out=out)
    assert not out.exists()


@pytest.mark.parametrize("tau", [math.inf, math.nan])
def test_an_infinite_positive_or_nan_tau_is_refused(tau):
    with pytest.raises(ValueError, match="harness baseline"):
        sweep_report([], [tau], model="base", commit=mp.CURRENT_COMMIT)


def test_the_no_floor_baseline_is_written_as_json_null():
    report = sweep_report([], [-math.inf, 0.0], model="base", commit=mp.CURRENT_COMMIT)
    assert report["taus"] == [None, 0.0]
    assert [row["tau"] for row in report["rows"]] == []
    text = json.dumps(report, allow_nan=False)
    assert "null" in text


@needs_harness
def test_a_manifest_becomes_the_tau_tables_and_the_readout_page(tmp_path):
    path = _written(tmp_path)
    out = tmp_path / "reports" / "base.json"
    main([str(path), "--model", "base", "--out", str(out), "--taus=-inf,0,2"])

    report = json.loads(out.read_text(encoding="utf-8"))
    assert (report["model"], report["muraja_commit"]) == ("base", mp.CURRENT_COMMIT)
    assert report["taus"] == [None, 0.0, 2.0]
    assert len(report["rows"]) == 2 * 4 * 3  # two scorings, four fold sets, three τ values
    strict = next(row for row in report["rows"]
                  if (row["scoring"], row["fold"], row["tau"]) == ("strict", "none", None))
    assert (strict["flags"], strict["pages"]) == (1, 1)
    assert strict["catches"]["planted"]["caught"] == 1
    assert strict["false_flags"]["owner_panel"] == {"correct": 1, "flagged": 0, "rate": 0.0}

    text = out.with_suffix(".md").read_text(encoding="utf-8")
    assert text.index("strict") < text.index("shipped_default")
    assert "false flags" in text and "madd length" in text
    assert "−∞" in text
