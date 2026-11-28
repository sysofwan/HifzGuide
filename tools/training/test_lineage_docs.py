"""ADR 0014 records the lineage the guard enforces; ADR-0011 points at its amendment (#334)."""

from __future__ import annotations

from pathlib import Path

from training import lineage

ADR_DIR = Path(__file__).resolve().parents[2] / "docs" / "adr"
H448 = "eadc3f7504653cf4f88f4fb77482e1eb0f307e786ca5844d54ad72bc5483aa7a"
MUAALEM_REVISION = "01a1ef9fbe40d144ef845101e89ff924aed3fef5"


def _adr_0014() -> str:
    (path,) = ADR_DIR.glob("0014-*.md")
    return path.read_text(encoding="utf-8")


def test_the_adr_lists_every_forbidden_sha_the_guard_enforces():
    text = _adr_0014()
    assert [sha for sha in lineage.FORBIDDEN_SHA256 if sha not in text] == []


def test_the_adr_names_the_allowed_lineage_and_the_forbidden_families():
    text = _adr_0014()
    for allowed in (H448, MUAALEM_REVISION, "w2v-bert-2.0"):
        assert allowed in text, allowed
    for forbidden in ("C95", "r2_candidate_ema", "r3", "mini-v2", "v1.0.8", "benchmark"):
        assert forbidden in text, forbidden


def test_the_adr_says_why_legacy_records_are_out_of_the_guards_scope():
    text = _adr_0014()
    for name in ("provenance.json", "run_config.json", "models.json"):
        assert name in text, name


def test_adr_0011_points_at_the_amendment_and_states_it():
    text = (ADR_DIR / "0011-transcription-fidelity-and-tashkeel-abstention.md").read_text(
        encoding="utf-8")
    assert "0014" in text
    assert "omission" in text.lower() and "substitution" in text.lower()
