"""``freeze_calc.read_take_decodes`` checks the reference rows as an exact set (#409), locked.

The merged reader validated every reference row it was given but skipped a row whose site is not
in the site list, and never noticed a site with no row or a site with two. A reference file is the
frozen grading key (principal r13 §3; one take reference per signed site), so the reader now
refuses all three with a ``ValueError`` naming the site: the reference ids must equal the site
list's ids, each exactly once.
"""

from __future__ import annotations

import hashlib

import pytest

from training import freeze_calc
from training import freeze_fixtures as fixtures

REFERENCE = "كَتَبَ"          # C1 = ك at index 0, prescribed fatha
SITES = [f"mid_word:1:{number}:0" for number in range(1, 4)]
TAKE_LOG = "a" * 64
REFERENCES = "c" * 64
SITE_LIST = "b" * 64


def _site(site_id: str) -> dict:
    return {"site_id": site_id, "site_word": REFERENCE, "site_index": 0, "word_index": 0,
            "window_start": 0}


def _reference(site_id: str) -> dict:
    return {"site_id": site_id, "reference": REFERENCE, "word_offsets": [0],
            "reference_index": 0, "prescribed": "fatha", "rule": "plain"}


def _world(references: list[dict]):
    """A base manifest that is exactly the kept takes of ``SITES``, and the reader's arguments."""
    items, kept = [], []
    for site_id in SITES:
        for intent in ("correct", "drop"):
            digest = hashlib.sha256(f"{site_id}|{intent}".encode()).hexdigest()
            items.append({"key": f"{site_id}#{intent}#1", "site_id": site_id, "intent": intent,
                          "take_n": 1, "wav_sha256": digest, "checks": []})
            kept.append({"site_id": site_id, "intent": intent, "take_n": 1, "kept": True,
                         "sha256": digest})
    manifest = {
        "producer": {"model": "base", "fingerprints": {},
                     "identity": {"hub_revision": fixtures.BASE_MODEL_REVISION}},
        "frame": {"source": "deliberate_takes", "takes": len(items), "take_log_sha256": TAKE_LOG,
                  "site_list_sha256": SITE_LIST, "references_sha256": REFERENCES},
        "items": items}
    return manifest, {"model": "base", "kept_takes": kept,
                      "sites": [_site(site_id) for site_id in SITES], "references": references,
                      "take_log_sha256": TAKE_LOG, "references_sha256": REFERENCES}


def _read(references: list[dict]):
    manifest, arguments = _world(references)
    return freeze_calc.read_take_decodes(manifest, **arguments)


def test_one_reference_row_per_site_is_read():
    assert len(_read([_reference(site_id) for site_id in SITES])) == 2 * len(SITES)


def test_a_site_with_two_reference_rows_is_refused_naming_it():
    references = [_reference(site_id) for site_id in SITES] + [_reference(SITES[1])]

    with pytest.raises(ValueError, match=SITES[1]):
        _read(references)


def test_a_site_with_no_reference_row_is_refused_naming_it():
    with pytest.raises(ValueError, match=SITES[2]):
        _read([_reference(site_id) for site_id in SITES[:2]])


def test_a_reference_row_for_a_site_that_is_not_listed_is_refused_naming_it():
    stranger = "mid_word:9:9:0"
    references = [_reference(site_id) for site_id in SITES] + [_reference(stranger)]

    with pytest.raises(ValueError, match=stranger):
        _read(references)
