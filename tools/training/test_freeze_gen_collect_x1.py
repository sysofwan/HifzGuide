"""X1's discordant count and the take-decode format's reader (#409 round 3; r28 §2, r13 §3, §4).

Contract this file pins (``training.freeze_calc``)
--------------------------------------------------
The take decodes are confidence-dial manifests (``producer``, ``frame``, ``items``), one per model,
with the realized references in ONE committed model-free file named by digest.

* Manifest ``items`` hold one entry per KEPT take: ``key`` (``<site_id>#<intent>#<take_n>``),
  ``site_id``, ``intent``, ``take_n``, ``audio_filename``, ``wav_sha256`` (the take-log row's
  ``sha256``: the WAV file's digest, named apart from the dial's ``audio_sha256``, which digests
  decoded samples), ``audio_samples``, ``surah``, ``ayah``, ``window_start``, ``window_end``
  (0-based Uthmani word indices, end exclusive) and ``checks`` (the streaming checks). ``frame``
  names ``source`` ``"deliberate_takes"``, ``take_log_sha256``, ``site_list_sha256``,
  ``references_sha256`` and ``takes``. A reference row is ``{site_id, reference,
  reference_index, prescribed, rule}`` (``rule`` is ``plain`` or ``next_word_cut``).
* ``read_take_decodes(manifest, *, model, kept_takes, sites, references, take_log_sha256,
  references_sha256) -> list[dict]`` validates ``manifest`` for ``model`` (``"base"`` or
  ``"h448"``) and returns its items. ``kept_takes`` are the take log's kept rows, ``sites`` the
  site-list rows (``site_id``, ``site_word``, ``site_index``) and ``references`` the reference
  rows. It refuses with ``ValueError`` naming the key, site or field: an item set that is not
  exactly the kept takes (a missing key, an extra key); a ``wav_sha256`` that is not the log row's;
  ``frame.take_log_sha256`` or ``frame.references_sha256`` that is not the loaded file's; a
  reference whose ``reference[reference_index]`` is not the site's ``site_word[site_index]`` or
  whose next character is not the ``prescribed`` haraka; and a producer identity that is not the
  signed model (base: ``hub_revision`` = the pinned Muaalem revision; h448:
  ``checkpoint_sha256`` = the pinned h448 digest).
* ``x1_discordant(base_items, h448_items, references, site_ids) -> int`` (r28 §2): over the kept
  ``drop`` takes of ``site_ids`` only (the first n ``mid_word`` sites), a take is *followed* by a
  model when its committed text (the hops of ``checks`` joined) leaves exactly the prescribed
  haraka on the site's carrier, read by ``training.site_outcomes``; an unaligned or wrong carrier,
  an empty slot, another haraka and ``MULTIPLE`` are not followed. The count is the takes exactly one
  model followed. ``correct`` takes and sites beyond ``site_ids`` never count.
"""

from __future__ import annotations

import copy
import hashlib

import pytest

from training import freeze_calc
from training import freeze_fixtures as fixtures

REFERENCE = "كَتَبَ"          # C1 = ك at index 0, prescribed fatha
FOLLOWED = REFERENCE
EMPTY = "كتَبَ"                # the haraka dropped: the carrier is aligned and empty
OTHER_HARAKA = "كُتَبَ"        # a different haraka on the carrier
UNALIGNED = "هُوَ"             # nothing of the reference is aligned
SITES = [f"mid_word:1:{n}:0" for n in range(1, 8)]


def _references() -> dict:
    return {site: {"site_id": site, "reference": REFERENCE, "word_offsets": [0],
                   "reference_index": 0, "prescribed": "fatha", "rule": "plain"} for site in SITES}


def _item(site: str, intent: str, text: str, take_n: int = 1) -> dict:
    return {"key": f"{site}#{intent}#{take_n}", "site_id": site, "intent": intent,
            "take_n": take_n, "audio_filename": f"{site.replace(':', '_')}_{intent}.wav",
            "wav_sha256": hashlib.sha256(f"{site}|{intent}".encode()).hexdigest(), "audio_samples": 48000,
            "surah": 1, "ayah": 1, "window_start": 0, "window_end": 1,
            "checks": [{"flush": True, "hop": text, "overlap": ""}]}


def _pair(texts: dict) -> tuple[list[dict], list[dict]]:
    """``{site: (base drop text, h448 drop text)}`` -> both models' items, correct takes included."""
    base, h448 = [], []
    for site, (base_text, h448_text) in texts.items():
        base += [_item(site, "correct", FOLLOWED), _item(site, "drop", base_text)]
        h448 += [_item(site, "correct", FOLLOWED), _item(site, "drop", h448_text)]
    return base, h448


def test_the_four_concordance_cases_and_the_garbled_ones_are_counted():
    texts = {SITES[0]: (FOLLOWED, FOLLOWED),        # both followed: concordant
             SITES[1]: (EMPTY, EMPTY),              # neither: concordant
             SITES[2]: (FOLLOWED, EMPTY),           # base only: discordant
             SITES[3]: (EMPTY, FOLLOWED),           # h448 only: discordant
             SITES[4]: (FOLLOWED, UNALIGNED),       # an unaligned carrier is not followed
             SITES[5]: (OTHER_HARAKA, FOLLOWED)}    # another haraka is not followed
    base, h448 = _pair(texts)

    assert freeze_calc.x1_discordant(base, h448, _references(), SITES[:6]) == 4


def test_only_the_prefix_sites_count():
    base, h448 = _pair({SITES[0]: (FOLLOWED, EMPTY), SITES[1]: (FOLLOWED, EMPTY),
                        SITES[2]: (FOLLOWED, EMPTY)})

    assert freeze_calc.x1_discordant(base, h448, _references(), SITES[:2]) == 2


def test_a_correct_take_never_counts():
    base = [_item(SITES[0], "correct", EMPTY), _item(SITES[0], "drop", EMPTY)]
    h448 = [_item(SITES[0], "correct", FOLLOWED), _item(SITES[0], "drop", EMPTY)]

    assert freeze_calc.x1_discordant(base, h448, _references(), SITES[:1]) == 0


def test_no_discordant_pair_gives_zero_and_x1_section_takes_it():
    base, h448 = _pair({SITES[0]: (FOLLOWED, FOLLOWED), SITES[1]: (EMPTY, EMPTY)})

    d = freeze_calc.x1_discordant(base, h448, _references(), SITES[:2])

    assert d == 0
    assert freeze_calc.x1_section(d)["k"] == 3


# --- the reader ------------------------------------------------------------------------------


def _model_world(model: str = "base"):
    sites = [{"site_id": site, "site_word": REFERENCE, "site_index": 0,
              "word_index": 0, "window_start": 0} for site in SITES[:3]]
    kept = []
    items = []
    for site in SITES[:3]:
        for intent in ("correct", "drop"):
            item = _item(site, intent, FOLLOWED)
            items.append(item)
            kept.append({"site_id": site, "intent": intent, "take_n": 1, "kept": True,
                         "sha256": item["wav_sha256"], "audio_filename": item["audio_filename"]})
    identity = ({"hub_revision": fixtures.BASE_MODEL_REVISION,
                 "model_ref": "obadx/muaalem-model-v3_2"} if model == "base"
                else {"checkpoint_sha256": fixtures.H448_SHA256, "model_ref": "h448"})
    manifest = {"producer": {"model": model, "identity": identity, "fingerprints": {}},
                "frame": {"source": "deliberate_takes", "takes": len(items),
                          "take_log_sha256": "a" * 64, "site_list_sha256": "b" * 64,
                          "references_sha256": "c" * 64},
                "items": items}
    references = [row for row in _references().values() if row["site_id"] in SITES[:3]]
    return manifest, {"model": model, "kept_takes": kept, "sites": sites,
                      "references": references, "take_log_sha256": "a" * 64,
                      "references_sha256": "c" * 64}


@pytest.mark.parametrize("model", ["base", "h448"])
def test_a_manifest_that_is_exactly_the_kept_takes_is_read(model):
    manifest, arguments = _model_world(model)

    items = freeze_calc.read_take_decodes(manifest, **arguments)

    assert sorted(item["key"] for item in items) == sorted(
        item["key"] for item in manifest["items"])


def test_a_missing_item_is_refused_naming_its_key():
    manifest, arguments = _model_world()
    gone = manifest["items"].pop(2)["key"]

    with pytest.raises(ValueError, match=gone):
        freeze_calc.read_take_decodes(manifest, **arguments)


def test_an_extra_item_is_refused_naming_its_key():
    manifest, arguments = _model_world()
    manifest["items"].append(_item(SITES[3], "drop", FOLLOWED))

    with pytest.raises(ValueError, match=SITES[3]):
        freeze_calc.read_take_decodes(manifest, **arguments)


def test_a_wav_digest_that_is_not_the_logs_is_refused_naming_the_key():
    manifest, arguments = _model_world()
    manifest["items"][1]["wav_sha256"] = "9" * 64

    with pytest.raises(ValueError, match=manifest["items"][1]["key"]):
        freeze_calc.read_take_decodes(manifest, **arguments)


@pytest.mark.parametrize("field", ["take_log_sha256", "references_sha256"])
def test_a_frame_digest_that_is_not_the_loaded_files_is_refused(field):
    manifest, arguments = _model_world()
    manifest["frame"][field] = "e" * 64

    with pytest.raises(ValueError, match=field):
        freeze_calc.read_take_decodes(manifest, **arguments)


def test_a_reference_index_on_another_letter_is_refused_naming_the_site():
    manifest, arguments = _model_world()
    arguments["references"][1] = {**arguments["references"][1], "reference_index": 2}

    with pytest.raises(ValueError, match=SITES[1]):
        freeze_calc.read_take_decodes(manifest, **arguments)


def test_a_prescribed_haraka_that_is_not_the_next_character_is_refused_naming_the_site():
    manifest, arguments = _model_world()
    arguments["references"][2] = {**arguments["references"][2], "prescribed": "kasra"}

    with pytest.raises(ValueError, match=SITES[2]):
        freeze_calc.read_take_decodes(manifest, **arguments)


@pytest.mark.parametrize("model", ["base", "h448"])
def test_a_producer_that_is_not_the_signed_model_is_refused(model):
    manifest, arguments = _model_world(model)
    identity = manifest["producer"]["identity"]
    key = "hub_revision" if model == "base" else "checkpoint_sha256"
    identity[key] = "0" * len(identity[key])

    with pytest.raises(ValueError, match="identity"):
        freeze_calc.read_take_decodes(manifest, **arguments)


def test_the_reader_does_not_change_its_arguments():
    manifest, arguments = _model_world()
    before = copy.deepcopy((manifest, arguments))

    freeze_calc.read_take_decodes(manifest, **arguments)

    assert (manifest, arguments) == before
