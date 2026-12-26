"""Sol's review round 4, R4.1 and R4.2 (#348, PR 3a): ``brief.md`` "Sol r4" and
``reviewer-r4-findings.md``.

Contract this file pins
-----------------------
* **R4.1.** Every addition of a named path in the full reachable history is counted, not only
  those Git's default path-history simplification shows. Two branches from the same committed
  baseline add different bytes at the control manifest's path; the merge keeps the header's
  bytes, so Git's default log reports one addition and ``--full-history`` reports both. The
  refusal is a ``ValueError`` naming ``ancestor``.
* **R4.2.** Frame ``start_word`` and ``words`` are positive JSON integers, excluding booleans,
  validated before the margin window is built. A fractional, boolean, zero or string
  declaration is refused naming ``frame``.
"""

from __future__ import annotations

import pytest

from training import verdict_readout_site_fixtures as sfx

CONFIRM = sfx.confirm_1_path


# --- R4.1: additions hidden by Git's default history simplification are refused ----------------


def test_an_addition_hidden_by_git_history_simplification_is_refused(tmp_path):
    with pytest.raises(ValueError, match="ancestor"):
        sfx.readout(tmp_path, merge_adds=(CONFIRM("control"),))


# --- R4.2: start_word and words are positive JSON integers, not coerced -----------------------

BAD_FRAME_VALUES = (
    pytest.param(10.75, id="fraction"),
    pytest.param(True, id="boolean"),
    pytest.param(0, id="zero"),
    pytest.param("10", id="string"),
)


@pytest.mark.parametrize("field", ["start_word", "words"])
@pytest.mark.parametrize("value", BAD_FRAME_VALUES)
def test_an_invalid_frame_word_declaration_is_refused(tmp_path, field, value):
    def edit(rows):
        rows[0][field] = value

    with pytest.raises(ValueError, match="frame.*positive integer"):
        sfx.readout(tmp_path, frame_edit=edit)
