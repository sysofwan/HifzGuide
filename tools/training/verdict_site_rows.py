"""The clean-tlog verdict readout's site rows and site-backed reported lines (#348, PR 3a).

Every computation here reads the committed site files (``training.verdict_sites``) and the
frozen inputs the freeze record binds for them; nothing decodes audio or loads a model. The
preregistered bars, margins, ceilings, k and cell names are read from the freeze record. Each
row family lives in its own module; ``compute`` coordinates them.
"""

from __future__ import annotations

from training import verdict_rows_a8
from training import verdict_rows_lines
from training import verdict_rows_look
from training import verdict_rows_slots
from training import verdict_rows_takes
from training import verdict_rows_x2
from training.verdict_rows_common import _finite, _json, _jsonl
from training.verdict_sites import Sites


def compute(grades, record, sites: Sites, draw, load_input, *,
            x2_comparator: str, x2_ceiling_pts: float) -> tuple[dict, dict]:
    """Compute every site row and site-backed reported line; return ``(values, unavailable)``."""
    look_key_rows = _jsonl(load_input("look_mistake_key"))
    look_verdict_rows = _jsonl(load_input("look_mistake_verdicts"))
    key_ids = {row["id"] for row in look_key_rows}
    verdicts = {}
    for row in look_verdict_rows:
        if row["id"] not in key_ids:
            raise ValueError(
                f"look_mistake verdict id {row['id']!r} is outside the key row ids"
            )
        verdicts[row["id"]] = row["verdict"]

    panel_draw = _json(load_input("truth_panel_draw"))
    panel_verdicts = _jsonl(load_input("truth_panel_verdicts"))
    panel_heard = {row["site_id"]: row["heard"] for row in panel_verdicts}

    values = {}
    values.update(verdict_rows_look.values(look_key_rows, verdicts, record, sites))
    values.update(verdict_rows_takes.values(record, sites, load_input))
    values.update(
        verdict_rows_slots.values(record, sites, grades, draw, panel_draw, panel_heard)
    )
    values["X2"] = verdict_rows_x2.values(
        record, sites, draw, x2_comparator, x2_ceiling_pts
    )

    a8_value, a8_reason = verdict_rows_a8.values(record, sites, load_input)
    unavailable = {}
    if a8_value is None:
        unavailable["A8"] = a8_reason
    else:
        values["A8"] = a8_value

    values["PLANTS"] = verdict_rows_lines.plants(sites)
    values["PER_MARK"] = verdict_rows_lines.per_mark(
        sites, grades, panel_heard, look_verdict_rows
    )
    return _finite(values), unavailable
