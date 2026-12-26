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
from training.verdict_rows_common import _finite, _jsonl
from training.verdict_sites import Sites

_CONFIRM_1_ROWS = ("S2", "S3", "X2", "TAU_S_REPORTED")
_CONFIRM_1_REASON = (
    "waits for the confirm.1 decode manifests from #410 (the readout computes these rows "
    "from them)"
)


def compute(grades, record, sites: Sites, draw, load_input, *,
            x2_comparator: str, x2_ceiling_pts: float, confirm_1=None) -> tuple[dict, dict]:
    """Compute every site row and site-backed reported line; return ``(values, unavailable)``."""
    if confirm_1 is not None:
        load_input("quran_db")  # digest-checked before S2/S3/per-mark/X2 read the database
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
    panel_heard = {
        row["site_id"]: row.get("heard")
        for row in _jsonl(load_input("truth_panel_verdicts"))
    }

    values = {}
    values.update(verdict_rows_look.values(look_key_rows, verdicts, record, sites))
    values.update(verdict_rows_takes.values(record, sites, load_input))

    slot_values = verdict_rows_slots.values(
        record, sites, grades, draw, load_input, confirm_1=confirm_1
    )
    sukun_cells = slot_values.pop("_SUKUN_CELLS", None)
    values.update(slot_values)

    unavailable = {}
    if confirm_1 is None:
        for row_id in _CONFIRM_1_ROWS:
            unavailable[row_id] = _CONFIRM_1_REASON
    else:
        values["X2"] = verdict_rows_x2.values(
            record, sites, draw, load_input, x2_comparator, x2_ceiling_pts, confirm_1
        )

    a8_value, a8_reason = verdict_rows_a8.values(record, sites, load_input)
    if a8_value is None:
        unavailable["A8"] = a8_reason
    else:
        values["A8"] = a8_value

    values["PLANTS"] = verdict_rows_lines.plants(sites, record, load_input)
    values["PER_MARK"] = verdict_rows_lines.per_mark(
        sites, grades, panel_heard, look_verdict_rows, sukun_cells
    )
    values["OP_CLASSES"] = verdict_rows_lines.op_classes(grades, sites)
    values["PER_PAIR_CATCH"] = verdict_rows_look.catch_lines(
        look_key_rows, look_verdict_rows, record, sites
    )
    return _finite(values), unavailable
