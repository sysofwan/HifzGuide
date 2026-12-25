"""Every registered row of the clean-tlog verdict readout (#348, PR 2).

The ids and roles are derived from the owner-signed pre-registration (§5, §8) and amendment 1.
The readout must list every row here, computed or ``not_yet_available``; ``check_complete``
refuses a readout that omits a registry row or invents one.
"""

from __future__ import annotations

from collections import namedtuple

Row = namedtuple("Row", ("role", "section"))

_HURDLE = "prereg §5.2"
_REPORTED = "prereg §8"
_SHIP_RULE = "prereg §5.4"

ROWS: dict[str, Row] = {
    "H1": Row("headline", "prereg §5.1"),
    "H2": Row("reported", "prereg §5.1"),
    "H3": Row("reported", "prereg §5.1"),
    "H4": Row("feeds_rule_2c", "prereg §5.1"),
    "H5": Row("reported", "prereg §5.1"),

    **{f"G{n}": Row("guard", _HURDLE) for n in range(1, 10)},

    "X1": Row("ceiling", "prereg §5.3"),
    "X2": Row("ceiling", "prereg §5.3"),
    "S1": Row("ceiling", "prereg §5.3"),
    "S2": Row("reported", _REPORTED),
    "S3": Row("ceiling", "prereg §5.3"),
    "S4": Row("ceiling", "prereg §5.3"),

    "A3": Row("reported", "amendment 1 A3"),
    "A4": Row("reported", "amendment 1 A4"),
    "A8": Row("reported", "amendment 1 A8"),

    "DROP_RATES": Row("reported", _REPORTED),
    "GRADED_COVERAGE": Row("reported", _REPORTED),
    "H1_PER_1000_WORDS": Row("reported", _REPORTED),
    "PER_MARK": Row("reported", _REPORTED),
    "OP_CLASSES": Row("reported", _REPORTED),
    "PER_PAIR": Row("reported", _REPORTED),
    "HARAKA_AGREEMENT": Row("reported", _REPORTED),
    "RESIDUE_TRIGGERS": Row("reported", _REPORTED),
    "STILL_LEARNING": Row("reported", _REPORTED),
    "PLANTS": Row("reported", _REPORTED),
    "TAU_S_REPORTED": Row("reported", "prereg §3/§8"),
    "FINAL_WASL": Row("reported", _REPORTED),
    "NONE_STRATUM": Row("reported", _REPORTED),
    "CONFIRM_1_FRAME": Row("reported", _REPORTED),
    "TASHKEEL_CELL": Row("reported", "prereg §5.2"),

    "RULE_2": Row("rule", _SHIP_RULE),
    "RULE_3": Row("rule", _SHIP_RULE),
    "RULE_4": Row("rule", _SHIP_RULE),
    "RULE_5": Row("rule", _SHIP_RULE),
}


def check_complete(rows) -> None:
    """Raise ``ValueError`` naming every missing registry id and every unknown readout id."""
    missing = sorted(set(ROWS) - set(rows))
    unknown = sorted(set(rows) - set(ROWS))
    if not missing and not unknown:
        return
    parts = []
    if missing:
        parts.append(f"missing registry rows: {', '.join(missing)}")
    if unknown:
        parts.append(f"unknown rows: {', '.join(unknown)}")
    raise ValueError("; ".join(parts))
