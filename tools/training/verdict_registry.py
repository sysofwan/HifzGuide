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


#: Required sub-lines inside a computed row's ``value`` (Sol r1 R1.3): the signed bars the dial
#: moves, the invariant bars, and the reported lines each row must carry.
SUBLINES: dict[str, tuple[str, ...]] = {
    "H1": ("candidates", "dial"),
    "G4": ("candidates", "dial"),
    "G5": ("candidates", "dial"),
    "G6": ("candidates", "dial"),
    "G3": ("candidates", "models", "invariant_across_dial"),
    "G8": ("candidates", "models", "displayed", "invariant_across_dial"),
    "G9": ("candidates", "models", "displayed", "invariant_across_dial"),
    "H4": ("candidates", "models"),
    "PER_PAIR": ("models", "catch_label", "unavailable"),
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


def check_sublines(rows) -> None:
    """Raise ``ValueError`` naming ``ID.subline`` for every computed row missing a required
    sub-line, unless the row's ``value["deferred"]`` names it."""
    problems = []
    for row_id, names in SUBLINES.items():
        row = rows.get(row_id)
        if not isinstance(row, dict) or row.get("status") != "computed":
            continue
        value = row.get("value")
        if not isinstance(value, dict):
            problems.extend(f"{row_id}.{name}" for name in names)
            continue
        deferred = value.get("deferred", ())
        if not isinstance(deferred, (list, tuple, set)):
            deferred = ()
        deferred = set(deferred)
        for name in names:
            if name not in value and name not in deferred:
                problems.append(f"{row_id}.{name}")
    per_pair = rows.get("PER_PAIR")
    if isinstance(per_pair, dict) and per_pair.get("status") == "computed":
        value = per_pair.get("value")
        value = value if isinstance(value, dict) else {}
        # Without sites.json the catch side is a top-level string naming what it waits for;
        # with sites it is per model (R1.8).
        if "catch" not in value:
            models = value.get("models")
            if not isinstance(models, dict):
                problems.append("PER_PAIR.catch")
            else:
                for model in sorted(models):
                    entry = models[model]
                    if not isinstance(entry, dict) or "catch" not in entry:
                        problems.append(f"PER_PAIR.{model}.catch")
    if problems:
        raise ValueError(f"missing required sub-lines: {', '.join(problems)}")
