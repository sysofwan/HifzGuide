"""``SUKUN_MARK`` is defined once: it is ``tadabur.phoneme_vocab.SUKUN_CHAR`` (#361).

The sukun character was a literal in ``tashkeel_eval`` beside the vocabulary's own, so a change to
one could not reach the other. The name stays (``acceptance_stats`` and ``site_outcomes`` import
it); only its definition moves. Tests may keep their own literals.

Locked: later turns may add tests but never weaken or rewrite these.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tadabur.phoneme_vocab import SUKUN_CHAR
from training import tashkeel_eval

TOOLS = Path(__file__).resolve().parents[1]


def _bindings_of_sukun_mark(path: Path) -> list[ast.AST]:
    """The statements in one file that define the name ``SUKUN_MARK``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "SUKUN_MARK" for target in node.targets
        ):
            found.append(node)
        elif isinstance(node, ast.ImportFrom) and any(
            (alias.asname or alias.name) == "SUKUN_MARK" for alias in node.names
        ):
            found.append(node)
    return found


def test_sukun_mark_is_the_vocabularys_sukun_char():
    assert tashkeel_eval.SUKUN_MARK == SUKUN_CHAR == "\u0652"
    assert tashkeel_eval.EXPLICIT_MARKS == tashkeel_eval.SHORT_VOWELS | {SUKUN_CHAR}


def test_no_module_defines_the_sukun_mark_as_a_literal():
    literal_definitions = [
        f"{path.relative_to(TOOLS)}:{node.lineno}"
        for path in sorted(TOOLS.rglob("*.py"))
        if not path.name.startswith("test_") and ".venv" not in path.parts
        for node in _bindings_of_sukun_mark(path)
        if isinstance(node, ast.Assign) and not isinstance(node.value, ast.Name)
    ]

    assert literal_definitions == []

