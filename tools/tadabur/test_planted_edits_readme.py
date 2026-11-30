"""The planted edits' README must document a command that serves the plants and nothing else (#343).

``tashkeel_audit_ui --edit-check`` queues the default session worklist
(``listening_session/worklist.jsonl``) ahead of the edit-check items, and writes its review
notes beside #88's, unless it is told otherwise. The blind listen is of the plants alone, on
its own port, with its own verdicts and review files, so the README's page command has to say
so, and the README must point at ``planted_edits select`` (not at an issue that selects
nothing) for the eval half's clips. The README's command is parsed with the page's own
argument parser, so a flag the page does not know fails here.
"""

from __future__ import annotations

import re
import shlex
from argparse import Namespace
from pathlib import Path

from tadabur import tashkeel_audit_ui
from tadabur.tashkeel_audit_ui import build_parser

README = Path(__file__).parent / "planted_edits" / "README.md"
MODULE = "tadabur.tashkeel_audit_ui"


def _page_args() -> Namespace:
    """The arguments of the README's ``python -m tadabur.tashkeel_audit_ui`` command, with its
    ``<placeholder>`` paths as one token each."""
    text = README.read_text(encoding="utf-8")
    commands = [line for block in re.findall(r"```bash\n(.*?)```", text, re.S)
                for line in block.replace("\\\n", " ").splitlines() if MODULE in line]
    assert len(commands) == 1, f"the README shows {len(commands)} commands that start the page"
    tokens = shlex.split(re.sub(r"<[^>]*>", "PLACEHOLDER", commands[0]))
    return build_parser().parse_args(tokens[tokens.index(MODULE) + 1:])


def test_the_page_command_serves_the_planted_items_alone():
    args = _page_args()
    assert args.edit_check is not None and args.edit_check.name == "blind_check.jsonl"
    assert args.edit_check.parent.name == "planted_edits"
    assert args.edit_words is not None and args.edit_words.name == "words.json"
    assert args.keep_edit_order
    assert args.worklist is not None, "without --worklist the session's own rows are queued first"


def test_the_page_command_keeps_its_verdicts_and_review_notes_out_of_the_session_files():
    args = _page_args()
    assert args.verdicts is not None and args.verdicts != tashkeel_audit_ui.VERDICTS_PATH
    assert args.review is not None and args.review != tashkeel_audit_ui.REVIEW_PATH


def test_the_page_command_is_reachable_from_the_lan_on_its_own_port():
    args = _page_args()
    assert args.host == "0.0.0.0"
    assert args.port == 8003  # 8000-8002 are the listening page, the #340 panel and S5's fallback


def test_the_readme_names_planted_edits_select_for_the_eval_clips_not_an_unrelated_issue():
    text = README.read_text(encoding="utf-8")
    assert "planted_edits select" in text
    assert not [line for line in text.splitlines() if "#345" in line and "selection" in line]
