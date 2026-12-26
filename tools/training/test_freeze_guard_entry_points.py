"""Every decode entry point is classified against the clean-tlog freeze guard (#348), fail closed.

``training.freeze_guard`` refuses a #346 arm on an evaluation set until ``docs/clean-tlog-freeze.md``
is committed. The refusal is only as good as its coverage, so this test reads the source: every
non-test module under ``tools/`` that loads a model for decoding (``Decoder.load``, ``Decoder(...)``,
``load_student_from_checkpoint``, ``load_decoders``) must, in each such call, either pass
``evaluation_set=`` (the shared check runs before weights load) or be listed in
:data:`NOT_EVALUATION` with the reason it cannot reach a #345 evaluation set (fresh.look,
fresh.confirm.*, truth panel, look mistakes, deliberate takes, qdat, probe pairs, ship_a_clips).

A new decode entry point therefore fails here until someone reviews it. Reading the source is
GPU-free and needs no torch.

Contract this file pins
-----------------------
* The modules in :data:`MUST_GUARD` pass ``evaluation_set=`` in every decode call: they open an
  evaluation set and take an arbitrary model reference.
* Every other decode call sits in a module listed in :data:`NOT_EVALUATION`, whose entries are
  reviewed (a reason each) and may not go stale (the module must still make a decode call).
* A literal ``evaluation_set="<name>"`` names one of ``freeze_guard.EVALUATION_SETS``.
* ``Decoder.load`` refuses a #346 arm that is given no ``evaluation_set``, with no exception
  (principal r11 §1, reviewer r1 R1.2): there is no ``non_evaluation`` parameter, and no call or
  definition under ``tools/`` mentions one. The Ship A clips (A8's four lists, all 526 of
  ``ship_a/worklist.jsonl``) are an evaluation set, so ``truth_baseline``, ``haraka_gap`` and
  ``pool_stream`` pass ``evaluation_set="ship_a_clips"``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1]

#: The calls that load a model for decoding. ``Decoder.load`` is matched by attribute on a name
#: ``Decoder``; the rest by the called name.
DECODE_CALLS = ("Decoder.load", "Decoder", "load_student_from_checkpoint", "load_decoders")

#: Modules that decode an evaluation set with a caller-chosen model: every decode call passes
#: ``evaluation_set=``.
MUST_GUARD = (
    "tadabur/truth_panel_xcheck.py",    # the #340 truth panel, h448 or any --checkpoint
    "training/confidence_dial_fresh.py",  # fresh.look
    "training/confirm_decode.py",       # fresh.confirm.1: base and h448 only (#410, PR A)
    "training/take_decode.py",          # deliberate takes (#409): base and h448 now, arms in #410
    "training/nonpro_decode.py",        # qdat (and the other non-professional corpora)
    "training/aug_readout_decode.py",   # qdat among #95's readout sets
    "training/external_decode.py",      # load_decoders: the funnel the corpora's decodes share
    "training/haraka_gap.py",           # Ship A clips (A8) through the pool's segments
    "training/truth_baseline.py",       # Ship A's truth sites and word sample (A8 clips)
    "tadabur/pool_stream.py",           # Ship A's clips (A8) through the pool's stream protocol
)

#: Decode calls that cannot reach an evaluation set, by module, with why. Reviewed: adding a
#: module here is a claim that none of the #345 evaluation sets can be its input.
NOT_EVALUATION = {
    "export_student_coreml.py": "CoreML export of a checkpoint; decodes no audio",
    "verify_student_export.py": "parity of an export against its torch student on synthetic input",
    "training/publish_hf.py": "writes a hub stage from a checkpoint; decodes no evaluation audio",
    "training/decoding.py": "the loader itself; Decoder.load runs the guard before this call",
    "training/distill_eval.py": "student-vs-teacher agreement on held-out Tadabur validation clips",
    "training/distill_gate.py": "training-time gate on held-out Tadabur validation clips",
    "training/edit_decomposition.py": "diagnostic on held-out Tadabur validation clips",
    "training/window_position.py": "diagnostic on held-out Tadabur validation clips",
    "training/decode_evalset.py": "the teacher decode of the old Tadabur held-out clip set",
    "training/nonpro_gap_decode.py": "#159's Tadabur dev clips; the loader's default base/h448",
    "training/shaddah_probe_run.py": "mining-pool audio (#86)",
    "training/tashkeel_eval.py": "Tadabur windows of the training labels (#10)",
    "training/mini_flags.py": "an earlier round's confirm population, hub model only (reporting)",
    "training/qud_decode.py": "the QUD pilot mushafs, base and h448 only",
    "training/consonant_baseline.py": "an earlier round's qother half, one pinned baseline",
    "tadabur/tlog_eval_decode.py": "old look/confirm tranches; every checkpoint is pinned by "
                                   "SHA-256 in a round spec, so an unpinned arm cannot be named",
    "tadabur/mining_pool.py": "mining-pool staging with the base teacher",
    "tadabur/onset_guard.py": "mining-pool sites, base teacher",
    "tadabur/plant_v2_redecode.py": "plant renders, base teacher at a hard-wired reference",
    "tadabur/resegment.py": "re-staged mining clips, base teacher",
    "tadabur/sealed_panel.py": "#89's old sealed panel, base teacher",
    "tadabur/ship_a_mining.py": "Ship A mining pool, h448 and base; refuses any other checkpoint",
    "tadabur/synthetic_edits.py": "synthetic edits of mining clips, base teacher",
    "tadabur/tlog_ident_decode.py": "whole-clip identification, base teacher at its pinned commit",
}


#: The loader names importable from each module leaf; an alias is resolved to the canonical name.
LOADER_IMPORTS = {
    "decoding": {"Decoder": "Decoder",
                 "load_student_from_checkpoint": "load_student_from_checkpoint"},
    "external_decode": {"load_decoders": "load_decoders"},
}


def _import_aliases(tree: ast.AST) -> dict[str, str]:
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            module = node.module.rsplit(".", 1)[-1]
            for alias in node.names:
                canonical = LOADER_IMPORTS.get(module, {}).get(alias.name)
                if canonical:
                    aliases[alias.asname or alias.name] = canonical
    return aliases


def _call_name(call: ast.Call, aliases: dict[str, str] | None = None) -> str | None:
    aliases = aliases or {}
    func = call.func
    if isinstance(func, ast.Name):
        return aliases.get(func.id, func.id)
    if isinstance(func, ast.Attribute):
        owner = func.value
        if isinstance(owner, ast.Name):
            owner_name = aliases.get(owner.id, owner.id)
        else:
            owner_name = getattr(owner, "attr", None)
        if func.attr == "load" and owner_name == "Decoder":
            return "Decoder.load"
        return aliases.get(func.attr, func.attr)
    return None


def _reference_name(node: ast.AST, aliases: dict[str, str]) -> str | None:
    if isinstance(node, ast.Name):
        canonical = aliases.get(node.id, node.id)
        return canonical if canonical in DECODE_CALLS else None
    if isinstance(node, ast.Attribute):
        owner = node.value
        if isinstance(owner, ast.Name):
            owner_name = aliases.get(owner.id, owner.id)
        else:
            owner_name = getattr(owner, "attr", None)
        if node.attr == "load" and owner_name == "Decoder":
            return "Decoder.load"
        if node.attr in DECODE_CALLS:
            return aliases.get(node.attr, node.attr)
        if node.attr == "Decoder":
            return "Decoder"
    return None


def _func_ids(node: ast.AST) -> set[int]:
    ids = {id(node)}
    if isinstance(node, ast.Attribute) and isinstance(node.value, (ast.Name, ast.Attribute)):
        ids |= _func_ids(node.value)
    return ids


def _annotation_ids(tree: ast.AST) -> set[int]:
    annotations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.arg):
            annotations.append(node.annotation)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            annotations.append(node.returns)
        elif isinstance(node, ast.AnnAssign):
            annotations.append(node.annotation)
    return {id(child) for annotation in annotations if annotation is not None
            for child in ast.walk(annotation)}


def _references_in_tree(tree: ast.AST) -> list[ast.AST]:
    aliases = _import_aliases(tree)
    calls = _calls_in_tree(tree)
    exempt = set().union(*(_func_ids(call.func) for call in calls)) if calls else set()
    exempt |= _annotation_ids(tree)
    return [node for node in ast.walk(tree)
            if _reference_name(node, aliases) in DECODE_CALLS and id(node) not in exempt]


def _calls_in_tree(tree: ast.AST) -> list[ast.Call]:
    aliases = _import_aliases(tree)
    return [node for node in ast.walk(tree)
            if isinstance(node, ast.Call) and _call_name(node, aliases) in DECODE_CALLS]


def decode_calls_in_source(source: str) -> list[ast.Call]:
    return _calls_in_tree(ast.parse(source))


def decode_references_in_source(source: str) -> list[ast.AST]:
    return _references_in_tree(ast.parse(source))


def decode_calls() -> dict[str, list[ast.Call]]:
    """Each non-test module's decode calls, keyed by its path relative to ``tools/``."""
    found: dict[str, list[ast.Call]] = {}
    for path in sorted(TOOLS.rglob("*.py")):
        relative = path.relative_to(TOOLS).as_posix()
        if path.name.startswith("test_") or path.name == "conftest.py" or ".venv" in relative:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=relative)
        calls = _calls_in_tree(tree)
        if calls:
            found[relative] = calls
    return found


def loader_references() -> dict[str, list[ast.AST]]:
    """Loader references outside a direct decode call, keyed by module path."""
    found: dict[str, list[ast.AST]] = {}
    for path in sorted(TOOLS.rglob("*.py")):
        relative = path.relative_to(TOOLS).as_posix()
        if path.name.startswith("test_") or path.name == "conftest.py" or ".venv" in relative:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=relative)
        references = _references_in_tree(tree)
        if references:
            found[relative] = references
    return found


def _passes_evaluation_set(call: ast.Call) -> bool:
    for keyword in call.keywords:
        if keyword.arg != "evaluation_set":
            continue
        value = keyword.value
        if isinstance(value, ast.Constant) and value.value is None:
            continue
        return True
    return False


def test_a_literal_evaluation_set_none_is_not_a_guarded_call():
    call = ast.parse("Decoder.load(ref, evaluation_set=None)").body[0].value
    assert not _passes_evaluation_set(call)


@pytest.mark.parametrize("source, canonical", [
    ("from training.decoding import Decoder as StudentDecoder\n"
     "StudentDecoder.load('checkpoint.pt')\n", "Decoder.load"),
    ("from training.external_decode import load_decoders as ld\n"
     "ld('identity', {})\n", "load_decoders"),
])
def test_an_aliased_loader_without_evaluation_set_is_detected(source, canonical):
    tree = ast.parse(source)
    calls = decode_calls_in_source(source)
    assert len(calls) == 1
    assert _call_name(calls[0], _import_aliases(tree)) == canonical
    assert not _passes_evaluation_set(calls[0])


def test_an_assigned_loader_reference_is_unclassified():
    source = ("from training.decoding import Decoder\n"
              "load_model = Decoder.load\n"
              "load_model('checkpoint.pt')\n")
    references = decode_references_in_source(source)
    assert references
    assert "Decoder.load" in {_reference_name(node, _import_aliases(ast.parse(source)))
                              for node in references}


def test_every_decode_call_is_guarded_or_reviewed_as_not_reaching_an_evaluation_set():
    unclassified = [
        f"{module}:{call.lineno}: {_call_name(call)} passes no evaluation_set= and the module "
        "is not in NOT_EVALUATION"
        for module, calls in decode_calls().items() if module not in NOT_EVALUATION
        for call in calls if not _passes_evaluation_set(call)
    ]
    unclassified += [
        f"{module}:{reference.lineno}: loader reference is not a direct call and the module "
        "is not in NOT_EVALUATION"
        for module, references in loader_references().items() if module not in NOT_EVALUATION
        for reference in references
    ]
    assert not unclassified, (
        "decode entry points the freeze guard has not classified; pass evaluation_set= or add "
        "the module to NOT_EVALUATION with a reason\n" + "\n".join(unclassified))


@pytest.mark.parametrize("module", MUST_GUARD)
def test_a_module_that_decodes_an_evaluation_set_passes_it_in_every_decode_call(module):
    calls = decode_calls().get(module)
    assert calls, f"{module} no longer makes a decode call; update MUST_GUARD"
    unguarded = [call.lineno for call in calls if not _passes_evaluation_set(call)]
    assert not unguarded, f"{module}: decode calls without evaluation_set= at lines {unguarded}"


def test_the_reviewed_list_names_only_modules_that_still_decode():
    calls = decode_calls()
    stale = sorted(module for module in NOT_EVALUATION if module not in calls)
    assert not stale, f"NOT_EVALUATION lists modules with no decode call: {stale}"
    assert all(reason.strip() for reason in NOT_EVALUATION.values())
    assert not set(MUST_GUARD) & set(NOT_EVALUATION)


def test_a_literal_evaluation_set_names_one_the_guard_knows():
    from training import freeze_guard

    literals = {
        (module, call.lineno): keyword.value.value
        for module, calls in decode_calls().items() for call in calls
        for keyword in call.keywords
        if keyword.arg == "evaluation_set" and isinstance(keyword.value, ast.Constant)
        and keyword.value.value is not None
    }
    unknown = {where: name for where, name in literals.items()
               if name not in freeze_guard.EVALUATION_SETS}
    assert not unknown, f"evaluation_set literals the guard does not know: {unknown}"


def test_pool_stream_decodes_the_ship_a_clips_under_that_name():
    """A8's engine opens the 526 Ship A clips, so its one decode call names that set."""
    names = {
        keyword.value.value
        for call in decode_calls()["tadabur/pool_stream.py"] for keyword in call.keywords
        if keyword.arg == "evaluation_set" and isinstance(keyword.value, ast.Constant)
    }
    assert names == {"ship_a_clips"}


def test_the_confirm_1_producer_decodes_under_that_name_and_no_other():
    """#410's first PR decodes the sealed verdict slice for the two baselines; its one loader
    names ``fresh.confirm.1`` (the guard then needs the committed freeze, even for a baseline)."""
    names = {
        keyword.value.value
        for call in decode_calls()["training/confirm_decode.py"] for keyword in call.keywords
        if keyword.arg == "evaluation_set" and isinstance(keyword.value, ast.Constant)
    }
    assert names == {"fresh.confirm.1"}


def _non_evaluation_names(tree: ast.AST) -> list[int]:
    """Lines of a keyword argument, a parameter or a ``**``-forwarded dict key named ``non_evaluation``."""
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "non_evaluation":
            lines.append(node.value.lineno)
        elif isinstance(node, ast.arg) and node.arg == "non_evaluation":
            lines.append(node.lineno)
        elif isinstance(node, ast.Constant) and node.value == "non_evaluation":
            lines.append(node.lineno)
    return lines


def test_a_non_evaluation_name_is_detected_as_a_keyword_a_parameter_or_a_dict_key():
    for source in ("Decoder.load(ref, non_evaluation='gate')",
                   "def load(ref, *, non_evaluation=None): pass",
                   "Decoder.load(ref, **{'non_evaluation': 'gate'})"):
        assert _non_evaluation_names(ast.parse(source)), source


def test_nothing_under_tools_offers_or_passes_a_non_evaluation_reason():
    offenders = []
    for path in sorted(TOOLS.rglob("*.py")):
        relative = path.relative_to(TOOLS).as_posix()
        if path.name.startswith("test_") or path.name == "conftest.py" or ".venv" in relative:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=relative)
        offenders += [f"{relative}:{line}" for line in _non_evaluation_names(tree)]
    assert not offenders, f"the loader has no non-evaluation exception: {offenders}"


@pytest.mark.parametrize("module", ["training/truth_baseline.py", "training/haraka_gap.py"])
def test_a_tool_that_reaches_the_ship_a_clips_decodes_them_under_that_name(module):
    """Both decode A8's clips with a caller-chosen model; they pass ``ship_a_clips`` rather
    than check an identity themselves (brief, R1.2)."""
    assert module in MUST_GUARD
    names = {
        keyword.value.value
        for call in decode_calls()[module] for keyword in call.keywords
        if keyword.arg == "evaluation_set" and isinstance(keyword.value, ast.Constant)
    }
    assert names == {"ship_a_clips"}
