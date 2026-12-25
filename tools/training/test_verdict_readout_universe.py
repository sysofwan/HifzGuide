"""Sol r1 R1.1: the readout binds the grade files to the frozen evaluation sets (#348), written
before the fix.

Locked: later turns may add tests but never weaken or rewrite these.

Contract this file pins
-----------------------
After the freeze check passes, ``verdict_readout.run`` reads the frozen inputs from the checkout
(``freeze_guard.REPO_ROOT`` / the record's ``inputs.<name>.path``), checks each file's SHA-256
against ``record["inputs"]`` and derives the expected universe:

* ``fresh_confirm_1_manifest``: one item per row, key ``"<split>:<shard_file>:<row>"``, cluster =
  the surah of ``assigned_label`` (``null`` = no ayah), gating = ``stratum == "gating"``;
* ``qdat_decodes_base``: one item per row (``key``), cluster = ``reciter`` (a string such as
  ``"s117"`` in the committed file, an int in some fixtures; any hashable cluster must work),
  ayah = ``surah_ayah``. The committed ``qdat/worklist.jsonl`` is the 343-site owner worklist and
  has no reciter, so it is not the population (see ``verdict_readout_fixtures`` docstring).

The graded item keys plus the declared ungradable keys must equal that universe exactly; every
grade row's ``cluster`` and ``gating`` must be its item's; each declared reason must be the item's
real one (``55:17``, ``90:8-10`` for any ayah 8 to 10 of surah 90, ``106:1-4``, ``no_ayah``); and an
item the rule names may not be graded. ``read_run`` keeps its signature and checks (the locked
grades tests); the universe check is the readout's. Every refusal is a ``ValueError`` whose message
contains: ``universe`` (a key missing from, or extra in, the grade files), ``ungradable`` (a
declaration that is false or missing its reason, or a rule item that is graded), ``cluster`` or
``gating`` (a field that is not the manifest's), the input's record name and ``sha256`` (a digest
mismatch), and the input's record name (a missing file). Before the freeze check passes nothing
opens ``confirm.1.jsonl``; the real one is never opened by anything.
"""

from __future__ import annotations

import copy

import pytest

from training import verdict_readout_fixtures as fx
from training import verdict_readout_oracle as o

CONFIRM = fx.CONFIRM_1
FIRST_CONFIRM_ITEM = f"{CONFIRM}:1:0"
FIRST_QDAT_ITEM = f"{fx.QDAT}:101:0"
NOT_GATING_ITEM = f"{CONFIRM}:2:4"


@pytest.fixture(autouse=True)
def sealed():
    with fx.watch_confirm_1() as opened:
        yield opened


@pytest.fixture(scope="module")
def default(tmp_path_factory):
    return fx.readout(tmp_path_factory.mktemp("universe"))


def _files(rows, set_name):
    return [key for key in rows if key[0] == set_name]


def drop_item(set_name, item):
    def edit(rows):
        for key in _files(rows, set_name):
            rows[key] = [row for row in rows[key] if row["key"] != item]
    return edit


def clone_item(set_name, source, new_key, cluster):
    def edit(rows):
        for key in _files(rows, set_name):
            clones = [{**copy.deepcopy(row), "key": new_key, "cluster": cluster}
                      for row in rows[key] if row["key"] == source]
            rows[key] = rows[key] + clones
    return edit


def set_field(set_name, item, field, value):
    def edit(rows):
        for key in _files(rows, set_name):
            for row in rows[key]:
                if row["key"] == item:
                    row[field] = value
    return edit


def declare(set_name, item, reason):
    return lambda header: header["ungradable"].append(
        {"set": set_name, "key": item, "reason": reason})


def both(*steps):
    def run(target):
        for step in steps:
            step(target)
    return run


def test_a_run_that_covers_the_frozen_universe_reads_only_the_checkouts_inputs(
        tmp_path, sealed):
    out = fx.readout(tmp_path)
    assert out["rows"]["H1"]["status"] == "computed"
    assert sealed and all(str(tmp_path) in path for path in sealed)


# --- an omission that every file shares --------------------------------------------------------


@pytest.mark.parametrize("set_name, item", [(CONFIRM, FIRST_CONFIRM_ITEM),
                                            (fx.QDAT, FIRST_QDAT_ITEM)])
def test_an_item_missing_from_every_grade_file_of_a_set_refuses_the_run(tmp_path, set_name, item):
    with pytest.raises(ValueError, match="universe"):
        fx.readout(tmp_path, edit=drop_item(set_name, item))


def test_a_not_gating_item_missing_from_every_file_is_refused_too(tmp_path):
    with pytest.raises(ValueError, match="universe"):
        fx.readout(tmp_path, edit=drop_item(CONFIRM, NOT_GATING_ITEM))


@pytest.mark.parametrize("set_name, source", [(CONFIRM, FIRST_CONFIRM_ITEM),
                                              (fx.QDAT, FIRST_QDAT_ITEM)])
def test_an_item_graded_in_every_file_but_absent_from_the_manifest_is_refused(
        tmp_path, set_name, source):
    edit = clone_item(set_name, source, f"{set_name}:9:0", 9)
    with pytest.raises(ValueError, match="universe"):
        fx.readout(tmp_path, edit=edit)


# --- declared exclusions must be true ----------------------------------------------------------


@pytest.mark.parametrize("reason", ["55:17", "90:8-10", "106:1-4", "no_ayah"])
def test_an_exclusion_declared_for_an_item_that_is_not_that_ayah_is_refused(tmp_path, reason):
    edit = drop_item(CONFIRM, FIRST_CONFIRM_ITEM)
    with pytest.raises(ValueError, match="ungradable"):
        fx.readout(tmp_path, edit=edit, header_edit=declare(CONFIRM, FIRST_CONFIRM_ITEM, reason))


@pytest.mark.parametrize("reason", sorted(fx.UNGRADABLE_ITEMS))
def test_an_item_the_rule_names_is_the_one_allowed_exclusion_with_its_real_reason(
        tmp_path, default, reason):
    item = fx.UNGRADABLE_ITEMS[reason]
    out = fx.readout(tmp_path, extra_items=[item],
                     header_edit=declare(CONFIRM, item["key"], reason))
    assert out["rows"]["H1"] == default["rows"]["H1"]


def test_a_qdat_item_the_rule_names_may_be_left_out_with_its_real_reason(tmp_path):
    item = fx.QDAT_UNGRADABLE_ITEM
    out = fx.readout(tmp_path, extra_items=[item],
                     header_edit=declare(fx.QDAT, item["key"], "55:17"))
    assert out["rows"]["G6"]["status"] == "computed"


def test_a_qdat_exclusion_with_another_reason_than_its_ayah_is_refused(tmp_path):
    item = fx.QDAT_UNGRADABLE_ITEM
    with pytest.raises(ValueError, match="ungradable"):
        fx.readout(tmp_path, extra_items=[item],
                   header_edit=declare(fx.QDAT, item["key"], "106:1-4"))


def test_a_rule_item_declared_with_the_wrong_reason_is_refused(tmp_path):
    item = fx.UNGRADABLE_ITEMS["55:17"]
    with pytest.raises(ValueError, match="ungradable"):
        fx.readout(tmp_path, extra_items=[item],
                   header_edit=declare(CONFIRM, item["key"], "106:1-4"))


def test_a_rule_item_left_out_without_a_declaration_is_an_undeclared_exclusion(tmp_path):
    with pytest.raises(ValueError, match="universe"):
        fx.readout(tmp_path, extra_items=[fx.UNGRADABLE_ITEMS["55:17"]])


@pytest.mark.parametrize("reason", sorted(fx.UNGRADABLE_ITEMS))
def test_an_item_the_rule_names_may_not_be_graded(tmp_path, reason):
    item = fx.UNGRADABLE_ITEMS[reason]
    edit = clone_item(CONFIRM, FIRST_CONFIRM_ITEM, item["key"], 55)
    with pytest.raises(ValueError, match="ungradable"):
        fx.readout(tmp_path, extra_items=[item], edit=edit)


# --- population fields shared by every file ----------------------------------------------------


@pytest.mark.parametrize("set_name, item, wrong", [(CONFIRM, FIRST_CONFIRM_ITEM, 2),
                                                   (fx.QDAT, FIRST_QDAT_ITEM, 102)])
def test_a_cluster_that_is_not_the_manifests_in_every_file_is_refused(
        tmp_path, set_name, item, wrong):
    with pytest.raises(ValueError, match="cluster"):
        fx.readout(tmp_path, edit=set_field(set_name, item, "cluster", wrong))


@pytest.mark.parametrize("item, wrong", [(NOT_GATING_ITEM, True), (FIRST_CONFIRM_ITEM, False)])
def test_a_gating_that_is_not_the_manifests_in_every_file_is_refused(tmp_path, item, wrong):
    with pytest.raises(ValueError, match="gating"):
        fx.readout(tmp_path, edit=set_field(CONFIRM, item, "gating", wrong))


# --- the inputs are the ones the freeze recorded -----------------------------------------------


@pytest.mark.parametrize("name", sorted(fx.FROZEN_INPUT_PATHS))
def test_an_input_that_changed_since_the_freeze_is_refused_by_name(tmp_path, name):
    with pytest.raises(ValueError) as refused:
        fx.readout(tmp_path, tamper=(name,))
    assert name in str(refused.value) and "sha256" in str(refused.value)


@pytest.mark.parametrize("name", sorted(fx.FROZEN_INPUT_PATHS))
def test_an_input_missing_from_the_checkout_is_refused_by_name(tmp_path, name):
    with pytest.raises(ValueError, match=name):
        fx.readout(tmp_path, remove=(name,))


@pytest.mark.parametrize("state", ["missing", "untracked", "edited"])
def test_before_a_completed_freeze_nothing_opens_the_confirm_1_manifest(tmp_path, state, sealed):
    with pytest.raises(SystemExit, match="clean-tlog-freeze"):
        fx.readout(tmp_path, state=state)
    assert sealed == []


# --- clusters are whatever the frozen files carry ----------------------------------------------


def test_string_reciters_like_the_committed_qdat_decodes_work_as_clusters(tmp_path):
    def rename(rows):
        for key in _files(rows, fx.QDAT):
            for row in rows[key]:
                row["cluster"] = f"s{row['cluster']}"

    out = fx.readout(tmp_path, edit=rename, string_reciters=True)
    renamed = fx.all_rows()
    rename(renamed)
    rows = {model: renamed[(fx.QDAT, model, "shipped_default", fx.SHIP_FLAG[model], "checks")]
            for model in ("h448", "control")}
    universe = o.universe_of(rows["h448"])
    assert universe[0] == "s101"
    graded = lambda r: float(r["graded"])  # noqa: E731
    cand, h448 = rows["control"], rows["h448"]
    reps = 1000 * (o.ratio_replicates(universe, o.by_cluster(cand, o.flags),
                                      o.by_cluster(cand, graded))
                   - o.ratio_replicates(universe, o.by_cluster(h448, o.flags),
                                        o.by_cluster(h448, graded)))
    got = out["rows"]["G6"]["value"]["candidates"]["control"]
    assert (got["lower"], got["upper"]) == pytest.approx(o.bounds(reps), rel=1e-9)
