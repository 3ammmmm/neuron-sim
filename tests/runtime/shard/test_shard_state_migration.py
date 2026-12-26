from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.runtime import layout
from neuron_sim.runtime.shard.shard_state_migration import Shard, plan_migration

STATE = {
    "time", "qpos", "qvel", "act", "qacc_warmstart", "ctrl", "qfrc_applied",
    "xfrc_applied", "eq_active", "mocap_pos", "mocap_quat",
}


def _shards(batch):
    for core, ids in reversed(batch.items()):
        yield Shard(core, len(ids), [(ids[row], row) for row in reversed(range(len(ids)))])


def _check(plan, before, after, resets=(), fields=STATE):
    assert Counter(plan.fields) == Counter(fields)
    old = {(core, row): env for core, ids in before.items() for row, env in enumerate(ids)}
    new = {(core, row): env for core, ids in after.items() for row, env in enumerate(ids)}
    continuing = (set(old.values()) & set(new.values())) - set(resets)
    unread = set(old)
    unwritten = set(new)
    for transfer in plan.transfers:
        env = transfer.env_id
        source = transfer.source
        target = transfer.target
        assert source is not None or target is not None
        if source is not None:
            address = (source.core, source.local)
            assert address in unread
            unread.remove(address)
            assert old[address] == env
        if target is not None:
            address = (target.core, target.local)
            assert address in unwritten
            unwritten.remove(address)
            assert new[address] == env
        if env in continuing:
            assert source is not None and target is not None
            same = (source.core, source.local) == (target.core, target.local)
            assert transfer.action == ("keep" if same else "migrate")
        elif source is None:
            assert transfer.action == "initialize"
        else:
            assert target is None and transfer.action == "release"
    assert not unread and not unwritten


@pytest.mark.parametrize("count", [0, 1, 7, 127, 128, 129, 257])
@pytest.mark.parametrize("cores", [(1, 3), (4, 1)])
def test_reshard(count, cores):
    ids = np.arange(count, dtype=np.int64) * 1009 + 2**35
    shuffled = np.random.default_rng(1315).permutation(ids)
    initial, final = cores
    before = {2 * core: ids[core::initial] for core in range(initial)}
    after = {3 * core: shuffled[core::final] for core in range(final)}
    plan = plan_migration(_shards(before), _shards(after))
    _check(plan, before, after)


@pytest.mark.parametrize(("before", "after", "new", "reset"), [
    ({}, {}, [], []),
    ({}, {4: [3, 0]}, [0, 3], []),
    ({1: [10, 0]}, {}, [], []),
    ({7: [8, 3, 5]}, {7: [5, 8, 3]}, [], []),
    ({0: [9, 8], 3: [7]}, {0: [7, 8], 3: [9]}, [], []),
    ({0: [9, 8], 3: [7]}, {0: [9, 8], 3: [7]}, [], [8]),
    ({0: [9, 8], 3: [7, 2]}, {0: [9, 2], 4: [8, 1]}, [1], [8]),
])
def test_lifecycle(before, after, new, reset):
    plan = plan_migration(_shards(before), _shards(after), new_ids=new, reset_ids=reset)
    _check(plan, before, after, reset)


def test_declared_extension_without_reading_data(monkeypatch):
    def forbidden(*args):
        raise AssertionError("state access or shape resolution")

    extension = SimpleNamespace(FIELDS=(
        layout.FieldSpec("filter_history", (forbidden,), "real", "state", forbidden, forbidden),
        layout.FieldSpec("filter_scratch", (), "real", "acc", forbidden),
    ))
    modules = layout.extensions()
    monkeypatch.setattr(layout, "extensions", lambda: (*modules, extension))
    before, after = {1: [6]}, {5: [6]}
    plan = plan_migration(_shards(before), _shards(after))
    _check(plan, before, after, fields=STATE | {"filter_history"})


@pytest.mark.parametrize("side", ["before", "after"])
@pytest.mark.parametrize(("bad", "message"), [
    ([Shard(1, 1, [(0, 0)]), Shard(2, 1, [(0, 0)])], "duplicate env_id"),
    ([Shard(1, 2, [(8, 0), (8, 1)])], "duplicate env_id"),
    ([Shard(1, 2, [(8, 0), (9, 0)])], "duplicate slot"),
    ([Shard(1, 0, []), Shard(1, 0, [])], "duplicate core"),
    ([Shard(1, 2, [(0, 1)])], "missing live"),
    ([Shard(1, 1, [(0, 0), (0, 1)])], "padding"),
    ([Shard(1, 1, [(6, 127)])], "padding"),
    ([Shard(1, 0, [(0, 0)])], "padding"),
    ([Shard(-1, 0, [])], "negative core"),
    ([Shard(0, -1, [])], "negative nenv"),
    ([Shard(0, 1, [(-1, 0)])], "negative env_id"),
    ([Shard(0, 1, [(8, -1)])], "negative local"),
])
def test_invalid_map(side, bad, message):
    with pytest.raises(ValueError, match=message):
        plan_migration(**{"before": [], "after": [], side: bad})


@pytest.mark.parametrize("bad", [
    Shard(True, 0, []), Shard(0, 1.0, [(0, 0)]), Shard(0, 1, [(np.bool_(False), 0)]),
    Shard(0, 1, [(8, 0.0)]), Shard(0, 1, [("8", 0)]), Shard(0, 1, [(np.timedelta64(8, "ns"), 0)]),
])
def test_no_lossy_index_coercion(bad):
    with pytest.raises(TypeError, match="integer"):
        plan_migration([bad], [])


@pytest.mark.parametrize(("new", "reset", "message"), [
    ([], [], "missing source"), ([], [2], "missing source"),
    ([2, 2], [], "duplicate new"), ([2, 1], [], "new_ids"), ([2, 5], [], "new_ids"),
    ([2], [1, 1], "duplicate reset"), ([2], [2], "reset_ids"), ([2], [0], "reset_ids"),
    ([2], [11], "reset_ids"),
])
def test_invalid_lifecycle(new, reset, message):
    with pytest.raises(ValueError, match=message):
        plan_migration(_shards({0: [0, 1]}), _shards({0: [1, 2]}), new_ids=new, reset_ids=reset)


@pytest.mark.parametrize("fault", ["cross_wire", "duplicate_target", "qacc_warmstart", "act", "time"])
def test_checker_rejects_corruption(fault):
    before, after = {0: [16, 3]}, {2: [3, 16]}
    plan = plan_migration(_shards(before), _shards(after))
    _check(plan, before, after)
    first, second = plan.transfers
    if fault == "cross_wire":
        broken = replace(plan, transfers=(replace(first, source=second.source), replace(second, source=first.source)))
    elif fault == "duplicate_target":
        broken = replace(plan, transfers=(first, replace(second, target=first.target)))
    else:
        broken = replace(plan, fields=tuple(name for name in plan.fields if name != fault))
    with pytest.raises(AssertionError):
        _check(broken, before, after)
