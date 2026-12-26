"""Independent identity and exact-copy checks for PBD attachment migration."""

from dataclasses import replace

import numpy as np
import pytest

from neuron_sim.coupling.pbd_rigid.pbd_coupling_shard import CouplingShard, migrate_coupling
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange.static import History
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange.reference import run

LINKS = {11: (10, 20, 80), 12: (10, 20, 80), 13: (10, 30, 90), 14: (20, 30, 90)}


def _batch(core, envs, links=(11, 12, 13), *, reorder=False, dtype=np.float32):
    env_id = np.array(envs, np.int64)
    link_id = np.array(links, np.int64)
    nodes = np.array([30, 10, 20] if reorder else [10, 20, 30])
    bodies = np.array([90, 80] if reorder else [80, 90])
    ends = np.array([LINKS[key] for key in links], np.int64).reshape(-1, 3)
    shape = (len(envs), len(links))
    weights = np.broadcast_to(np.array([.25, .75], dtype), (*shape, 2)).copy()
    if reorder:
        ends[:, :2] = ends[:, 1::-1].copy()
        weights = weights[..., ::-1].copy()
    tag = (100 * env_id[:, None] + link_id).astype(dtype)[..., None]
    history = History(link_id, np.zeros(shape, np.int64), ends[:, :2], ends[:, 2], weights,
                      np.zeros((*shape, 3), dtype), np.full(shape, .125, dtype), np.ones(shape, bool),
                      tag + np.arange(3, dtype=dtype))
    return CouplingShard(core, env_id, np.ones(len(envs), bool), nodes, bodies,
                         np.ones((len(envs), 3), bool), np.ones((len(envs), 2), bool), history,
                         np.ones(shape, bool), -tag - np.arange(6, dtype=dtype))


def _exact(actual, expected):
    expected = np.asarray(expected, dtype=actual.dtype)
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_endpoints_across_batches(count, dtype):
    envs = np.arange(count)
    before = [_batch(3, envs[::2], dtype=dtype), _batch(7, envs[1::2], dtype=dtype)]
    after = [_batch(core, envs[::-1][offset::3], (13, 11, 12), reorder=True, dtype=dtype)
             for offset, core in enumerate((7, 2, 3))]
    for batch in after:
        batch.history.multiplier.fill(np.nan)
        batch.reaction.fill(np.nan)
    move = migrate_coupling(before, after)
    for core, out in move.shards.items():
        back = move.reverse[core]
        _exact(back.bindings, [[1, 0], [1, 2], [1, 2]])
        _exact(back.body_id, [0, 1, 1])
        _exact(out.history.node_id, [[10, 30], [10, 20], [10, 20]])
        assert out.history.multiplier.dtype == out.reaction.dtype == dtype
        assert out.history.valid.all() and out.adopted.all()
        for row, env in enumerate(out.env_id):
            source, previous = (7 if env % 2 else 3), env // 2
            send = move.forward[source]
            for name, peers in [('node', [2, 0, 1]), ('rigid', [1, 0]), ('link', [2, 0, 1])]:
                for slot, peer in enumerate(peers):
                    _exact(getattr(back, name)[row, slot], [source, previous, peer])
                    _exact(getattr(send, name)[previous, peer], [core, row, slot])
            for slot, key in enumerate((13, 11, 12)):
                tag = 100 * env + key
                _exact(out.history.weights[row, slot], [.25, .75])
                _exact(out.history.multiplier[row, slot], [tag, tag + 1, tag + 2])
                _exact(out.reaction[row, slot], [-tag - axis for axis in range(6)])
    assert all(np.isnan(batch.history.multiplier).all() for batch in after)


@pytest.mark.parametrize('field', ['generation', 'weights', 'local_anchor', 'compliance', 'valid', 'old_valid'])
def test_partial_invalidation(field):
    old = _batch(4, [21, 22])
    new = _batch(5, [22, 21], (12, 13, 11))
    if field == 'old_valid':
        old.history.valid[1, 1] = False
    elif field == 'weights':
        new.history.weights[0, 0] = [.5, .5]
    elif field == 'valid':
        new.history.valid[0, 0] = False
    else:
        getattr(new.history, field)[0, 0] += 1
    move = migrate_coupling([old], [new])
    out = move.shards[5]
    _exact(out.history.valid, [[False, True, True], [True, True, True]])
    _exact(out.adopted, out.history.valid)
    _exact(move.forward[4].link[1, 1], [-1] * 3)
    _exact(move.reverse[5].link[0, 0], [-1] * 3)
    _exact(out.history.multiplier[0, 0], [0] * 3)
    _exact(out.reaction[0, 0], [0] * 6)
    _exact(out.history.multiplier[0, 2], [2211, 2212, 2213])
    _exact(out.reaction[1, 0], [-2112 - axis for axis in range(6)])


def test_rebind_body_or_node_and_replace_link():
    old = _batch(0, [5])
    new = _batch(1, [5], (11, 12, 14))
    new.history.rigid_id[0] = 90
    new.history.node_id[1, 1] = 30
    new.history.node_id[2] = [10, 30]
    move = migrate_coupling([old], [new])
    assert (move.forward[0].link == -1).all() and (move.reverse[1].link == -1).all()
    out = move.shards[1]
    assert not out.history.valid.any() and not out.adopted.any()
    assert not out.history.multiplier.any() and not out.reaction.any()


@pytest.mark.parametrize('remaining', [(), (12, 13)])
def test_release_then_reconnect(remaining):
    first = migrate_coupling([_batch(8, [6])], [_batch(2, [6], remaining)])
    _exact(first.forward[8].link[0, 0], [-1] * 3)
    second = migrate_coupling(first.shards.values(), [_batch(9, [6])])
    out = second.shards[9]
    _exact(out.history.valid[0], [False, bool(remaining), bool(remaining)])
    _exact(out.reaction[0, 0], [0] * 6)
    _exact(out.history.multiplier[0, 0], [0] * 3)


def test_inactive_birth_and_removed_environment():
    old = _batch(2, [3, 4, 5, 6])
    new = _batch(2, [7, 5, 4, 3])
    old.active[2] = new.active[2] = False
    move = migrate_coupling([old], [new])
    for name in ('node', 'rigid', 'link'):
        assert (getattr(move.forward[2], name)[1:] == -1).all()
        assert (getattr(move.reverse[2], name)[:3] == -1).all()
    out = move.shards[2]
    assert not out.history.valid[:3].any() and not out.adopted[:3].any()
    assert not out.history.multiplier[:3].any() and not out.reaction[:3].any()
    _exact(out.history.multiplier[3, 1], [312, 313, 314])


def test_fixed_node_and_invalid_endpoints():
    old = _batch(3, [1, 2, 3])
    new = _batch(5, [1, 2, 3], reorder=True)
    old.valid[1, 1] = False
    new.body_valid[2, 0] = False
    move = migrate_coupling([old], [new])
    back = move.reverse[5]
    inv_mass = np.array([0., 2., 3.])
    _exact(inv_mass[back.node[0, :, 2]], [3., 0., 2.])
    _exact(back.node[1, 2], [-1] * 3)
    _exact(move.forward[3].rigid[2, 1], [-1] * 3)
    _exact(move.shards[5].history.valid, [[True, True, True], [False, False, True], [True, True, False]])


def test_unadopted_reaction_does_not_clear_multiplier():
    old = _batch(1, [0])
    old.adopted[0, 1] = False
    old.reaction[0, 1] = np.nan
    old.reaction[0, 0] = -0.
    out = migrate_coupling([old], [_batch(3, [0], (12, 11))]).shards[3]
    _exact(out.adopted, [[False, True]])
    _exact(out.reaction[0, 0], [0] * 6)
    _exact(out.reaction[0, 1], [-0.] * 6)
    _exact(out.history.multiplier[0, 0], [12, 13, 14])
    assert out.history.valid.all()


def test_fixed_material_support_and_locked_body_exchange():
    old = _batch(6, [1], (11, 13))
    new = _batch(7, [1], (13, 11), reorder=True)
    new.history.compliance.fill(0)
    points = np.zeros((1, 3, 3), np.float32)
    center = np.array([[[2, 0, 0], [3, 0, 0]]], np.float32)
    quat = np.array([[[1, 0, 0, 0]] * 2], np.float32)
    frame = run(.5, points, points + 10, np.zeros((1, 3), np.float32), old.valid,
                center, quat, center, quat, np.array([[1, 0]], np.float32),
                np.zeros((1, 2, 3, 3), np.float32), old.body_valid, np.array([[0, 1], [0, 2]]),
                old.history.weights, np.array([0, 1]), old.history.local_anchor, new.history.compliance,
                old.history.valid, 1, old.node_id, old.rigid_id, old.history.link_id, old.history.generation)
    old.reaction[0, 0] = [-4, 0, 0, 0, 0, 0]
    out = migrate_coupling([replace(old, history=frame.history)], [new]).shards[7]
    _exact(out.history.valid, [[False, True]])
    _exact(out.adopted, [[False, True]])
    np.testing.assert_array_equal(out.history.multiplier, [[[0, 0, 0], [2, 0, 0]]])
    _exact(out.reaction, [[[0] * 6, [-4, 0, 0, 0, 0, 0]]])


def test_no_previous_or_no_reaction():
    new = _batch(1, [3])
    empty = migrate_coupling([], [new]).shards[1]
    assert not empty.history.valid.any() and not empty.adopted.any()
    old = replace(new, adopted=None, reaction=None)
    out = migrate_coupling([old], [new]).shards[1]
    assert out.history.valid.all() and not out.adopted.any() and not out.reaction.any()


@pytest.mark.parametrize('field', ['node_id', 'rigid_id', 'link_id', 'env_id'])
def test_duplicate_identity(field):
    old = _batch(1, [1, 2])
    ids = getattr(old.history if field == 'link_id' else old, field)
    ids[0] = ids[1]
    with pytest.raises(ValueError, match='duplicate'):
        migrate_coupling([old], [])


def test_ambiguous_location_and_unknown_endpoint():
    with pytest.raises(ValueError, match='duplicate env_id'):
        migrate_coupling([], [_batch(1, [2]), _batch(2, [2])])
    with pytest.raises(ValueError, match='duplicate core'):
        migrate_coupling([_batch(1, [1]), _batch(1, [2])], [])
    new = _batch(2, [3])
    new.history.node_id[1, 0] = 999
    with pytest.raises(ValueError, match='unknown endpoint'):
        migrate_coupling([], [new])
