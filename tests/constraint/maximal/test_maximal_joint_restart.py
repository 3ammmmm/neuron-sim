"""Identity and continuation checks against the ordered maximal-joint step sweep."""

import numpy as np
import pytest

from neuron_sim.constraint.maximal import maximal_joint_restart as restart
from neuron_sim.constraint.maximal.maximal_joint_step.static import BINDING, STAGES
from neuron_sim.constraint.maximal.maximal_joint_step import reference as maximal_joint_step
from tests.constraint.maximal.test_maximal_joint_step import STATE, _scene

IDS = ('arm', 'base', 'tool', 'root', 'tip')
ORDER = np.array([4, 2, 0, 3, 1])
NEW_IDS = tuple(IDS[index] for index in ORDER)


def _bits(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


def _advance(data):
    result = maximal_joint_step.run(**data)
    data.update({name: getattr(result, name) for name in STATE})
    return result


def _reorder(data):
    inverse = np.argsort(ORDER)
    target = data.copy()
    for name in (*STATE, 'fixed', 'kinematic', 'force', 'torque'):
        target[name] = data[name][:, ORDER]
    for name in ('mass', 'inertia'):
        target[name] = data[name][ORDER]
    target['joints'] = tuple(joint._replace(body_id=tuple(inverse[list(joint.body_id)])) for joint in data['joints'])
    return target


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv,branch', [(1, False), (7, True), (129, False)])
def test_resume(dtype, nenv, branch):
    data = _scene(dtype, nenv=nenv)
    if branch:
        first, second, third, last = data['joints']
        data['joints'] = first, second, third._replace(body_id=(2, 0)), last
    data['fixed'][::2, 3] = True
    data['kinematic'][1::2, 4] = True
    data['active'][::3, 1] = False
    _advance(data)
    _advance(data)
    saved = restart.save(IDS, data)
    target = _reorder(data)
    for name in STATE:
        target[name].fill(-5)
    target['active'] = ~data['active']
    restored = restart.restore(saved, NEW_IDS, target)
    assert tuple(restored) == STATE
    for name in STATE:
        _bits(restored[name], data[name][:, ORDER])
        assert not np.shares_memory(saved.state[name], data[name])
        assert not np.shares_memory(restored[name], saved.state[name])
        assert not np.shares_memory(restored[name], target[name])
        assert np.all(target[name] == -5)
    target.update(restored)
    data['active'] = target['active'].copy()
    for frame in range(3):
        data['active'][:, frame] = target['active'][:, frame] = True
        reference = _advance(data)
        result = _advance(target)
        for name in reference._fields:
            expected = getattr(reference, name)
            _bits(getattr(result, name), expected[:, ORDER] if name in STATE else expected)


@pytest.mark.parametrize('src,dst', [([128, 0, 128, 127], [3, 6, 1, 0]), ([], [])])
def test_partial(src, dst):
    source = _scene(np.float32, nenv=129)
    target = _reorder(_scene(np.float32))
    source['fixed'][128, 2] = True
    target['fixed'][[3, 1, 5], 1] = True
    source['omega'][0, 4, 0] = -0.
    saved = restart.save(IDS, source)
    expected = {}
    for name in STATE:
        expected[name] = target[name].copy()
        for old, new in zip(src, dst, strict=True):
            for slot, key in enumerate(NEW_IDS):
                expected[name][new, slot] = source[name][old, IDS.index(key)]
        source[name].fill(0)
    source['fixed'].fill(False)
    result = restart.restore(saved, NEW_IDS, target, src_ids=src, dst_ids=dst)
    for name in STATE:
        _bits(result[name], expected[name])
        assert not np.shares_memory(result[name], target[name])
    for actual, reference in zip(maximal_joint_step.run(**(target | result)),
                                 maximal_joint_step.run(**(target | expected)), strict=True):
        _bits(actual, reference)


def test_feedback_contract():
    data = _scene(np.float64, kinds=(), nenv=1)
    assert STAGES == ()
    assert restart.STATE == STATE == tuple(name for name in BINDING.writes if name in BINDING.reads)
    saved = restart.save([71], data)
    assert tuple(saved.state) == STATE
    result = restart.restore(saved, [71], data)
    for name in STATE:
        _bits(result[name], data[name])
    with pytest.raises(ValueError, match='history'):
        restart.save([71], data | {'impulse': maximal_joint_step.run(**data).impulse})


@pytest.mark.parametrize('change', ['reverse', 'reparent', 'kind', 'order', 'anchor', 'axis', 'reference'])
def test_incompatible_tree(change):
    data = _scene(np.float64)
    saved = restart.save(IDS, data)
    first, second, third, last = data['joints']
    if change == 'reverse':
        first = first._replace(body_id=(2, 3))
    elif change == 'reparent':
        third = third._replace(body_id=(2, 0))
    elif change == 'kind':
        first = first._replace(kind='fixed')
    elif change == 'order':
        second, third = third, second
    elif change == 'anchor':
        first.local_anchor[0, 1] += .25
    elif change == 'axis':
        second = second._replace(local_axis=(0, 0, 1))
    else:
        last = last._replace(ref_pos=(0, 0, 0))
    data['joints'] = first, second, third, last
    with pytest.raises(ValueError, match='topology'):
        restart.restore(saved, IDS, data)


@pytest.mark.parametrize('ends', [(0, 3), (0, 0), (1, 2), (1, -1), (1, 5), (True, 4)])
def test_not_forest(ends):
    data = _scene(np.float32)
    *prefix, last = data['joints']
    data['joints'] = (*prefix, last._replace(body_id=ends))
    with pytest.raises(ValueError):
        restart.save(IDS, data)


@pytest.mark.parametrize('field', ['fixed', 'kinematic', 'mass'])
def test_support(field):
    data = _scene(np.float32)
    saved = restart.save(IDS, data)
    target = _reorder(data)
    if field == 'mass':
        target[field][1] = 0
    else:
        target[field][3, 1] = True
    with pytest.raises(ValueError, match='support'):
        restart.restore(saved, NEW_IDS, target)


@pytest.mark.parametrize('ids', [IDS[:-1] + ('other',), IDS[:-1] + ('arm',), IDS[:-1] + (True,)])
def test_identity(ids):
    data = _scene(np.float32)
    with pytest.raises(ValueError):
        restart.restore(restart.save(IDS, data), ids, data)


@pytest.mark.parametrize('src,dst,error', [([0], [], ValueError), ([0, 1], [1, 1], ValueError),
                                           ([0, True], [1, 2], ValueError), ([1.], [2], ValueError),
                                           ([-1], [2], IndexError), ([0], [7], IndexError)])
def test_invalid_rows(src, dst, error):
    data = _scene(np.float32)
    with pytest.raises(error):
        restart.restore(restart.save(IDS, data), IDS, data, src_ids=src, dst_ids=dst)


@pytest.mark.parametrize('field', ['omega', 'xquat', 'impulse_history'])
def test_invalid_history(field):
    data = _scene(np.float32)
    saved = restart.save(IDS, data)
    saved.state[field] = data['velocity'][:, :-1]
    with pytest.raises(ValueError):
        restart.restore(saved, IDS, data)


@pytest.mark.parametrize('kind', ['point_line', 'cylindrical', 'universal', 'axis'])
def test_stateless_kinds(kind):
    """Every stateless kind of the ordered sweep is checkpointed with its normalized frames."""
    data = _scene(np.float64)
    *prefix, last = data['joints']
    data['joints'] = (*prefix, last._replace(kind=kind))
    saved = restart.save(IDS, data)
    assert saved.joints[-1][2] == kind
    target = _reorder(data)
    restored = restart.restore(saved, NEW_IDS, target)
    for name in STATE:
        _bits(restored[name], data[name][:, ORDER])
    other = 'cylindrical' if kind != 'cylindrical' else 'point_line'
    target['joints'] = (*target['joints'][:-1], target['joints'][-1]._replace(kind=other))
    with pytest.raises(ValueError, match='topology'):
        restart.restore(saved, NEW_IDS, target)


def test_body_params_by_identity():
    """Body indices in params (a gear's second joint) are compared by body identity, not by position."""
    data = _scene(np.float64)
    *prefix, last = data['joints']
    data['joints'] = (*prefix, last._replace(kind='gear', params={'pair': (1, 3), 'hinge': (True, True), 'ratio': 2.}))
    saved = restart.save(IDS, data)
    target = _reorder(data)
    inverse = np.argsort(ORDER)
    gear = target['joints'][-1]
    moved = gear._replace(params={'pair': tuple(int(index) for index in inverse[[1, 3]]), 'hinge': (True, True),
                                  'ratio': 2.})
    target['joints'] = (*target['joints'][:-1], moved)
    restored = restart.restore(saved, NEW_IDS, target)
    for name in STATE:
        _bits(restored[name], data[name][:, ORDER])
    target['joints'] = (*target['joints'][:-1], gear)
    with pytest.raises(ValueError, match='topology'):
        restart.restore(saved, NEW_IDS, target)


@pytest.mark.parametrize('kind,params,carried', [('screw', {'lead': .05}, 'angle'), ('latch', {}, 'locked'),
                                                 ('hinge', {'latch': True}, 'latch_target')])
def test_carried_state_refused(kind, params, carried):
    """A joint that carries state between steps is refused by name: the checkpoint would not hold it."""
    data = _scene(np.float64)
    first, *rest = data['joints']
    axes = ((1, .2, -.3), (1, .1, -.25)) if kind in ('hinge', 'screw') else first.local_axis
    data['joints'] = (first._replace(kind=kind, local_axis=axes, params=params), *rest)
    with pytest.raises(NotImplementedError, match=carried):
        restart.save(IDS, data)


@pytest.mark.parametrize('saved', [{'xpos': np.zeros((1, 5, 3))}, b'PK\x03\x04', 'checkpoint.npz', None])
def test_restore_refuses_what_is_not_a_snapshot(saved):
    """The dict or bytes of another restart tool, a path or None: a clear ValueError, not AttributeError."""
    data = _scene(np.float32)
    with pytest.raises(ValueError, match='Snapshot returned by save'):
        restart.restore(saved, IDS, data)


def test_a_diverged_row_comes_back_in_its_row():
    """A row that diverged before the save is restored as saved (NaN in place); the other rows are untouched."""
    data = _scene(np.float64)
    data['xpos'] = data['xpos'].copy()
    data['xpos'][0, 1] = np.nan
    saved = restart.save(IDS, data)
    restored = restart.restore(saved, IDS, data)
    for name in restart.STATE:
        np.testing.assert_array_equal(restored[name], data[name], err_msg=name)
    assert np.isnan(restored['xpos'][0, 1]).all()
