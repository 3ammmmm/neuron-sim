"""Independent geometry, state isolation and resident public-step regressions."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from neuron_sim.contact.convex_ccd.shape_query.host import shape_query
from tests.support.cases import shape_query_capability as casts
from tests.contact.convex_ccd.test_shape_query import cases, check_geometry
from tests.support import extension_case_runner as gate

pytestmark = pytest.mark.chip


@pytest.fixture(scope='module')
def scenes():
    yield {case['name']: case for case in casts.cases('shape_query', 19)}
    launcher.set_recorder(None)


def _tie_frame(case, pos):
    frame = {name: value.copy() for name, value in case['frames'][0].items()}
    frame['start'][:] = 0
    frame['start'][:, :1] = pos
    frame['displacement'][:] = 0
    return frame


def _check_query(case, entry, actual, dtype):
    expected = case['reference'].query(entry, dtype, selected=actual['geom'])
    for name in casts.BINDING.writes:
        if expected[name].dtype.kind == 'f':
            bound = gate.EPS if dtype == np.float32 else 1.e-12
            np.testing.assert_allclose(actual[name], expected[name], rtol=bound, atol=bound, err_msg=name)
        else:
            np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)


@pytest.mark.parametrize('kind', casts.SHAPES)
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_host_frames(scenes, kind, dtype):
    case = scenes[kind]
    mjm = case['reference'].mjm
    model = loader.put_model(mjm).cast(dtype)
    states = [mujoco.MjData(mjm) for _ in range(case['nenv'])]
    for row, data in enumerate(states):
        data.qpos[:] = case['inputs']['qpos'][row]
        data.qvel[:] = case['inputs']['qvel'][row]
    for index in range(len(case['frames']) + 1):
        pos = np.array([data.qpos for data in states], dtype)
        frame = case['frames'][index] if index < len(case['frames']) else _tie_frame(case, pos)
        for data in states:
            mujoco.mj_fwdPosition(mjm, data)
        snapshot = SimpleNamespace(geom_xpos=np.array([data.geom_xpos for data in states], dtype),
                                   geom_xmat=np.array([data.geom_xmat for data in states], dtype))
        before = {name: value.copy() for name, value in vars(snapshot).items()}
        result = shape_query(model, snapshot, 0, **frame)
        _check_query(case, dict(qpos=pos, **frame), vars(result), dtype)
        for name, array in before.items():
            np.testing.assert_array_equal(getattr(snapshot, name), array)
        for data in states:
            mujoco.mj_step(mjm, data)


def test_resident_sequences(scenes):
    mjm, state, model, data, inputs, _ = cases('convex', 129, np.float32)
    result = shape_query(model, data, 4, inputs.start, inputs.rotation, inputs.displacement,
                         candidates=[3, 2, 1, 0, 4, 1], device='trn')
    check_geometry(mjm, state, inputs, result)
    for case in scenes.values():
        model = loader.put_model(case['reference'].mjm).cast(np.float32)
        sim, allocations = gate.warm_up(case)
        assert allocations['bytes'] > 0
        sim.reset()
        sim.write(**case['inputs'])
        states = [mujoco.MjData(case['reference'].mjm) for _ in range(case['nenv'])]
        for row, data in enumerate(states):
            data.qpos[:] = case['inputs']['qpos'][row]
            data.qvel[:] = case['inputs']['qvel'][row]
        sets = []
        for index in range(len(case['frames']) + 1):
            entry = sim.read(*casts.MOTION)
            frame = (case['frames'][index] if index < len(case['frames']) else _tie_frame(case, entry['qpos']))
            sim.write(**frame)
            sample = gate.measure(sim, case['nenv'], case['segments'])
            assert sample['accounting']['copies'] == {'in': 0, 'out': 0}
            segment = next(step for step in sample['plan']['steps'] if step['segment'] == 'shape_query')
            assert any(event.get('path') == 'shape_query' for event in segment['launches'])
            actual = sim.read(*case['outputs'])
            _check_query(case, entry | frame, actual, np.float32)
            snapshot = SimpleNamespace(**sim.read('geom_xpos', 'geom_xmat'))
            replay = shape_query(model, snapshot, 0, **frame, device='trn')
            _check_query(case, entry | frame, vars(replay), np.float32)
            sets.append(actual['overlaps'])
            for data in states:
                mujoco.mj_step(case['reference'].mjm, data)
            for name in casts.MOTION:
                baseline = np.array([getattr(data, name) for data in states], np.float32)
                np.testing.assert_array_equal(actual[name], baseline, err_msg=name)
        assert all(np.any(left != right) for left, right in zip(sets[:-1], sets[1:], strict=True))
        assert np.all(actual['count'] == 2)
        del sim


def test_tied_identity_requires_matching_normal(scenes):
    case = scenes['sphere']
    pos = case['inputs']['qpos']
    entry = dict(qpos=pos, **_tie_frame(case, pos))
    alternative = case['reference'].query(entry, np.float32, selected=np.full(len(pos), 2))
    assert np.all(alternative['geom'] == 2)
    _check_query(case, entry, alternative, np.float32)
    with pytest.raises(AssertionError, match='geom'):
        _check_query(case, entry, alternative, np.float64)
    alternative['geom'][:] = 1
    with pytest.raises(AssertionError, match='normal'):
        _check_query(case, entry, alternative, np.float32)


@pytest.mark.parametrize(('fault', 'field'), [('stale', 'overlaps'), ('endpoints', 'hit'), ('later', 'geom'),
                                             ('motion', 'qvel')])
def test_reject_corrupt_frame(scenes, fault, field):
    case = scenes['sphere']
    reference = case['reference']
    entry = case['inputs'] | case['frames'][0]
    actual, _ = reference(entry)
    entry = entry | case['frames'][1] | {'qpos': actual['qpos']}
    expected, rules = reference(entry)
    broken = {name: value.copy() for name, value in expected.items()}
    if fault == 'stale':
        broken['overlaps'] = actual['overlaps']
    elif fault == 'motion':
        broken['qvel'] *= -1
    elif fault == 'endpoints':
        through = expected['geom'] == 3
        assert through.any() and np.all(expected['fraction'][through] > 0)
        broken['hit'][through] = False
    else:
        forward = (expected['geom'] == 2) & (expected['fraction'] > 0)
        assert forward.any()
        broken['geom'][forward] = 1
    with pytest.raises(ValueError, match=field):
        gate.compare(broken, expected, rules, case['nenv'])
