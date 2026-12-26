"""Public cable controls and committed history on Trainium."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.runtime import launcher
from neuron_sim.cable.core import step_cable
from neuron_sim.sim import Sim
from neuron_sim.cable.core import cable_step_state as schema
from tests.cable.core.test_step_cable_behaviour import XML, cases

pytestmark = pytest.mark.chip


def _step(sim, count, *, warm=True):
    sim.step()
    record, = (item for item in launcher.last_run()['steps'] if item['segment'] == 'cable_resident')
    assert record['uploads'] == record['bytes_in'] == 0
    if warm:
        assert sim.accounting()['host_copies'] == 0
    for path in ('cable_handoff', 'cable_step_entry'):
        calls = [item for item in record['launches'] if item['path'] == path]
        assert [item['nenv'] for item in calls] == [min(128, count - start) for start in range(0, count, 128)]
        assert all(item['executed'] == 'chip' and item['seconds'] > 0 for item in calls)


@pytest.fixture(scope='module', params=[1, 7, 129])
def trajectory(request):
    count = request.param
    sim = Sim(XML, count, 'trn')
    previous = None
    frames = []
    for frame, speed in enumerate((-0.125, -0.625, 1., -0.875)):
        target, controls = cases.inputs(count, min(frame, 2), previous)
        controls['speed'] = speed
        if frame == 1:
            target['length'][1::7] = 1.375
        expected = cases.reference(target, controls, previous)
        if not frame:
            cable = step_cable.enable(sim, target, cases.MATERIALS, **controls)
        else:
            target['length'][::7] = 1.375
            target['internal_extension'][::7] = 0
            target['position'][::7, :, 1:-1] = -9
            target['velocity'][::7, :, 1:-1] = 7
            target['tension'][:] = 91
            target['reaction'][:] = -22
            before = sim.accounting()['totals']
            cable.prepare(target, speed=speed, external_force=controls['external_force'])
            after = sim.accounting()['totals']
            assert after['bytes_out'] == before['bytes_out']
            rows = ((count + 127) // 128) * 128
            assert after['bytes_in'] - before['bytes_in'] == rows * (5 * (8 + 15 + 14) + 8) * 4
        with pytest.raises(RuntimeError, match='not advanced'):
            cable.read()
        _step(sim, count, warm=frame > 0)
        previous = cable.read()
        frames.append((previous, expected))
    return frames


@pytest.mark.parametrize('fields', [schema.BATCH, schema.READ_ONLY + ('moving',),
                                    ('actual_length', 'length', 'actual_change', 'work', 'no_response'),
                                    ('predicted_position', 'node_force', 'tension', 'reaction')])
def test_public_replay(trajectory, fields):
    for actual, expected in trajectory:
        cases.check(actual, expected, fields)


def test_history(trajectory):
    first, tight, loose, again = (actual for actual, _ in trajectory)
    equal(first['tension'][0], 0)
    assert np.all(tight['tension'][0] > 0)
    equal(loose['tension'][0], 0)
    assert np.all(again['tension'][0] > 0)
    equal(again['length'][0], loose['length'][0] + again['actual_change'][0])
    assert np.any(loose['internal_extension'][0] != tight['internal_extension'][0])
    equal(tight['velocity'][0, 0, -1, 2], 0.125)
    equal(tight['velocity'][0, 0, 0], 0)
    assert np.all(tight['reaction'][0, 0, 0] < 0) and np.all(tight['reaction'][0, 0, -1] > 0)
    if len(first['arc']) > 1:
        equal(tight['velocity'][3, 0, 0, 0], -0.125)
        equal(tight['length'][1], 1.375 - 0.625 * cases.DT)
    if len(first['arc']) > 128:
        assert not np.array_equal(again['position'][0], again['position'][128])


def test_bad_commits(trajectory):
    first, tight = trajectory[:2]
    actual, expected = tight
    faults = {'length': first[0]['length'], 'reaction': actual['reaction'][:, :, ::-1]}
    if len(actual['arc']) > 128:
        position = actual['position'].copy()
        position[128] = position[0]
        faults['position'] = position
    for field, wrong in faults.items():
        with pytest.raises(AssertionError):
            cases.check(actual | {field: wrong}, expected, (field,))


def test_control_only_without_readback():
    sim = Sim(XML, 1, 'trn')
    target, controls = cases.inputs(1, 0, None)
    cable = step_cable.enable(sim, target, cases.MATERIALS, **controls)
    _step(sim, 1, warm=False)
    bad = dict(target, endpoint_id=target['endpoint_id'][..., ::-1].copy())
    with pytest.raises(ValueError, match='endpoint mismatch'):
        cable.prepare(bad)
    with pytest.raises(ValueError, match='resident history'):
        cable.prepare(previous=target)
    cable.prepare(speed=-0.625)
    assert sim.accounting()['totals']['bytes_out'] == 0
    _step(sim, 1)
    expected = np.maximum(controls['min_length'], target['length'] + (controls['speed'] - 0.625) * cases.DT)
    actual = cable.read()
    equal(actual['length'], expected)
    actual['length'][:] = -1
    equal(cable.read()['length'], expected)
