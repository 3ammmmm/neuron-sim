"""Check actual runtime counts separately from pixel correctness and warm-up."""

from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.render.core.batch_camera import host as batch_camera
from neuron_sim.runtime import launcher
from tests.support.cases import batch_camera_capability as camera
from tests.support import extension_case_runner as gate

pytestmark = pytest.mark.chip

SEGMENT = batch_camera.BINDING.segment


def single_launch(sample, nenv):
    steps = sample['plan']['steps']
    render = [step for step in steps if step['segment'] == SEGMENT]
    assert len(render) == 1
    events = render[0]['launches']
    assert sum(event['kernel'] == SEGMENT for event in events) == 1, 'expected one batch render'
    event, *commits = events
    assert event['kernel'] == event['path'] == SEGMENT and event['nenv'] == nenv
    fields = batch_camera.BINDING.writes if nenv % 128 else ()
    assert [(item['kernel'], item['path']) for item in commits] == [
        ('resident_splice', f'commit/{name}/0') for name in fields]
    launches = sample['accounting']['launches']
    assert sum(item['kernel'] == SEGMENT for item in launches) == 1
    assert len(launches) == len(sample['execute_seconds']) > 1
    assert sample['accounting']['host_copies'] == 0
    gate.check_step(sample, nenv, [SEGMENT])


@pytest.fixture(scope='module')
def trajectory():
    results = {}
    try:
        for case in camera.cases(SEGMENT, 19):
            sim, allocations = gate.warm_up(case)
            assert min(allocations.values()) > 0
            sim.reset()
            sim.write(**case['inputs'])
            frames = results[case['name']] = []
            entry = case['inputs']
            for frame in case['frames']:
                sim.write(**frame)
                expected, rules = case['reference'](entry)
                sample = gate.measure(sim, case['nenv'], case['segments'])
                single_launch(sample, case['nenv'])
                actual = sim.read(*case['outputs'])
                accounting = sim.accounting()
                assert accounting['copies']['out'] == len(actual)
                assert accounting['totals']['bytes_out'] == 128 * sum(value[0].nbytes for value in actual.values())
                gate.compare(actual, expected, rules, case['nenv'])
                check_public_run(sim, actual)
                frames.append((actual, expected, rules))
                entry = entry | {name: expected[name] for name in ('qpos', 'time')}
        yield results
    finally:
        launcher.set_recorder(None)


def check_public_run(sim, actual):
    from neuron_sim.runtime import device as _device

    _, session = _device._runtime()
    execute = type(session).execute
    calls = []

    def observe(runtime, *args, **kwargs):
        calls.append(args[0])
        return execute(runtime, *args, **kwargs)

    with patch.object(type(session), 'execute', observe):
        data, record = batch_camera.run(sim._model, sim._data, device='trn')
    assert data is sim._data and record['execution'] == 'chip' and len(calls) == 1
    assert record['uploads'] == record['bytes_in'] == 0
    assert [event['kernel'] for event in record['launches']] == [SEGMENT]
    for name, value in sim.read(*camera.IMAGES).items():
        np.testing.assert_array_equal(value, actual[name])


def test_dynamic_occlusion(trajectory):
    for plane, slope in zip(trajectory['plane'], trajectory['slope'], strict=True):
        ground, hill = plane[0], slope[0]
        ids = hill['raster_geomid']
        hidden = (ground['raster_geomid'] == 1) & (ids == 1)
        assert hidden.any(axis=(0, 2, 3)).all() and (ids == 2).any(axis=(0, 2, 3)).all()
        assert np.all(hill['raster_depth'][hidden] < ground['raster_depth'][hidden])
        assert np.all(hill['raster_normal'][hidden, 0] < 0)
        assert not np.array_equal(ids[:, 0], ids[:, 1]) and np.any(ids != ids[:1])
    sequence = np.stack([frame[0]['raster_geomid'] for frame in trajectory['slope']])
    assert np.any((sequence[:-1] == 2) & (sequence[1:] == 1))
    assert np.any((sequence[:-1] == 1) & (sequence[1:] == 2))


@pytest.mark.parametrize('field', camera.IMAGES)
def test_each_field_checked(trajectory, field):
    actual, expected, rules = trajectory['slope'][0]
    corrupted = actual[field].copy()
    corrupted[-1, -1, -1, -1] += 1
    with pytest.raises(ValueError, match=field):
        gate.compare(actual | {field: corrupted}, expected, rules, len(corrupted))


@pytest.mark.parametrize('fault', ['terrain', 'camera_order', 'stale', 'environment_order'])
def test_corrupt_image_rejected(trajectory, fault):
    actual, expected, rules = trajectory['slope'][1]
    corrupted = actual.copy()
    for name in camera.IMAGES:
        if fault == 'terrain':
            corrupted[name] = trajectory['plane'][1][0][name]
        elif fault == 'stale':
            corrupted[name] = trajectory['slope'][0][0][name]
        else:
            corrupted[name] = np.flip(actual[name], axis=1 if fault == 'camera_order' else 0)
    with pytest.raises(ValueError, match='raster_'):
        gate.compare(corrupted, expected, rules, len(actual['qpos']))
