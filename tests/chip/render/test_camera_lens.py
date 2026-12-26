from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.ops import registry
from neuron_sim.render.core.camera_lens import host as camera_lens
from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.render.core.camera_lens import reference as numpy_ref
from tests.support.cases import camera_lens_capability as lens
from tests.support import extension_case_runner as gate
from tests.support.segment_chip_measure import metrics

pytestmark = pytest.mark.chip

SEGMENTS = [binding.segment for binding in (lens.PROJECT, lens.INVERSE, lens.HITS)]


@pytest.fixture(scope='module', autouse=True)
def cleanup():
    modules = [('kernel', name) for name in SEGMENTS]
    added = set(modules) - registry._PROVIDED.keys()
    yield
    for name in added:
        registry._PROVIDED.pop(name, None)
    launcher.set_recorder(None)


@pytest.fixture(scope='module')
def run():
    measure = gate.measure
    samples = []
    simulations = []
    case = next(lens.cases('camera_lens', 19))

    def observe(sim, nenv, required):
        entry = sim.read('qpos', 'qvel', 'time', 'world_points', 'image_samples')
        result = measure(sim, nenv, required)
        samples.append((entry, sim.read(*case['outputs'])))
        simulations.append(sim)
        return result

    with patch.object(gate, 'measure', observe):
        report = gate.run('camera_lens', lens.__name__, seed=19)
    assert simulations[0] is not simulations[3]
    assert all(sim is simulations[index // 3 * 3] for index, sim in enumerate(simulations))
    return report, samples


def check_record(case, seed):
    source = next(lens.cases('camera_lens', seed))
    assert case['device'] == 'trn' and case['nenv'] == source['nenv']
    assert case['required_segments'] == SEGMENTS
    assert set(case['levels']) == {'3', '4'}
    inputs = source['inputs']
    assert case['input_sha256'] == {name: gate.digest(value) for name, value in inputs.items()}
    expected = []
    for samples in source['frames']:
        entry = inputs | samples
        reference, rules = lens.reference(entry)
        expected.append((entry, reference, rules))
        inputs = inputs | {name: reference[name] for name in ('qpos', 'time')}
    for level in case['levels'].values():
        assert min(level['warmup_allocations'].values()) > 0
        frames = level['frames']
        assert len(frames) == 3
        previous = {}
        for frame, (entry, reference, rules) in zip(frames, expected, strict=True):
            gate.check_step(frame, case['nenv'], SEGMENTS)
            for name, value in entry.items():
                assert frame['entry_sha256'][name] == gate.digest(value)
            for name, check in previous.items():
                assert frame['entry_sha256'][name] == check['actual_sha256']
            previous = frame['checks']
            launches = [event['kernel'] for event in frame['accounting']['launches']]
            assert [name for name in launches if name in SEGMENTS] == SEGMENTS
            assert frame['checks'].keys() == reference.keys() == set(source['outputs'])
            for name, value in reference.items():
                check = frame['checks'][name]
                assert check['shape'] == list(value.shape) and check['dtype'] == str(value.dtype)
                assert check['reference_sha256'] == gate.digest(value)
                assert check['kind'] == rules[name]['kind']
                if check['kind'] == 'exact':
                    assert check['mismatches'] == 0
                    assert check['actual_sha256'] == check['reference_sha256']
                else:
                    assert 0 <= check['max_ratio'] <= 1
        for field in ('qpos', 'time', 'world_points', 'image_samples'):
            assert len({frame['entry_sha256'][field] for frame in frames}) == len(frames)
    for left, right in zip(case['levels']['3']['frames'], case['levels']['4']['frames'], strict=True):
        assert left['entry_sha256'] == right['entry_sha256']


def test_live_record(run):
    report = run[0]
    assert report['capability'] == 'camera_lens' and report['seed'] == 19
    check_record(report['project_specific']['mixed_motion'], report['seed'])


def test_motion_and_closed_edges(run):
    initial = next(lens.cases('camera_lens', 19))['inputs']
    for index, (entry, actual) in enumerate(run[1]):
        frame = index % 3
        assert np.all(entry['time'] == frame / 4)
        np.testing.assert_array_equal(entry['qpos'], initial['qpos'] + frame / 4 * initial['qvel'])
        assert np.all(actual['point_valid'][:, :, 0] == 1)
        assert np.all(actual['image_xy'][:, :, 0] == [5.5, 3.5])
        assert np.all(actual['point_valid'][:, :, 2] == [0, 1])
        valid = np.roll(actual['pixel_valid'], -frame, axis=2)
        assert np.all(valid[:, :, 2] == 1)
        assert np.all(valid[:, :, 4] == [1, 0])
        assert np.all(valid[:, :, 5] == 0)
        assert np.all(actual['hit_id'][:, :, frame] == (1 if frame < 2 else 0))
        assert np.all(actual['hit_id'][actual['pixel_valid'] == 0] == -1)
        assert np.all(actual['origins'][:, :, frame, 0] == entry['qpos'][:, :1])


def test_boundary_coverage(run):
    for entry, actual in run[1]:
        delta = abs(entry['image_samples'] - [5.5, 3.5])
        rectangle = np.min([6, 4] - delta[:, 0], axis=-1)
        disk = 4 - np.linalg.norm(delta[:, 1], axis=-1)
        edges = np.count_nonzero(abs(np.stack((rectangle, disk))) < gate.EPS)
        horizons = np.count_nonzero(abs(entry['world_points'][..., 2] - 3) < gate.EPS)
        assert 0 < edges * 100 <= actual['pixel_valid'].size
        assert 0 < horizons * 100 <= actual['point_valid'].size
        assert np.all(actual['directions'][:, 1, :, 2][disk == 0] == 0)


def test_chip_hits_on_rounded_rays(run):
    model = mujoco.MjModel.from_xml_string(lens.XML)
    data = mujoco.MjData(model)
    floor, tolerance = metrics.Tolerances.load().lookup('ray', 'ray_dist', 'chip')
    for entry, actual in run[1]:
        expected = np.full(actual['hit_dist'].shape, -1., float)
        ids = np.full(expected.shape, -1, np.int32)
        for env, position in enumerate(entry['qpos']):
            data.qpos[:] = position
            mujoco.mj_forward(model, data)
            for camera, sample in np.argwhere(actual['pixel_valid'][env]):
                index = env, camera, sample
                expected[index] = mujoco.mj_ray(model, data, actual['origins'][index], actual['directions'][index],
                                                None, True, -1, ids[env, camera, sample:sample + 1])
        np.testing.assert_array_equal(actual['hit_id'], ids)
        assert np.max(abs(actual['hit_dist'] - expected) / (floor + abs(expected))) <= tolerance


@pytest.mark.parametrize('fault', ['swap', 'fovy', 'stale'])
def test_reject_bad_optics(fault):
    case = next(lens.cases('camera_lens', 11))
    entry = case['inputs'] | case['frames'][1]
    entry['qpos'] = entry['qpos'] + .25 * entry['qvel']
    expected, rules = lens.reference(entry)
    source = mujoco.MjModel.from_xml_string(lens.XML)
    if fault == 'fovy':
        source.cam_fovy[0] = 60
    states = []
    for position in (case['inputs'] if fault == 'stale' else entry)['qpos']:
        data = mujoco.MjData(source)
        data.qpos[:] = position
        mujoco.mj_forward(source, data)
        states.append(data)
    model = loader.put_model(source).cast(np.float32)
    batch = loader.put_data(source, states, model, np.float32)
    lenses = {0: lens.LENSES[1]} if fault == 'swap' else lens.LENSES
    projection = numpy_ref.project(model, batch, entry['world_points'], lenses)
    rays = numpy_ref.rays(model, batch, entry['image_samples'], lenses)
    for name, array in [('image_xy', projection.pixels),
                        ('origins', rays.ray_pnt) if fault == 'stale' else ('directions', rays.ray_vec)]:
        with pytest.raises(ValueError, match=name):
            gate.compare({name: array}, {name: expected[name]}, {name: rules[name]}, case['nenv'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_rounded_tie(dtype):
    source = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
        <camera resolution="12 8" pos="0 0 3"/>
        <geom size=".5" group="0" pos="0 0 1"/><geom size=".5" group="1" pos="0 0 1.00000001"/>
        <geom size=".5" group="2" pos="0 0 -1"/></worldbody></mujoco>''')
    source.geom_pos[:] = source.geom_pos.astype(dtype)
    data = mujoco.MjData(source)
    mujoco.mj_forward(source, data)
    model = loader.put_model(source).cast(dtype)
    batch = loader.put_data(source, [data], model, dtype)
    query, hits = camera_lens.trace(model, batch, [[[[5.5, 3.5]]]], {0: lens.LENSES[1]}, device='reference')
    origin, direction = query.ray_pnt[0, 0, 0], query.ray_vec[0, 0, 0]
    winner = np.empty(1, np.int32)
    closest = mujoco.mj_ray(source, data, origin, direction, None, True, -1, winner)
    legal = {int(winner[0])}
    if dtype == np.float32:
        for group in np.eye(6, dtype=np.uint8)[:3]:
            candidate = np.empty(1, np.int32)
            if mujoco.mj_ray(source, data, origin, direction, group, True, -1, candidate) == closest:
                legal.add(int(candidate[0]))
    assert legal == ({0, 1} if dtype == np.float32 else {1})
    assert hits.ray_geomid.item() in legal
    testing.assert_fields({'ray_dist': hits.ray_dist}, {'ray_dist': np.array([[closest]])}, 'ray', dtype=dtype)
