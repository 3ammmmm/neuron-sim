import mujoco as mj
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from neuron_sim.sensors.core.range_scan import host as range_scan
from tests.support import fixtures as testing
from tests.support.cases import range_scan_capability as scan
from tests.support import extension_case_runner as gate

pytestmark = pytest.mark.chip


def test_chip_queries():
    try:
        check_resident_frames()
    finally:
        launcher.set_recorder(None)
    check_public_snapshots()
    check_rounded_tie(np.float32, 'trn')


def check_hits(actual, expected):
    for travel, winner in (('height_scan_dist', 'height_scan_geomid'), ('lidar_dist', 'lidar_geomid'),
                           ('raster_depth', 'raster_geomid')):
        valid = actual[winner] >= 0
        np.testing.assert_array_equal(valid, expected[winner] >= 0)
        np.testing.assert_array_equal(actual[travel][~valid], -1)
        assert valid.any() and not valid.all()
        if travel != 'raster_depth':
            hits = actual[travel][valid]
            assert hits.min() >= scan.LIMITS['minimum'] and hits.max() <= scan.LIMITS['maximum']
    np.testing.assert_array_equal(actual['sensordata'][:, 2], -.25)


def check_resident_frames():
    case = next(scan.cases('range_scan', 19))
    sim, allocated = gate.warm_up(case)
    assert min(allocated.values()) > 0
    sim.reset()
    sim.write(**case['inputs'])
    previous = case['inputs']
    seen = {name: set() for name in case['outputs'] if name != 'qvel'}
    for index, frame in enumerate(case['frames']):
        sim.write(**frame)
        entry = sim.read(*case['inputs'])
        for name, value in entry.items():
            np.testing.assert_array_equal(value, previous[name])
        expected, rules = scan.reference(entry)
        sample = gate.measure(sim, case['nenv'], case['segments'])
        launches = sample['accounting']['launches']
        assert set(case['segments']) <= {event['kernel'] for event in launches}
        actual = sim.read(*case['outputs'])
        gate.compare(actual, expected, rules, case['nenv'])
        check_hits(actual, expected)
        if not index:
            for bound in scan.LIMITS.values():
                assert np.any(actual['height_scan_dist'] == bound)
                assert np.any(expected['sensordata'][:, 0] == bound)
        for name in seen:
            seen[name].add(gate.digest(actual[name]))
        previous = actual
    assert all(len(values) == len(case['frames']) for values in seen.values())


def check_public_snapshots():
    source = mj.MjModel.from_xml_string(scan.XML)
    model = loader.put_model(source).cast(np.float32)
    lane = np.random.default_rng(41).permutation(129).astype(np.float32)
    positions = np.column_stack((lane / 512, lane * 0, (lane % 7 - 3) / 4))
    states = []
    for position in positions:
        state = mj.MjData(source)
        state.qpos[:] = position
        mj.mj_forward(source, state)
        states.append(state)
    data = loader.put_data(source, states, model, np.float32)
    data.sensordata.fill(-17)
    data.raster_depth.fill(-19)
    expected, rules = scan.reference(dict(qpos=positions, qvel=data.qvel, time=data.time))
    actual = {'sensordata': range_scan.rangefinder(model, data, device='trn').sensordata,
              'raster_depth': range_scan.depth_camera(model, data, device='trn')}
    for name, axes in (('height_scan', scan.GRID), ('lidar', scan.LIDAR)):
        distance, ids = getattr(range_scan, name)(model, data, 0, *axes, **scan.LIMITS, device='trn')
        actual[name + '_dist'], actual[name + '_geomid'] = distance, ids
        assert [launch['nenv'] for launch in launcher.last_run()['launches']] == [128, 1]
    gate.compare(actual, {key: expected[key] for key in actual}, {key: rules[key] for key in actual}, len(lane))
    np.testing.assert_array_equal(data.sensordata, -17)
    np.testing.assert_array_equal(data.raster_depth, -19)


def test_float64_tie():
    check_rounded_tie(np.float64, 'reference')


def check_rounded_tie(dtype, device):
    source = mj.MjModel.from_xml_string('''<mujoco><worldbody>
    <geom type="box" size="1 1 .125" pos="0 0 1" group="0"/>
    <geom type="box" size="1 1 .125" pos="0 0 1.00000001" group="1"/>
    <body pos="0 0 2"><site/></body></worldbody></mujoco>''')
    source.geom_pos[:] = source.geom_pos.astype(dtype)
    state = mj.MjData(source)
    mj.mj_forward(source, state)
    model = loader.put_model(source).cast(dtype)
    data = loader.put_data(source, [state, state], model, dtype)
    data.site_xpos[1, 0, 2] = state.geom_xpos[1, 2] + source.geom_size[1, 2]
    distance, ids = range_scan.height_scan(model, data, 0, [0.], [0.], device=device)
    origin = data.site_xpos[0, 0].astype(float)
    vector = -data.site_xmat[0, 0, :, 2].astype(float)
    hit = np.empty(1, np.int32)
    closest = mj.mj_ray(source, state, origin, vector, None, 1, source.site_bodyid[0], hit)
    legal = {hit.item()}
    if dtype == np.float32:
        for mask in np.eye(6, dtype=np.uint8)[:2]:
            if mj.mj_ray(source, state, origin, vector, mask, 1, source.site_bodyid[0], hit) == closest:
                legal.add(hit.item())
    assert legal == ({0, 1} if dtype == np.float32 else {1})
    assert set(ids.flat) <= legal
    assert distance[1].item() == 0
    testing.assert_fields({'ray_dist': distance}, {'ray_dist': np.array([[[closest]], [[0.]]])}, 'ray', dtype=dtype)


@pytest.mark.parametrize('fault', ['beam', 'depth', 'stale', 'environment', 'validity'])
def test_reject_corruption(fault):
    case = next(scan.cases('range_scan', 37))
    previous, _ = scan.reference(case['inputs'])
    expected, rules = scan.reference(previous)
    actual = {name: value.copy() for name, value in expected.items()}
    if fault == 'beam':
        for name in ('lidar_dist', 'lidar_geomid'):
            actual[name] = np.roll(actual[name], 1, axis=-1)
    elif fault == 'depth':
        depth = actual['raster_depth']
        row, column = np.indices(depth.shape[-2:])
        factor = np.sqrt(1 + ((row - 1)**2 + (column - 2)**2) * (2*np.tan(np.pi/6)/3)**2)
        np.multiply(depth, factor, out=depth, where=depth >= 0)
    elif fault == 'stale':
        for name in ('height_scan_dist', 'height_scan_geomid'):
            actual[name] = previous[name]
    elif fault == 'environment':
        actual['sensordata'] = actual['sensordata'][::-1]
    else:
        actual['raster_geomid'][actual['raster_geomid'] < 0] = 0
    with pytest.raises(ValueError, match='bit mismatch|error/bound'):
        gate.compare(actual, expected, rules, case['nenv'])
