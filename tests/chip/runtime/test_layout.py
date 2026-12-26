"""Exercise lazy fields through real HBM transfers and the public launcher.

Original-resolution sensor cases through the resident Trainium launcher.
"""

from collections import Counter
from dataclasses import dataclass
from itertools import product
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim import ops
from neuron_sim.runtime import launcher, layout, loader, plan
from neuron_sim.runtime.accounting import Recorder
from neuron_sim.sim import Sim
from tests.support.segment_chip_measure import harness_path, metrics, mjref, runner, segments

pytestmark = pytest.mark.chip

CASES = list(product((128, 129), ('ABA', 'BAB'), (False, True)))
PARAMETERS = {'A': [1.2, 0.04, 0.09], 'B': [3.5, 0.16, 0.43]}
METADATA = dict(target='trn2', seed=1394, mass_inertia_armature=PARAMETERS)
FIELDS = {'crb': ('crb', 'M'), 'factor_m': ('qLD', 'qLDiagInv'), 'solve_m': ('qacc_smooth',)}
TOLS = metrics.Tolerances.load().for_model('*')


@dataclass
class Resident:
    view: Sim
    reference: dict
    rhs: np.ndarray


def prepare(label, positions, rhs):
    from tests.support import kernel_contract_checks as _testing

    mass, inertia, armature = PARAMETERS[label]
    source = mujoco.MjModel.from_xml_string(f"""
    <mujoco><worldbody>
      <body>
        <joint axis="0 0 1" armature="{armature}"/>
        <inertial pos="0.3 0 0" mass="2" diaginertia="0.1 0.1 0.1"/>
        <body pos="0.6 0 0">
          <joint axis="0 0 1" armature="{armature}"/>
          <inertial pos="0.2 0 0" mass="{mass}" diaginertia="{inertia} {inertia} {inertia}"/>
        </body>
      </body>
    </worldbody></mujoco>""")
    frames = []
    dense = np.empty((len(rhs), source.nv, source.nv))
    solution = np.empty_like(rhs, dtype=np.float64)
    for env, position in enumerate(positions):
        frame = mujoco.MjData(source)
        frame.qpos[:] = position
        mujoco.mj_fwdPosition(source, frame)
        mujoco.mj_fullM(source, frame, dense[env])
        mujoco.mj_solveM(source, frame, solution[env:env + 1], rhs[env:env + 1].astype(np.float64))
        frames.append(frame)
    reference = {key: np.stack([getattr(frame, key) for frame in frames]) for key in ('crb', 'qLD', 'qLDiagInv')}
    reference.update(M=dense, qacc_smooth=solution)
    model = loader.put_model(source).cast(np.float32)
    data = loader.put_data(source, frames, model, np.float32)
    poison = {key: np.full_like(getattr(data, key), np.nan) for key in reference}
    view = _testing.resident_view(model, data.replace(qfrc_smooth=rhs, **poison))
    return Resident(view, reference, rhs)


def launch(view, segment):
    state = launcher.run_segment(view._model, view._data, segment, device='trn')
    record = launcher.last_run()
    assert state is view._data and record['executed'] == 'chip' and record['uploads'] == 0
    events = record['launches']
    rows = [min(128, state.nenv - start) for start in range(0, state.nenv, 128)]
    assert [event['nenv'] for event in events] == rows
    assert all(event['kernel'] == segment and event['executed'] == 'chip' for event in events)
    seconds = [event['seconds'] for event in events]
    assert all(np.isfinite(value) and value > 0 for value in seconds)
    return dict(rows=rows, seconds=seconds)


def checks(resident, actual):
    results = {}
    for segment, fields in FIELDS.items():
        for field in fields:
            floor, limit = TOLS.lookup(segment, field, 'chip')
            results[field] = metrics.check_array(field, actual[field], resident.reference[field], floor, limit,
                                                 np.float32)
    field = 'solve_m_residual'
    error = metrics.backward_error(resident.reference['M'], actual['qacc_smooth'], resident.rhs)
    floor, limit = TOLS.lookup('solve_m', field, 'chip')
    results[field] = metrics.check_array(field, error, np.zeros_like(error), floor, limit, np.float64)
    return results


def read_outputs(resident):
    view = resident.view
    actual = view.read(*resident.reference)
    actual['M'] = layout.table(view._model)['M'].get(view._model, actual['M'])
    return actual


def triplet(pair, order, generation):
    from neuron_sim.runtime import device as _device

    first, other = (pair[label].view for label in order[:2])
    assert first._data is not other._data and first._data.fields == other._data.fields
    for field in ('body_parentid', 'jnt_type', 'dof_parentid', 'M_rowadr', 'M_rownnz', 'M_colind'):
        np.testing.assert_array_equal(getattr(first._model, field), getattr(other._model, field))
    for field in ('body_mass', 'body_inertia', 'dof_armature'):
        assert not np.array_equal(getattr(first._model, field), getattr(other._model, field))
    snapshots = {}
    records = []
    for label in order:
        resident = pair[label]
        view = resident.view
        if label in snapshots:
            for field, value in read_outputs(resident).items():
                assert value.tobytes() == snapshots[label][field].tobytes(), ('before relaunch', field)
        launches = {segment: launch(view, segment) for segment in FIELDS}
        actual = read_outputs(resident)
        results = checks(resident, actual)
        for result in results.values():
            assert result.ok, (label, result.line())
        if label in snapshots:
            for field, value in actual.items():
                assert value.tobytes() == snapshots[label][field].tobytes(), field
        snapshots[label] = actual
        records.append(dict(instance=f'{label}{generation}', launches=launches,
                            errors={key: float(result.err) for key, result in results.items()}))

    target = pair[order[0]]
    foreign = snapshots[order[1]]
    for field in FIELDS['factor_m']:
        _device.write(first._data, field, np.arange(len(target.rhs)), foreign[field], first._recorder)
    mixed_launch = launch(first, 'solve_m')
    mixed = first.read('qLD', 'qLDiagInv', 'qacc_smooth')
    for field in FIELDS['factor_m']:
        np.testing.assert_array_equal(mixed[field], foreign[field])
    rejected = checks(target, {**foreign, **mixed})
    for result in rejected.values():
        assert not result.ok and result.kind == 'value', result.line()
        assert np.isfinite(result.err) and result.err > result.tol, result.line()
    return generation_record(records, mixed_launch, {key: float(result.err) for key, result in rejected.items()})


def generation_record(steps, mixed_solve, rejected_errors):
    counts = {segment: sum(len(step['launches'][segment]['seconds']) for step in steps) for segment in FIELDS}
    counts['mixed_solve'] = len(mixed_solve['seconds'])
    return dict(launch_counts=counts, steps=steps, mixed_solve=mixed_solve, rejected_errors=rejected_errors)


def exercise(size, order, rebuild):
    assert TOLS.has_chip()
    rng = np.random.default_rng(METADATA['seed'])
    positions = rng.uniform(-2, 2, (size, 2))
    rhs = rng.normal(size=(size, 2)).astype(np.float32)
    generations = []
    previous = {}
    for generation in range(1 + int(rebuild)):
        pair = {label: prepare(label, positions, rhs) for label in order[:2]}
        for label in previous:
            assert pair[label].view._model is not previous[label].view._model
            assert pair[label].view._data is not previous[label].view._data
        generations.append(triplet(pair, order, generation))
        previous = pair
    return generations


def validate_times(saved, measured):
    times = saved.pop('seconds')
    assert len(times) == len(measured.pop('seconds')) and all(np.isfinite(value) and value > 0 for value in times)


SENSOR = neuron_sim.asset('sensor/sensor.xml')
SMALL = '''<mujoco><worldbody><camera resolution="3 2"/>
<body><joint/><geom type="sphere" size=".1"/></body></worldbody></mujoco>'''
IMAGES = {'raster_depth': -1, 'raster_geomid': -1, 'raster_rgb': 0, 'raster_normal': 0}


@pytest.fixture
def traffic(monkeypatch):
    from neuron_sim.runtime import device as _device

    _, session = _device._runtime()
    cls = type(session)
    allocate = cls.allocate_tensor
    write = cls.tensor_write_from_pybuffer
    read = cls.tensor_read_to_pybuffer
    names = {}
    events = Counter()

    def tracked_allocate(self, *args, **kwargs):
        name = kwargs.get('name')
        assert name not in IMAGES or kwargs['size'] < 1024**2
        ref = allocate(self, *args, **kwargs)
        names[id(ref)] = name
        events['allocate', name] += 1
        return ref

    def tracked_write(self, ref, array, *args, **kwargs):
        events['upload', names[id(ref)]] += 1
        return write(self, ref, array, *args, **kwargs)

    def tracked_read(self, ref, array, *args, **kwargs):
        events['read', names[id(ref)]] += 1
        return read(self, ref, array, *args, **kwargs)

    monkeypatch.setattr(cls, 'allocate_tensor', tracked_allocate)
    monkeypatch.setattr(cls, 'tensor_write_from_pybuffer', tracked_write)
    monkeypatch.setattr(cls, 'tensor_read_to_pybuffer', tracked_read)
    return events


@pytest.fixture(scope='module')
def small():
    return loader.put_model(loader.compile_source(SMALL))


@pytest.fixture
def state(small, monkeypatch, traffic):
    from neuron_sim.runtime import device as _device

    monkeypatch.setattr(loader, 'LAZY_THRESHOLD_BYTES', 0)
    return _device.upload(small, loader.make_data(small, 259, np.float32))


@pytest.mark.parametrize('nenv', [128, 1024])
def test_sensor_unused(nenv, traffic, monkeypatch):
    source = loader.compile_source(SENSOR)
    model = loader.put_model(source)
    data = loader.put_data(source, [mujoco.MjData(source)] * nenv, model, np.float32)
    contiguous = np.ascontiguousarray

    def guarded(array, *args, **kwargs):
        if isinstance(array, np.ndarray):
            assert array.nbytes < 128 * 1200 * 1920 * 4
        return contiguous(array, *args, **kwargs)

    monkeypatch.setattr(np, 'ascontiguousarray', guarded)
    resident = launcher.run_segment(model, data, 'broadphase', device='trn')
    assert launcher.last_run()['executed'] == 'chip'
    assert len(launcher.last_run()['launches']) >= nenv // 128
    exported = loader.get_data(model, resident)
    assert exported.keys() == layout.table(model).keys()
    for name, zero in IMAGES.items():
        array = exported[name]
        tail = (3,) if name in ('raster_rgb', 'raster_normal') else ()
        assert array.shape == (nenv, 1, 1200, 1920, *tail)
        assert array.dtype == (np.int32 if name == 'raster_geomid' else np.float32)
        assert not array.flags.writeable and not any(array.strides) and array.flat[-1] == zero
        assert all(tensor is None for tensor in resident.tensors[name])
    assert not any(name in IMAGES for _, name in traffic)
    for operation in ('allocate', 'upload', 'read'):
        assert traffic[operation, 'qpos'] == nenv // 128


@pytest.mark.parametrize('name', IMAGES)
def test_first_read_is_independent(state, traffic, name):
    from neuron_sim.runtime import device as _device

    ids = np.array([258, 0, 127, 0])
    values = _device.read(state, name, ids, Recorder())
    np.testing.assert_array_equal(values, IMAGES[name])
    values[1] = 7
    np.testing.assert_array_equal(values[3], IMAGES[name])
    np.testing.assert_array_equal(_device.read(state, name, ids, Recorder()), IMAGES[name])
    assert not traffic


@pytest.mark.parametrize('name', IMAGES)
def test_partial_overwrite_and_export(small, state, traffic, name):
    from neuron_sim.runtime import device as _device

    shape, dtype = state.fields[name]
    expected = np.full((259, *shape), IMAGES[name], dtype)
    recorder = Recorder()
    ids = np.array([128, 130])
    pixels = np.arange(2 * np.prod(shape), dtype=dtype).reshape(2, *shape) + 3
    _device.write(state, name, ids, pixels, recorder)
    expected[ids] = pixels
    assert traffic['allocate', name] == 1 and traffic['upload', name] == 3
    np.testing.assert_array_equal(loader.get_data(small, state)[name], expected)
    assert traffic['read', name] == 1
    ids = np.array([130, 127, 258, 0])
    pixels = np.concatenate((pixels + 40, pixels + 80))
    _device.write(state, name, ids, pixels, recorder)
    expected[ids] = pixels
    assert traffic['allocate', name] == 3
    np.testing.assert_array_equal(_device.read(state, name, ids[::-1], recorder), expected[ids[::-1]])
    np.testing.assert_array_equal(state.tensors[name][-1].numpy()[3:], np.repeat(expected[:1], 125, axis=0))
    exported = loader.get_data(small, state)
    assert exported.keys() == layout.table(small).keys()
    np.testing.assert_array_equal(exported[name], expected)
    exported[name][:] = 0
    np.testing.assert_array_equal(_device.read_field(state, name), expected)


def test_first_kernel_input_and_output(small, state, traffic):
    from neuron_sim.runtime import device as _device

    step = plan.Step('copy', 'xpos <- raster_depth', 'position', 'test')
    launcher.run_segment(small, state, step, device='trn')
    assert launcher.last_run()['uploads'] == 3
    assert launcher.last_run()['bytes_in'] == 3 * 128 * 6 * 4
    assert traffic['upload', 'raster_depth'] == traffic['allocate', 'xpos'] == 3
    assert traffic['upload', 'xpos'] == 0
    np.testing.assert_array_equal(_device.read_field(state, 'xpos'), -1)
    assert not any(loader.get_data(small, state)['raster_depth'].strides)
    assert traffic['read', 'raster_depth'] == 0
    _device.write(state, 'raster_depth', np.array([128]), np.full((1, 1, 2, 3), 7, np.float32), Recorder())
    launcher.run_segment(small, state, step, device='trn')
    assert launcher.last_run()['uploads'] == 0
    expected = np.full((259, 2, 3), -1, np.float32)
    expected[128] = 7
    np.testing.assert_array_equal(loader.get_data(small, state)['xpos'], expected)


def test_kernel_writes_image_and_reuses_output(small, state, traffic):
    from neuron_sim.runtime import device as _device

    ids = np.array([1, 127, 128, 258])
    pixels = np.arange(72, dtype=np.float32).reshape(4, 1, 2, 3, 3) + 1
    _device.write(state, 'raster_rgb', ids, pixels, Recorder())
    expected = np.zeros((259, 1, 2, 3, 3), np.float32)
    expected[ids] = pixels
    step = plan.Step('copy', 'raster_normal <- raster_rgb', 'position', 'test')
    launcher.run_segment(small, state, step, device='trn')
    assert traffic['read', 'raster_rgb'] == 0
    np.testing.assert_array_equal(loader.get_data(small, state)['raster_normal'], expected)
    clear = plan.Step('zero', 'raster_normal', 'position', 'test')
    launcher.run_segment(small, state, clear, device='trn')
    assert traffic['allocate', 'raster_normal'] == 3 and traffic['upload', 'raster_normal'] == 0
    np.testing.assert_array_equal(_device.read_field(state, 'raster_normal'), 0)
    np.testing.assert_array_equal(_device.read_field(state, 'raster_rgb'), expected)


def test_public_sim_access(monkeypatch):
    monkeypatch.setattr(loader, 'LAZY_THRESHOLD_BYTES', 2048)
    sim = Sim(SMALL, 129, device='trn')
    try:
        values = np.arange(24, dtype=np.float32).reshape(2, 2, 6)
        sim.write([128, 1], xfrc_applied=values)
        expected = np.zeros((129, 2, 6), np.float32)
        expected[[128, 1]] = values
        np.testing.assert_array_equal(sim.read('xfrc_applied')['xfrc_applied'], expected)
        sim.reset([128])
        expected[128] = 0
        np.testing.assert_array_equal(loader.get_data(sim._model, sim._data)['xfrc_applied'], expected)
    finally:
        launcher.set_recorder(None)


def test_full_exchange(small, state):
    host = loader.make_data(small, 259, np.float32)
    expected = loader.get_data(small, host)
    actual = loader.get_data(small, state)
    assert actual.keys() == expected.keys() == layout.table(small).keys()
    assert actual['M'].shape == (259, 1, 1)
    for name, value in actual.items():
        np.testing.assert_array_equal(value, expected[name], strict=True)


FRAME = (1, 1200, 1920)
SEGMENTS = ('broadphase', 'tendon', 'narrowphase_capsule_convex')


def check_broadcast(fields, nenv):
    for name, default in IMAGES.items():
        image = fields[name]
        channels = (3,) if name in ('raster_rgb', 'raster_normal') else ()
        assert image.shape == (nenv, *FRAME, *channels)
        assert image.dtype == (np.int32 if name == 'raster_geomid' else np.float32)
        assert not image.flags.writeable and not any(image.strides)
        assert image.flat[0] == default


def check_rows(view, ids, expected):
    actual = view.read('qvel', env_ids=ids[::-1])['qvel']
    np.testing.assert_array_equal(actual, expected[::-1])


def reject_image_batch(shape):
    if isinstance(shape, (tuple, list)) and len(shape) >= 4 and tuple(shape[1:4]) == FRAME:
        assert shape[0] < 128, 'whole image batch materialized'


@pytest.fixture
def sensor_resident_exchange_traffic(monkeypatch):
    from neuron_sim.runtime import device as _device

    _, session = _device._runtime()
    cls = type(session)
    allocate = cls.allocate_tensor
    names = {}
    events = Counter()

    def observe_allocation(self, *args, **kwargs):
        name = kwargs['name']
        assert name not in IMAGES, f'unused image allocated: {name}'
        ref = allocate(self, *args, **kwargs)
        names[id(ref)] = name
        events['allocate', name] += 1
        return ref

    def observe_transfer(method, operation):
        def transfer(self, ref, *args, **kwargs):
            events[operation, names[id(ref)]] += 1
            return method(self, ref, *args, **kwargs)
        return transfer

    monkeypatch.setattr(cls, 'allocate_tensor', observe_allocation)
    for method, operation in (('tensor_write_from_pybuffer', 'upload'), ('tensor_read_to_pybuffer', 'read')):
        monkeypatch.setattr(cls, method, observe_transfer(getattr(cls, method), operation))

    def observe_creation(create):
        def guarded(shape, *args, **kwargs):
            reject_image_batch(shape)
            return create(shape, *args, **kwargs)
        return guarded

    for method in ('empty', 'full', 'zeros'):
        monkeypatch.setattr(np, method, observe_creation(getattr(np, method)))

    contiguous = np.ascontiguousarray

    def guard(array, *args, **kwargs):
        if isinstance(array, np.ndarray):
            reject_image_batch(array.shape)
        return contiguous(array, *args, **kwargs)

    monkeypatch.setattr(np, 'ascontiguousarray', guard)
    return events


def sensor_resident_exchange_prepare(segment, nenv):
    from tests.support import kernel_contract_checks as _testing

    xml = mjref.model_files('sensor')[0]
    with harness_path():
        case = runner.build_case(segments.get(segment), 'sensor', xml, nenv=nenv, seed=0, group=1)
    assert case is not None and not case.extras
    np.testing.assert_array_equal(case.mjm_e.cam_resolution, [[1920, 1200]])
    with mjref.loader_mode():
        model = loader.put_model(case.mjm_e)
        data = loader.put_data(case.mjm_e, case.inputs, model, np.float32)
    check_broadcast({name: getattr(data, name) for name in IMAGES}, nenv)
    return case, model, _testing.resident_view(model, data)


def sensor_resident_exchange_launch(case, model, view):
    from neuron_sim.runtime import device as _device

    _, session = _device._runtime()
    with mjref.blocked() as blocked, patch.object(type(session), 'execute', wraps=session.execute) as execute:
        for segment in case.seg.engine_chain():
            result = launcher.run_segment(model, view._data, segment, device='trn')
            assert result is view._data
            launches = launcher.last_run()['launches']
            assert len(launches) == case.nenv // 128
            assert all(event['executed'] == 'chip' and event['kernel'] == segment and event['nenv'] == 128
                       for event in launches)
        assert execute.call_count == len(case.seg.engine_chain()) * (case.nenv // 128)
    assert not blocked
    return execute.call_count


@pytest.mark.parametrize('nenv', [128, 1024])
@pytest.mark.parametrize('segment', SEGMENTS)
def test_resident_replay(segment, nenv, sensor_resident_exchange_traffic):
    case, model, view = sensor_resident_exchange_prepare(segment, nenv)
    binding = ops.locate(segment, 'static').BINDING
    assert not set((*IMAGES, 'qvel')).intersection(binding.reads + binding.writes)
    ids = np.array([0, 127] if nenv == 128 else [0, 127, 128, 1023])
    for name, default in IMAGES.items():
        pixels = view.read(name, env_ids=ids)[name]
        assert pixels.shape == (len(ids), *view._data.fields[name][0]) and pixels.size
        assert np.all(pixels == default)
        del pixels
    check_broadcast(loader.get_data(model, view._data), nenv)
    values = view.read('qvel', env_ids=ids)['qvel']
    values[:] = ids[:, None] + 1
    view.write(ids, qvel=values)
    check_rows(view, ids, values)
    executions = 0
    for _ in range(2):
        executions += sensor_resident_exchange_launch(case, model, view)
        check_rows(view, ids, values)
        exported = loader.get_data(model, view._data)
        assert exported.keys() == layout.table(model).keys()
        check_broadcast(exported, nenv)
        for name in binding.writes:
            assert exported[name].shape[0] == nenv
        if segment == 'broadphase':
            results = runner.compare(case, exported, metrics.Tolerances.load(), 'float32', 'float32')
            assert results and all(result.ok for result in results), results
            assert runner.compared_count(case, results) > 0
        del exported
    assert not any(name in IMAGES for _, name in sensor_resident_exchange_traffic)
    counts = {}
    for operation in ('allocate', 'upload', 'read'):
        assert sensor_resident_exchange_traffic[operation, 'qvel'] >= nenv // 128
        counts[operation] = sum(count for (kind, _), count in sensor_resident_exchange_traffic.items()
                                if kind == operation)


@pytest.mark.parametrize('nenv', [128, 1024])
def test_explicit_depth(nenv):
    from neuron_sim.runtime import device as _device

    case, model, view = sensor_resident_exchange_prepare('broadphase', nenv)
    row = 128 if nenv > 128 else 127
    ids = np.array([row])
    depth = np.full((1, *FRAME), 7, np.float32)
    depth[0, 0, -1, -1] = 19
    _device.write(view._data, 'raster_depth', ids, depth, view._recorder)
    for _ in range(2):
        sensor_resident_exchange_launch(case, model, view)
        actual = view.read('raster_depth', env_ids=[row, 0, row - 1, row ^ 1])['raster_depth']
        np.testing.assert_array_equal(actual[:1], depth)
        assert np.all(actual[1:] == -1)


def test_reject_eager_batch(sensor_resident_exchange_traffic):
    batch = np.broadcast_to(np.float32(-1), (128, *FRAME))
    with pytest.raises(AssertionError, match='whole image batch'):
        np.ascontiguousarray(batch)
    with pytest.raises(AssertionError, match='whole image batch'):
        np.empty(batch.shape, dtype=batch.dtype)


@pytest.mark.parametrize('fault', ['ignore_write', 'alias_129'])
def test_reject_bad_exchange(fault, monkeypatch):
    _, _, view = sensor_resident_exchange_prepare('broadphase', 1024)
    ids = np.array([0, 128])
    expected = view.read('qvel', env_ids=ids)['qvel']
    expected[:] = [[1], [129]]
    if fault == 'ignore_write':
        monkeypatch.setattr(view, 'write', lambda *args, **kwargs: None)
    view.write(ids, qvel=expected)
    if fault == 'alias_129':
        read = view.read
        monkeypatch.setattr(view, 'read', lambda name, env_ids: read(name, env_ids=env_ids % 128))
    with pytest.raises(AssertionError, match='Arrays are not equal'):
        check_rows(view, ids, expected)
