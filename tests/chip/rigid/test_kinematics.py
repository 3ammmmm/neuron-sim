"""Single-core Trainium checks. Missing hardware is a failure.

Public export of resident Trainium state.

Pre-stage RK4 configurations; only kinematics runs on Trainium.
"""

import inspect
import json
import os
from copy import copy
from dataclasses import dataclass, replace
from hashlib import sha256
from inspect import getclosurevars
from itertools import combinations, product
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim import ops
from neuron_sim.runtime import flags, launcher, loader, plan
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.sim import Sim
from neuron_sim.rigid.core.kinematics.static import BINDING
from neuron_sim.rigid.integrators.integrate_rk4.static import stage_model
from neuron_sim.contact.core.contact_assemble import reference as reference_contacts
from neuron_sim.rigid.core.kinematics import reference as reference_fk
from neuron_sim.rigid.integrators.integrate_rk4 import reference as numpy_ref
from neuron_sim.rigid.core.kinematics import reference as replay
from tests.support import fixtures as testing
from tests.support.segment_chip_measure import harness_path, metrics, mjref
from tests.support.chip_probe import empty_launch, resources

pytestmark = pytest.mark.chip

SOURCE = str(neuron_sim.asset('pendula/pendula.xml'))


@pytest.fixture(scope='module')
def resident():
    instance = Sim(SOURCE, 128, device='trn')
    yield instance
    launcher.set_recorder(None)


@pytest.fixture
def sim(resident):
    launcher.set_recorder(resident._recorder)
    resident._recorder.reset()
    return resident


def launch(sim):
    sim._data = launcher.run_segment(sim._model, sim._data, 'kinematics', device='trn')


def test_launch_finite(sim):
    launch(sim)
    assert launcher.last_run()['executed'] == 'chip'
    fields = sim.read(*BINDING.writes)
    assert all(np.isfinite(array).all() for array in fields.values())
    np.testing.assert_array_equal(fields['xpos'][:, 2, 0], 0.5)
    np.testing.assert_array_equal(fields['xquat'][:, 0, 0], 1)


def test_bitwise_repeat(sim):
    launch(sim)
    before = sim.read(*BINDING.writes)
    launch(sim)
    for name, value in sim.read(*BINDING.writes).items():
        assert value.tobytes() == before[name].tobytes()


def test_read_matches_hbm(sim):
    launch(sim)
    ids = [127, 3, 0, 3]
    for name, value in sim.read('xpos', 'xmat', 'qpos', env_ids=ids).items():
        np.testing.assert_array_equal(value, sim._data.tensors[name][0].numpy()[ids])
    assert sim.accounting()['copies'] == {'in': 0, 'out': 3}


def test_write_changes_one_environment(sim):
    position = sim.read('qpos', env_ids=[17])['qpos']
    position[0, 0] = 3.25
    sim.write([17], qpos=position)
    launch(sim)
    np.testing.assert_array_equal(sim.read('xpos', env_ids=[16, 17, 18])['xpos'][:, 1, 0], [0, 3.25, 0])
    sim.reset([17])
    launch(sim)
    assert sim.read('xpos', env_ids=[17])['xpos'][0, 1, 0] == 0


def test_accounting(sim):
    launch(sim)
    report = sim.accounting()
    assert report['chip_fraction']['segments'] == report['chip_fraction']['seconds'] == 1
    assert report['devices']['trn']['calls'] == 1
    event, = report['launches']
    assert event['executed'] == 'chip' and event['kernel'] == 'kinematics'
    assert event['nenv'] == 128 and event['seconds'] > 0


def test_no_reload_or_transfers(sim, monkeypatch):
    from neuron_sim.runtime import device as _device
    launch(sim)
    sim._recorder.reset()
    runtime, session = _device._runtime()

    def forbidden(*args, **kwargs):
        pytest.fail('warm launches must neither reload nor transfer state')

    monkeypatch.setattr(_device, '_compile', forbidden)
    monkeypatch.setattr(runtime.NrtpyModel, 'load_from_neff', forbidden)
    for method in ('tensor_read', 'tensor_write', 'tensor_read_to_pybuffer', 'tensor_write_from_pybuffer'):
        monkeypatch.setattr(type(session), method, forbidden)
    for _ in range(1000):
        launch(sim)
    report = sim.accounting()
    assert report['total_segments'] == 1000 and report['host_segments'] == 0
    assert report['host_copies'] == report['totals']['bytes_out'] == report['totals']['bytes_in'] == 0


def test_empty_launch(sim):
    from neuron_sim.runtime import device as _device
    empty = plan.Step('copy', 'time <- time', 'integrate', 'benchmark')
    _device.run_segment(sim._model, sim._data, empty)
    samples = []
    for _ in range(1000):
        _, info = _device.run_segment(sim._model, sim._data, empty)
        samples.append(info['launches'][0]['seconds'])
    assert len(samples) == 1000 and min(samples) > 0


def test_plan_chains_device_outputs():
    mjcf = '''<mujoco><option timestep="0.125"><flag constraint="disable"/></option>
        <worldbody><body><joint type="slide" axis="1 0 0"/><geom size=".1" mass="1"/></body></worldbody></mujoco>'''
    instance = Sim(mjcf, 7, device='trn')
    instance.write([1], qvel=np.array([[2]], np.float32))
    instance.step(2)
    report = instance.accounting()
    assert report['total_segments'] == 2 * len(plan.build_plan(instance._model).steps)
    assert report['host_segments'] == report['host_copies'] == 0
    result = instance.read('time', 'qpos')
    np.testing.assert_array_equal(result['time'], 0.25)
    np.testing.assert_array_equal(result['qpos'][:, 0], [0, 0.5, 0, 0, 0, 0, 0])
    instance.forward()
    assert instance.accounting()['host_copies'] == 0
    np.testing.assert_array_equal(instance.read('xpos')['xpos'][:, 1, 0], result['qpos'][:, 0])
    np.testing.assert_array_equal(instance.flags()['flags'], 0)


def test_host_data_upload_once(sim):
    host = loader.make_data(sim._model, 128, np.float32)
    host.qpos[:] = sim._model.qpos0
    host.mocap_quat[:, :, 0] = 1
    data = launcher.run_segment(sim._model, host, 'kinematics', device='trn')
    before = sim.accounting()
    assert before['copies']['in'] > 0 and before['totals']['bytes_in'] > 0
    launcher.run_segment(sim._model, data, 'kinematics', device='trn')
    assert sim.accounting()['copies'] == before['copies']


def test_host_fallback_visible(sim, monkeypatch):
    from neuron_sim.runtime import device as _device
    launch(sim)

    def host_segment(model, data, segment):
        assert data.nenv == 128
        return data, {'executed': 'host', 'kernel': None}

    monkeypatch.setattr(_device, 'run_segment', host_segment)
    launcher.run_segment(sim._model, sim._data, 'check_batch', device='trn')
    report = sim.accounting()
    assert report['host_segments'] == 1 and report['launches'][-1]['executed'] == 'host'
    assert report['chip_fraction']['segments'] == 0.5
    assert 0 < report['chip_fraction']['seconds'] < 1


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_tail(nenv):
    instance = Sim(SOURCE, nenv, device='trn')
    position = instance.read('qpos', env_ids=[0])['qpos']
    position[0, 0] = -2
    instance.write([nenv - 1], qpos=position)
    launch(instance)
    result = instance.read('xpos')['xpos'][:, 1, 0]
    assert result.shape == (nenv,) and result[-1] == -2
    np.testing.assert_array_equal(result[:-1], 0)
    assert sum(event['nenv'] for event in instance.accounting()['launches']) == nenv


def test_missing_hardware(sim, monkeypatch, tmp_path):
    from neuron_sim.errors import DeviceError
    from neuron_sim.runtime import device as _device
    monkeypatch.setattr(_device, '_DEVICE', tmp_path / 'neuron0')
    with pytest.raises(DeviceError, match='neuron0'):
        launch(sim)
    assert launcher.last_run() is None


@pytest.mark.parametrize('model', ('pendula', 'humanoid'))
@pytest.mark.parametrize('nenv', (1, 128, 130))
def test_round_trip(model, nenv):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    converted, data = _testing.fixture('kinematics', model, nenv, 42)
    expected = loader.get_data(converted, data)
    actual = loader.get_data(converted, _device.upload(converted, data))
    assert actual.keys() == expected.keys()
    for name, want in expected.items():
        value = actual[name]
        assert value.shape == want.shape and value.dtype == want.dtype, name
        assert value.tobytes() == want.tobytes(), name


@pytest.mark.parametrize('model', ('pendula', 'humanoid'))
def test_after_kinematics(model):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    converted, data = _testing.fixture('kinematics', model, 130, 42)
    reference_data = launcher.run_segment(converted, data, 'kinematics', device='reference')
    chip_data = launcher.run_segment(converted, data, 'kinematics', device='trn')
    assert launcher.last_run()['executed'] == 'chip'
    assert isinstance(chip_data, _device.DeviceData)
    actual = loader.get_data(converted, chip_data)
    expected = loader.get_data(converted, reference_data)
    chip = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['chip']
    assert chip['signed_by']
    for name in BINDING.writes:
        entry = chip['kinematics'][model][name]
        want = expected[name].astype(np.float64)
        assert actual[name].shape == want.shape and actual[name].dtype == np.float32, name
        error = np.abs(actual[name] - want) / (np.abs(want) + entry['floor'])
        assert error.max(initial=0) <= entry['float32'], name


XML = '''<mujoco>
  <option integrator="RK4"/>
  <custom><numeric name="max_contact_points" data="2"/></custom>
  <worldbody>
    <body name="support" mocap="true"><geom type="plane" size="2 2 .1"/></body>
    <body name="trial"><freejoint/><geom size=".125"/></body>
    <body name="reference"><freejoint/><geom size=".125"/></body>
  </worldbody>
</mujoco>'''
STAGES = ('start', 'half_1', 'half_2', 'full_trial', 'next_start')
PAIRS = np.array([[0, 1], [0, 2], [1, 2]])
REGIONS = ['broadphase', 'narrowphase_plane_sphere', 'narrowphase_sphere_sphere', '_contact_compact']


def inputs(data, stage):
    rows = np.arange(data.nenv)
    phase = (rows + min(stage, 3)) % 4
    phase[-1] = (min(stage, 3) + 1) % 4
    offset, height = np.array([[.45, .35], [.1875, .0625], [.32, .39], [.1875, .09375]])[phase].T
    qpos = np.zeros_like(data.qpos)
    qpos[:, [3, 10]] = 1
    qpos[:, 0] = offset
    qpos[:, 2] = height
    qpos[:, 9] = .09375
    qpos[1::4, 9] = .31
    qpos[:, [1, 8]] = rows[:, None] * .0013
    target = np.zeros_like(data.mocap_pos)
    target[:, 0, 2] = (-.0625 if stage == 4 else .015625) + rows * .00003
    quat = np.zeros_like(data.mocap_quat)
    quat[..., 0] = 1
    return data.replace(qpos=qpos, mocap_pos=target, mocap_quat=quat)


@dataclass
class Frame:
    source: mujoco.MjModel
    contacts: list
    replay: list
    candidates: dict
    poses: np.ndarray
    got: dict
    launches: list


def mujoco_reference(mj_model, wide, data):
    mj_data = mujoco.MjData(mj_model)
    contacts, replays, full, poses = [], [], [], []
    for row in range(data.nenv):
        mj_data.qpos[:] = data.qpos[row]
        mj_data.mocap_pos[:] = data.mocap_pos[row]
        mj_data.mocap_quat[:] = data.mocap_quat[row]
        mujoco.mj_kinematics(mj_model, mj_data)
        poses.append(mj_data.geom_xpos.copy())
        mujoco.mj_collision(mj_model, mj_data)
        contacts.append(mjref.contacts(mj_model, mj_data))
        replays.append(metrics.replay32_source(mj_model, poses[-1], mj_data.geom_xmat.copy(), contacts[-1]))
        mujoco.mj_collision(wide, mj_data)
        full.append(mjref.contacts(wide, mj_data))
        np.testing.assert_array_equal(full[-1]['geom'], PAIRS)
    candidates = {name: np.stack([record[name] for record in full]) for name in ('dist', 'pos', 'frame')}
    return contacts, replays, candidates, np.stack(poses)


@harness_path()
def trace(nenv, dtype):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    mj_model = mujoco.MjModel.from_xml_string(XML)
    chip = dtype == np.float32
    if chip:
        mj_model = mjref.round_model_f32(mj_model)
    model = loader.put_model(mj_model).cast(dtype)
    layout = make_contact_layout(model)
    np.testing.assert_array_equal(layout.pair_geom, PAIRS)
    assert layout.ncand == 3 and layout.ncon_max == 2
    wide = copy(mj_model)
    wide.geom_margin[:] = 1
    data = loader.make_data(model, nenv, dtype)
    fields = ('geom_xpos', 'geom_xmat', *contact_assemble.BINDING.writes)
    if chip:
        contact_plan = contact_assemble.build(model)
        assert [region for leaf in contact_plan.steps for region in leaf.regions] == REGIONS
        leaves = (kinematics.build(model), *contact_plan.steps)
        view = _testing.resident_view(model, data)
    frames = []
    for stage in range(len(STAGES)):
        data = inputs(data, stage)
        expected = mujoco_reference(mj_model, wide, data)
        launches = []
        if chip:
            for name in ('qpos', 'mocap_pos', 'mocap_quat') if stage in (0, 4) else ('qpos',):
                _device.write(view._data, name, np.arange(nenv), getattr(data, name), view._recorder)
            for leaf in leaves:
                _device._launch(model, view._data, leaf, launches)
            assert [(event['kernel'], event['executed'], event['nenv']) for event in launches] == [
                (leaf.segment, 'chip', min(128, nenv - start)) for leaf in leaves for start in range(0, nenv, 128)]
            assert all(event['seconds'] > 0 for event in launches)
            got = view.read(*fields)
        else:
            data = reference_contacts.run(model, reference_fk.run(model, data))
            got = {name: getattr(data, name) for name in fields}
        frames.append(Frame(mj_model, *expected, got, launches))
    return frames


@harness_path()
def check_contacts(frame, got):
    dtype = got['contact_dist'].dtype
    level = 'kernel' if dtype == np.float32 else 'float64'
    table = metrics.Tolerances.load()
    match = metrics.match_contacts(frame.source, frame.contacts, got, 'contact_assemble', table, level,
                                   dtype.type, params=True, pointwise=True, replay=frame.replay)
    for result in match.results:
        assert result.ok, result.line()
    for row, record in enumerate(frame.contacts):
        active = np.flatnonzero(record['active'])
        ranked = active[np.argsort(record['dist'][active], kind='stable')][:2]
        mapping = match.slot_to_mj[row]
        assert got['ncon'][row] == len(ranked)
        assert set(mapping) == set(range(len(ranked)))
        assert len(set(mapping.values())) == len(ranked)
        for slot, index in mapping.items():
            if dtype == np.float64:
                assert index == ranked[slot], 'unstable cutoff'
            else:
                assert index in active and record['dist'][index] == record['dist'][ranked[slot]]
    return table, level


def check_sources(got):
    occupied = np.arange(2) < got['ncon'][:, None]
    owners = got['contact_cand'][occupied]
    assert np.all(got['contact_cand'][~occupied] == -1)
    assert np.all((owners >= 0) & (owners < len(PAIRS)))
    assert np.array_equal(PAIRS[owners], got['contact_geom'][occupied]), 'wrong source'
    rows = np.nonzero(occupied)[0]
    for name in ('dist', 'pos', 'frame'):
        np.testing.assert_array_equal(got['contact_' + name][occupied], got['cand_' + name][rows, owners])


def check_trace(frames):
    dropped = np.zeros_like(frames[0].got['ncon'])
    errors = {}
    for frame in frames:
        got = frame.got
        table, level = check_contacts(frame, got)
        check_sources(got)
        np.testing.assert_array_equal(got['geom_xpos'], frame.poses)
        np.testing.assert_array_equal(got['geom_xmat'], np.broadcast_to(np.eye(3), got['geom_xmat'].shape))
        hit = frame.candidates['dist'] <= 0
        np.testing.assert_array_equal(got['pair_hit'], hit)
        np.testing.assert_array_equal(got['broadphase_geom'], np.where(hit[..., None], PAIRS, -1))
        np.testing.assert_array_equal(got['cand_dist'] < 0, frame.candidates['dist'] < 0)
        for field, expected in frame.candidates.items():
            name = 'cand_' + field
            for family, slots in [('plane_sphere', slice(0, 2)), ('sphere_sphere', slice(2, 3))]:
                rule = table.lookup('narrowphase_' + family, name, level)
                result = metrics.check_array(name, got[name][:, slots], expected.reshape(got[name].shape)[:, slots],
                                             *rule, got[name].dtype.type)
                assert result.ok, result.line()
                key = family + '.' + name
                errors[key] = max(errors.get(key, 0.), float(result.err / rule[1]))
        dropped += (frame.candidates['dist'] < 0).all(axis=1)
        counters = np.zeros_like(got['overflow_count'])
        counters[:, flags.counter_index('contact_overflow')] = dropped
        np.testing.assert_array_equal(got['overflow_count'], counters)
        np.testing.assert_array_equal(got['flags'], (dropped > 0).astype(int) << flags.bit('CONTACT_OVERFLOW'))
    return errors


def other_tie(frame):
    got = {name: value.copy() for name, value in frame.got.items()}
    tie = frame.contacts[0]
    assert tie['dist'][0] == tie['dist'][1] > tie['dist'][2]
    assert got['contact_cand'][0, 0] == 2 and got['contact_cand'][0, 1] in (0, 1)
    other = 1 - got['contact_cand'][0, 1]
    got['contact_cand'][0, 1] = other
    got['contact_geom'][0, 1] = PAIRS[other]
    for field in ('dist', 'pos', 'frame'):
        got['contact_' + field][0, 1] = got['cand_' + field][0, other]
    check_sources(got)
    return got


@pytest.fixture(scope='module', params=[7, 129])
def frames(request):
    return trace(request.param, np.float32)


@pytest.mark.parametrize('nenv', [7, 129])
def test_float64(nenv):
    chain = trace(nenv, np.float64)
    check_trace(chain)
    changed = other_tie(chain[3])
    with pytest.raises(AssertionError, match='unstable cutoff'):
        check_contacts(chain[3], changed)


def test_chip_chain(frames):
    check_trace(frames)
    assert [frame.got['pair_hit'][0].tolist() for frame in frames] == [
        [False, True, False], [True, True, True], [False, True, False], [True, True, True], [False, False, True]]
    assert any(np.any(frame.got['ncon'] == 0) for frame in frames)


def test_other_legal_tie(frames):
    check_contacts(frames[3], other_tie(frames[3]))


@pytest.mark.parametrize(('old', 'current'), [(1, 2), (3, 4)], ids=['dynamic', 'target'])
def test_stale_input(frames, old, current):
    check_contacts(frames[current], frames[current].got)
    with pytest.raises(AssertionError, match='contact_set'):
        check_contacts(frames[current], frames[old].got)


def test_wrong_source(frames):
    got = frames[1].got
    check_sources(got)
    swapped = got['contact_cand'].copy()
    swapped[0] = swapped[0, ::-1].copy()
    with pytest.raises(AssertionError, match='wrong source'):
        check_sources(got | {'contact_cand': swapped})


SIZES = (1, 129)
VERSIONS = {'paired': '00110', 'fresh': '01234', 'foreign': '01234', 'stale': '01234'}
CONSTANTS = ('body_pos', 'body_quat', 'body_ipos', 'body_iquat', 'jnt_pos', 'jnt_axis', 'qpos0',
             'geom_pos', 'geom_quat', 'site_pos', 'site_quat')
TOLS = metrics.Tolerances.load().for_model('*')


def source(label):
    anchor, rotation = ('.13 -.08 .06', '17 -23 11') if label == 'A' else ('-.17 .12 .09', '-31 19 37')
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco><worldbody>
      <body pos=".21 .34 -.18" euler="{rotation}">
        <joint axis="0 0 1" pos="{anchor}"/>
        <geom type="sphere" size=".09"/>
        <body pos=".42 -.11 .26" euler="9 13 -18">
          <joint axis="0 1 0" pos=".02 .05 -.04"/>
          <geom type="sphere" size=".06"/>
          <site pos=".18 -.12 .09"/>
        </body>
      </body>
    </worldbody></mujoco>""")


def prepare(size):
    from tests.support import kernel_contract_checks as _testing
    sources = {label: source(label) for label in 'AB'}
    models = {label: loader.put_model(src).cast(np.float32) for label, src in sources.items()}
    left, right = sources.values()
    for name in (*CONSTANTS, 'body_parentid', 'body_jntadr', 'jnt_type', 'jnt_bodyid', 'jnt_qposadr', 'jnt_dofadr'):
        assert np.array_equal(getattr(left, name), getattr(right, name)) == (name not in ('jnt_pos', 'body_quat'))
    data = loader.make_data(models['A'], size, np.float32)
    view = _testing.resident_view(models['A'], data)
    other = loader.make_data(models['B'], size, np.float32)
    for name, (shape, dtype) in view._data.fields.items():
        value = getattr(other, name)
        assert value.shape == (size, *shape) and value.dtype == dtype, name
    return sources, models, view


def reference(src, positions):
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    FIELDS = kinematics.BINDING.writes
    frames = []
    for position in positions:
        frame = mujoco.MjData(src)
        frame.qpos[:] = position
        mujoco.mj_kinematics(src, frame)
        frames.append(frame)
    result = {name: np.stack([getattr(frame, name) for frame in frames]) for name in FIELDS}
    for name, value in result.items():
        if name.endswith('mat'):
            result[name] = value.reshape(*value.shape[:2], 3, 3)
    return result


def check_constants(kernel, src):
    values = inspect.getclosurevars(kernel.function.func).nonlocals['values']
    hasher = sha256()
    for name, tile in zip(CONSTANTS, values, strict=True):
        expected = getattr(src, name).astype(np.float32)
        shape = (128, 1, len(expected), expected.size // len(expected))
        assert tile.dtype == np.float32
        np.testing.assert_array_equal(tile, np.broadcast_to(expected.reshape(shape[2:]), shape), err_msg=name)
        hasher.update(tile[0].tobytes())
    return hasher.hexdigest()[:16]


def leaf_model_roundtrip_launch(model, view, src, positions):
    from neuron_sim.runtime import device as _device
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    FIELDS = kinematics.BINDING.writes
    device_state = view._data
    kernel = kinematics.build(model)
    constants = check_constants(kernel, src)
    view.write(qpos=positions)
    np.testing.assert_array_equal(view.read('qpos')['qpos'], positions)
    assert launcher.run_segment(model, device_state, 'kinematics', device='trn') is device_state
    record = launcher.last_run()
    assert record['segment'] == 'kinematics' and record['device'] == 'trn' and record['nenv'] == device_state.nenv
    assert (record['execution'] == record['executed'] == 'chip'
            and record['kernel_module'] == ops.label('kinematics', 'kernel'))
    assert record['uploads'] == record['bytes_in'] == 0
    assert model._tables[(_device.__name__, 'kinematics', 'build')] is kernel
    events = record['launches']
    rows = [event['nenv'] for event in events]
    assert rows == [min(128, device_state.nenv - start) for start in range(0, device_state.nenv, 128)]
    for event in events:
        assert event['kernel'] == 'kinematics' and event['executed'] == 'chip'
        assert event['instructions'] == kernel.instructions and event['sbuf_peak'] == kernel.sbuf_peak
        assert np.isfinite(event['seconds']) and event['seconds'] > 0
    actual = view.read('qpos', *FIELDS)
    np.testing.assert_array_equal(actual.pop('qpos'), positions)
    return actual, dict(constants=constants, qpos=sha256(positions.tobytes()).hexdigest()[:16], rows=rows,
                        seconds=[event['seconds'] for event in events], executed=record['executed'])


def compare(actual, expected, fault):
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    FIELDS = kinematics.BINDING.writes
    checks = {}
    for name in FIELDS:
        floor, limit = TOLS.lookup('kinematics', name, 'chip')
        checks[name] = metrics.check_array(name, actual[name], expected[name], floor, limit, np.float32)
    if fault:
        for name in ('xpos', 'xquat', 'xmat'):
            with pytest.raises(AssertionError, match=f'^{name}:'):
                testing.assert_fields(actual, {name: expected[name]}, 'kinematics', dtype=np.float32)
            assert not checks[name].ok and checks[name].kind == 'value'
    else:
        testing.assert_fields(actual, expected, 'kinematics', dtype=np.float32)
        for check in checks.values():
            assert check.ok, check.line()
    worst = max(checks, key=lambda name: checks[name].err / checks[name].tol)
    return dict(worst=worst, ratio=checks[worst].err / checks[worst].tol,
                pose_errors={name: checks[name].err for name in ('xpos', 'xquat', 'xmat')})


def exercise(pair, mode):
    from neuron_sim.runtime import device as _device
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    sources, models, view = pair
    size = view._data.nenv
    versions = np.random.default_rng(1577).uniform(-.95, .95, (5, size, 2)).astype(np.float32)
    key = (_device.__name__, 'kinematics', size, 1)
    owners = {}
    steps = []
    for index, (label, version) in enumerate(zip('ABABA', VERSIONS[mode], strict=True)):
        model = models[label]
        positions = versions[int(version)]
        expected = reference(sources[label], positions)
        if index == 4 and mode in ('foreign', 'stale'):
            wrong_model = 'B' if mode == 'foreign' else 'A'
            wrong_version = '2' if mode == 'stale' else version
            supplied = versions[int(wrong_version)]
            wrong_kernel = kinematics.build(models[wrong_model])
            injected = {key: owners[wrong_model], (kinematics.__name__, 1): wrong_kernel,
                        (_device.__name__, 'kinematics', 'build'): wrong_kernel}
            with patch.dict(model._tables, injected):
                bad, event = leaf_model_roundtrip_launch(model, view, sources[wrong_model], supplied)
            testing.assert_fields(bad, reference(sources[wrong_model], supplied), 'kinematics', dtype=np.float32)
            steps.append(dict(model=wrong_model, version=wrong_version, rejected=mode, **event,
                              **compare(bad, expected, True)))
        actual, event = leaf_model_roundtrip_launch(model, view, sources[label], positions)
        executable = model._tables[key]
        assert owners.setdefault(label, executable) is executable
        steps.append(dict(model=label, version=version, **event, **compare(actual, expected, False)))
    assert owners['A'][0] is not owners['B'][0]
    kernel = kinematics.build(models['A'])
    return dict(steps=steps, instructions=kernel.instructions, sbuf_peak=kernel.sbuf_peak)


@pytest.fixture(scope='module', params=SIZES)
def pair(request):
    return prepare(request.param)


CASES = list(product((1, 128, 129), (1, -1)))
REFERENCE_POSE_CACHE_TOLS = metrics.Tolerances.load().for_model('*')
SCOPE = 'trn2: resident kinematics leaf only'


def source_model(slide, hinge):
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco><compiler angle="radian"/><worldbody>
      <body pos=".2 -.1 .3" euler=".1 .2 -.3">
        <joint type="slide" axis="1 2 0" ref="{slide}"/>
        <geom type="sphere" size=".08" pos=".04 -.02 .03"/>
        <body pos=".3 .2 -.1" euler="-.2 .1 .3">
          <joint type="hinge" axis="0 1 2" pos=".06 -.02 .03" ref="{hinge}"/>
          <geom type="box" size=".06 .04 .03" pos=".1 .03 -.05"/>
          <site pos=".25 -.1 .04" euler=".2 -.3 .1"/>
        </body>
      </body>
    </worldbody></mujoco>""")


def reference_pose_cache_resident(mj_model, qpos):
    from tests.support import kernel_contract_checks as _testing
    model = loader.put_model(mj_model).cast(np.float32)
    data = loader.make_data(model, len(qpos), np.float32)
    np.testing.assert_array_equal(model.qpos0, mj_model.qpos0)
    return _testing.resident_view(model, data.replace(qpos=qpos.copy()))


def reference_pose_cache_reference(mj_model, qpos):
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    FIELDS = kinematics.BINDING.writes
    frames = []
    for row in qpos:
        frame = mujoco.MjData(mj_model)
        frame.qpos[:] = row
        mujoco.mj_kinematics(mj_model, frame)
        frames.append(frame)
    return {name: np.stack([getattr(frame, name) for frame in frames]) for name in FIELDS}


def score(name, actual, expected):
    floor, limit = REFERENCE_POSE_CACHE_TOLS.lookup('kinematics', name, 'chip')
    return metrics.check_array(name, actual[name], expected[name], floor, limit, np.float32)


def reference_pose_cache_launch(view, mj_model, qpos, label):
    from neuron_sim.runtime import device as _device
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    FIELDS = kinematics.BINDING.writes
    model, device_state = view._model, view._data
    np.testing.assert_array_equal(model.qpos0, mj_model.qpos0)
    np.testing.assert_array_equal(view.read('qpos')['qpos'], qpos)
    for name in FIELDS:
        shape, dtype = device_state.fields[name]
        poison = np.full((device_state.nenv, *shape), np.nan, dtype=dtype)
        _device.write(device_state, name, np.arange(device_state.nenv), poison, view._recorder)
    assert launcher.run_segment(model, device_state, 'kinematics', device='trn') is device_state
    record = launcher.last_run()
    assert record['segment'] == 'kinematics' and record['device'] == 'trn' and record['nenv'] == device_state.nenv
    assert record['execution'] == record['executed'] == 'chip' and record['uploads'] == record['bytes_in'] == 0
    events = record['launches']
    rows = [event['nenv'] for event in events]
    assert rows == [min(128, device_state.nenv - start) for start in range(0, device_state.nenv, 128)]
    for event in events:
        assert event['kernel'] == 'kinematics' and event['executed'] == 'chip'
        assert np.isfinite(event['seconds']) and event['seconds'] > 0
    key = (_device.__name__, 'kinematics')
    kernel = model._tables[(*key, 'build')]
    assert kernel is kinematics.build(model) and kernel.G == 1
    executable = model._tables[(*key, device_state.nenv, kernel.G)][0]
    actual = view.read(*FIELDS)
    np.testing.assert_array_equal(view.read('qpos')['qpos'], qpos)
    expected = reference_pose_cache_reference(mj_model, qpos)
    errors = {}
    for name in FIELDS:
        result = score(name, actual, expected)
        assert result.ok, (label, result.line())
        errors[name] = result.err
    step = dict(model=label, qpos0=model.qpos0.tolist(), qpos_first=qpos[0].tolist(), rows=rows,
                seconds=[event['seconds'] for event in events], errors=errors)
    return actual, (kernel, executable), step


def reference_pose_cache_exercise(size, direction):
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    FIELDS = kinematics.BINDING.writes
    assert REFERENCE_POSE_CACHE_TOLS.has_chip()
    sources = {'A': source_model(-.125, .25), 'B': source_model(-.125 + direction * .375, .25 - direction * .75)}
    left, right = sources.values()
    for name in ('nbody', 'nq', 'nv', 'njnt', 'ngeom', 'nsite', 'body_parentid', 'body_pos', 'body_quat',
                 'jnt_type', 'jnt_bodyid', 'jnt_qposadr', 'jnt_axis', 'jnt_pos', 'geom_pos', 'site_pos'):
        np.testing.assert_array_equal(getattr(left, name), getattr(right, name), err_msg=name)
    delta = (right.qpos0 - left.qpos0).astype(np.float32)
    np.testing.assert_array_equal(delta, np.array([.375, -.75]) * direction)
    base = np.random.default_rng(1872).integers(-256, 257, (size, 2)).astype(np.float32) / 256
    base[0] = left.qpos0
    views = {label: reference_pose_cache_resident(mj_model, base) for label, mj_model in sources.items()}
    assert views['A']._data.fields == views['B']._data.fields and views['A']._data is not views['B']._data
    owners = {}
    phases = {}
    for phase, positions in (('same', base), ('compensated', base + delta)):
        if phase == 'compensated':
            views['B'].write(qpos=positions)
            np.testing.assert_array_equal(positions - right.qpos0, base - left.qpos0)
        steps = []
        outputs = {}
        for label in 'ABA':
            qpos = base if label == 'A' else positions
            if label in outputs:
                retained = views[label].read(*FIELDS)
                for name in FIELDS:
                    np.testing.assert_array_equal(retained[name], outputs[label][name], err_msg=name)
            actual, handles, step = reference_pose_cache_launch(views[label], sources[label], qpos, label)
            previous = owners.setdefault(label, handles)
            assert all(old is new for old, new in zip(previous, handles, strict=True))
            if label in outputs:
                for name in FIELDS:
                    np.testing.assert_array_equal(actual[name], outputs[label][name], err_msg=name)
            outputs[label] = actual
            steps.append(step)
        assert all(first is not second for first, second in zip(owners['A'], owners['B'], strict=True))
        wrong = reference_pose_cache_reference(left, positions)
        rejected = {}
        for name in ('xpos', 'xquat', 'site_xpos', 'site_xmat'):
            result = score(name, outputs['B'], wrong)
            assert not result.ok and result.kind == 'value' and np.isfinite(result.err) and result.err > result.tol
            rejected[name] = result.err
        if phase == 'compensated':
            for name in FIELDS:
                np.testing.assert_array_equal(outputs['A'][name], outputs['B'][name], err_msg=name)
        else:
            for name in rejected:
                assert not score(name, outputs['B'], outputs['A']).ok, name
        phases[phase] = dict(steps=steps, rejected_A_at_B_qpos=rejected)
    kernel = owners['A'][0]
    return dict(delta=delta.tolist(), phases=phases, build_sbuf=kernel.sbuf_peak, emitted=kernel.instructions)


MODELS = ('pendula', 'humanoid', 'quadruped')
KINEMATICS_SIZES = (128, 1024)


def kinematics_launch(sim):
    sim._data = launcher.run_segment(sim._model, sim._data, 'kinematics', device='trn')
    events = launcher.last_run()['launches']
    assert len(events) == sim._data.nenv // 128
    assert all(event['executed'] == 'chip' and event['kernel'] == 'kinematics' and event['nenv'] == 128
               for event in events)
    return [event['seconds'] * 1e6 for event in events]


def run(model, size, baseline=None):
    from nki.compiler import driver
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    sim = Sim(str(neuron_sim.asset(f'{model}/{model}.xml')), size, device='trn')
    stats = {}
    compile_neff = driver._compile_bir_to_neff

    def observe(graph, options, tensors):
        args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        started = perf_counter()
        compiled = compile_neff(graph, replace(options, neuronx_cc_args=args), tensors)
        stats['compile_s'] = perf_counter() - started
        stats.update(resources(Path(options.artifacts_dir)))
        return compiled

    try:
        qpos = sim.read('qpos')['qpos']
        qpos[:, 0] = np.arange(size, dtype=np.float32) / size
        sim.write(qpos=qpos)
        kernel = kinematics.build(sim._model)
        stats.update(build_sbuf_bytes_per_partition=kernel.sbuf_peak, emitted=kernel.instructions)
        with patch.object(driver, '_compile_bir_to_neff', observe):
            kinematics_launch(sim)
        first = sim.read(*BINDING.writes)
        np.testing.assert_array_equal(first['xpos'][:, 1, 0], qpos[:, 0])
        np.testing.assert_array_equal(first['xquat'][:, 0, 0], 1)
        if baseline is None:
            moved = qpos.copy()
            moved[:, 0] += 1
            sim.write(qpos=moved)
            kinematics_launch(sim)
            np.testing.assert_array_equal(sim.read('xpos')['xpos'][:, 1, 0], moved[:, 0])
            sim.write(qpos=qpos)
        sim._recorder.reset()
        batches = size // 128
        times = [kinematics_launch(sim) for _ in range(1000 // batches if baseline is not None else 1)]
        assert sim.accounting()['host_copies'] == 0
        for name, value in sim.read(*BINDING.writes).items():
            assert value.dtype == np.float32 and np.isfinite(value).all(), name
            assert value.tobytes() == first[name].tobytes(), name
        if baseline is not None:
            samples = np.ravel(times)
            assert len(samples) == 1000 and samples.min() > 0
            duration = float(median(samples))
            stats.update(launches=len(samples), launches_per_step=batches, median_launch_us=duration,
                         fixed_us=baseline, fixed_fraction=baseline / duration,
                         us_per_env_step=median(map(sum, times)) / size)
        return stats
    finally:
        launcher.set_recorder(None)


def measure():
    from tests.support import segment_chip_measure as chip_measure

    baseline = empty_launch()
    runs = {}
    for model in MODELS:
        runs[model] = {}
        for size in KINEMATICS_SIZES:
            stats = run(model, size, baseline)
            runs[model][str(size)] = stats
    measurements = chip_measure.measure('kinematics', MODELS, 128, 0)
    assert all(case['status'] == 'measured' for case in measurements['cases']), measurements['cases']
    return dict(target='trn2', G=1, runs=runs, measurements=measurements, methodology=dict(
        timing='Median of 1000 warm blocking execute calls; each step sums all batches before normalization.',
        fixed='Median of 1000 warm time <- time executes; fixed_fraction = fixed_us / median_launch_us.',
        instructions='Per launch, post-coloring BIR by engine. Tensor is unused; counts are not busy cycles.',
        sbuf='Union of allocated SB byte intervals per partition, excluding runtime reserves.',
        accuracy='segment_chip_measure; float32 proposals are unsigned, not acceptance thresholds.'))


DYNAMIC_REBIND_XML = '''<mujoco><worldbody>
  <body><joint type="hinge" axis="0 0 1"/><geom size=".125" pos=".25 0 0"/>
    <body pos=".5 0 0"><joint type="slide" axis="1 0 0"/>
      <geom size=".0625"/><site pos="0 .25 0"/>
    </body>
  </body>
  <body mocap="true"><site pos=".125 0 0"/></body>
</worldbody></mujoco>'''
SIZE = 131
ROWS = [0, SIZE // 2, SIZE - 1]
ORDER = ('A', 'B', 'A', 'C')
SEGMENT = BINDING.segment


def state(label):
    index = np.arange(SIZE)
    offset = index.astype(np.float32) / 512
    angle, slide = {'A': (0, 0), 'B': (.5, 0), 'C': (-.5, .375)}[label]
    values = dict(qpos=np.column_stack((offset + angle, slide - offset)),
                  mocap_pos=np.column_stack((offset, -offset, offset + 1))[:, None],
                  mocap_quat=np.eye(4, dtype=np.float32)[index % 4, None])
    return {name: values[name] for name in BINDING.reads}


def dynamic_rebind_reference(entry):
    model = mujoco.MjModel.from_xml_string(DYNAMIC_REBIND_XML)
    data = mujoco.MjData(model)
    fields = {name: [] for name in BINDING.writes}
    for row in range(SIZE):
        for name in BINDING.reads:
            getattr(data, name)[:] = entry[name][row]
        mujoco.mj_forward(model, data)
        for name, samples in fields.items():
            value = getattr(data, name)
            samples.append((value.reshape(-1, 3, 3) if name.endswith('mat') else value).copy())
    return {name: np.stack(samples) for name, samples in fields.items()}


def digest(fields):
    return sha256(b''.join(value.tobytes() for value in fields.values())).hexdigest()


def dynamic_rebind_run(sim, monkeypatch):
    from neuron_sim.runtime import conv as _conv, device as _device
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    model, data = sim._model, sim._data
    assert isinstance(data, _device.DeviceData)
    kernel = kinematics.build(model, G=1)
    key = kernel.build_key
    assert kernel.input_names == BINDING.reads and kernel.output_names == BINDING.writes
    runtime = type(_device._runtime()[1])
    execute = runtime.execute
    calls = []

    def observe(session, handle, call_inputs, outputs):
        result = execute(session, handle, call_inputs, outputs)
        calls.append((handle, dict(call_inputs), dict(outputs)))
        return result

    monkeypatch.setattr(runtime, 'execute', observe)
    snapshots, runs = [], []
    loaded = None
    for version, label in enumerate(ORDER, 1):
        expected = state(label)
        sim.write(**expected)
        entry = sim.read(*BINDING.reads)
        for name in BINDING.reads:
            np.testing.assert_array_equal(entry[name], expected[name], strict=True, err_msg=name)
        calls.clear()
        assert launcher.run_segment(model, data, SEGMENT, device='trn') is data is sim._data
        record = launcher.last_run()
        assert record['segment'] == SEGMENT and record['device'] == 'trn' and record['execution'] == 'chip'
        assert record['uploads'] == record['bytes_in'] == 0
        resident = model._tables[(_device.__name__, SEGMENT, SIZE, kernel.G)]
        if loaded is None:
            loaded = resident
        assert resident is loaded and resident.build_key == kernel.build_key == key
        executable, sources, targets = resident
        assert set(sources.values()) == set(BINDING.reads) and set(targets.values()) == set(BINDING.writes)
        used = kernel.sbuf_allocated
        assert used == resident.sbuf_allocated and 0 < used <= _conv.CAPACITY
        batches = []
        for start, call, event, allocation in zip(range(0, SIZE, 128), calls, record['launches'],
                                                  _device.last_allocations(), strict=True):
            handle, call_inputs, outputs = call
            assert handle is executable.model_ref
            for ports, mapping in ((call_inputs, sources), (outputs, targets)):
                for port, name in mapping.items():
                    assert ports[port] is data.tensors[name][start // 128].tensor_ref
            count = min(128, SIZE - start)
            assert event['executed'] == 'chip' and event['kernel'] == SEGMENT and event['nenv'] == count
            assert allocation == dict(kernel=SEGMENT, nenv=count, sbuf_allocated=used)
            batches.append(dict(**allocation, start=start, executed=event['executed'], seconds=event['seconds']))
        output = sim.read(*BINDING.writes)
        want = dynamic_rebind_reference(entry)
        testing.assert_fields(output, want, SEGMENT, dtype=np.float32)
        if version == 1:
            original = {name: value.copy() for name, value in output.items()}
        else:
            for name in BINDING.writes:
                np.testing.assert_array_equal(snapshots[0][1][name], original[name])
                if label == 'A':
                    np.testing.assert_array_equal(output[name], original[name])
        snapshots.append((entry, output, want))
        runs.append(dict(version=version, state=label, entry_sha256=digest(entry), output_sha256=digest(output),
                         qpos=entry['qpos'][ROWS].tolist(), launches=batches,
                         max_abs={name: float(abs(output[name] - want[name]).max()) for name in BINDING.writes}))
        for previous, recorded in zip(snapshots, runs, strict=True):
            assert digest(previous[0]) == recorded['entry_sha256'] and digest(previous[1]) == recorded['output_sha256']
    accounting = sim.accounting()
    assert accounting['device_segments'] == accounting['total_segments'] == sum(len(item['launches']) for item in runs)
    config = dict(zip(('flags', 'compile_mode', 'platform_override', 'logical_nc_config'), key[6:], strict=True))
    build = dict(segment=SEGMENT, model=DYNAMIC_REBIND_XML, target='trn2', nenv=SIZE, G=kernel.G, shapes=kernel.shapes,
                 dtypes=list(map(str, kernel.dtypes)), reads=kernel.input_names, writes=kernel.output_names,
                 config=config, sbuf_allocated=kernel.sbuf_allocated, instructions=dict(kernel.instructions))
    return snapshots, dict(build=build, rows=ROWS, runs=runs)


def collect():
    try:
        with pytest.MonkeyPatch.context() as monkeypatch:
            return dynamic_rebind_run(Sim(DYNAMIC_REBIND_XML, nenv=SIZE, device='trn'), monkeypatch)
    finally:
        launcher.set_recorder(None)


@pytest.fixture(scope='module')
def sequence():
    return collect()


@pytest.mark.parametrize('row', ROWS)
@pytest.mark.parametrize('step', range(len(ORDER)), ids=['first-A', 'B', 'second-A', 'C'])
def test_version_row(sequence, step, row):
    snapshots, _ = sequence
    entry, output, want = snapshots[step]
    first, original, _ = snapshots[0]
    changed = np.flatnonzero(entry['qpos'][row] != first['qpos'][row])
    np.testing.assert_array_equal(changed, ([], [0], [], [0, 1])[step])
    for name in BINDING.reads:
        if name != 'qpos':
            np.testing.assert_array_equal(entry[name][row], first[name][row])
    testing.assert_fields({name: output[name][row] for name in BINDING.writes},
                          {name: want[name][row] for name in BINDING.writes}, SEGMENT, dtype=np.float32)
    if step:
        for name in BINDING.writes:
            assert not np.shares_memory(output[name], original[name])


@pytest.mark.parametrize(('actual', 'wrong'), [(1, 3), (3, 1), (0, 1), (1, 2), (2, 3)])
def test_reject_wrong_version(sequence, actual, wrong):
    snapshots, _ = sequence
    with pytest.raises(AssertionError, match='xpos:'):
        testing.assert_fields(snapshots[actual][1], snapshots[wrong][2], SEGMENT, dtype=np.float32)


@pytest.fixture(scope='module')
def scene():
    from neuron_sim.runtime import conv as _conv, device as _device
    from neuron_sim.rigid.integrators.integrate_rk4 import kernel as integrate_rk4
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    mj_model = mujoco.MjModel.from_xml_string('''<mujoco>
      <option integrator="RK4" timestep=".025"/>
      <default><geom size=".1" mass="1" contype="0" conaffinity="0"/></default>
      <worldbody>
        <body><joint name="pivot" axis="0 1 0" damping=".2"/><geom pos=".3 0 0"/>
          <body pos=".5 0 0"><joint type="slide" axis="1 0 0" stiffness="4"/>
            <geom/><site pos=".1 .2 .3"/></body></body>
        <body pos="0 1 0"><joint type="ball" damping=".01"/><geom/></body>
        <body mocap="true"><site pos=".2 0 0"/></body>
      </worldbody>
      <actuator><general joint="pivot" dyntype="filter" dynprm=".2"/></actuator>
    </mujoco>''')
    model = loader.put_model(mj_model).cast(np.float32)
    assert plan.build_plan(model).steps[-1].name == 'integrate_rk4'
    bound = getclosurevars(integrate_rk4.build(model).run).nonlocals
    leaf = bound['forward'][0]
    assert leaf is kinematics.build(stage_model(model))
    assert leaf.input_names == BINDING.reads and leaf.output_names == BINDING.writes
    report = dict(target='trn2', core=_device._CORE, dtype='float32', G=leaf.G,
                  scope='preloaded snapshots; only kinematics on device',
                  buffers='per-run live NrtTensor reference ordinals, in NEFF port order',
                  metric='max abs(got-reference)/(abs(reference)+floor)/tolerance; kinematics/*',
                  references={'chip': 'chip vs reference32, chip.float32',
                              'cpu': 'reference32 vs mj_fwdPosition, float32',
                              'kernel': 'chip vs reference32, kernel'}, builds=[], runs=[])
    compile_neff, compile_leaf = _device._compile_neff, _device._compile
    residents = []

    def measure_build(kernel, folder):
        result = compile_neff(kernel, folder)
        stats = resources(Path(folder))
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        assert 0 < kernel.sbuf_allocated == stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert stats['instructions']['DMA'] > 0 and stats['neff_bytes'] > 0
        report['builds'].append(dict(stats, sbuf_peak=kernel.sbuf_peak, emitted=kernel.instructions,
                                     shapes=kernel.shapes))
        return result

    def load(kernel):
        resident = compile_leaf(kernel)
        residents.append(resident)
        report['builds'][-1].update(inputs=resident[1], outputs=resident[2])
        return resident

    with patch.object(_device, '_compile_neff', measure_build), patch.object(_device, '_compile', load):
        yield mj_model, model, bound, residents, report
    if path := os.getenv('RK4_SNAPSHOT_ISOLATION_REPORT'):
        Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def _prepare(mj_model, model, bound, nenv, seed):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan
    from tests.support import kernel_contract_checks as _testing
    rows = testing.states(mj_model, nenv, seed)
    for index, row in enumerate(rows):
        row.mocap_pos[:] = (.25, index / 256, -.5)
        row.mocap_quat[:] = (.8, 0, .6, 0)
        row.time = index / 128
        row.qvel[0] += 1
        mujoco.mj_forward(mj_model, row)
    initial = loader.put_data(mj_model, rows, model, np.float32)
    stages = [initial]

    def capture(dynamics, snapshot):
        assert dynamics is stage_model(model)
        result = launcher.run_plan(dynamics, snapshot, device='reference', nstep=0)
        stages.append(result)
        return result

    numpy_ref.run(model, initial, forward=capture)
    assert len(stages) == 4 and np.all(np.linalg.norm(initial.qvel, axis=1) > 0)
    for left, right in combinations(stages, 2):
        assert np.all(np.any(left.qpos != right.qpos, axis=1))
    rate = initial.qvel
    for index, name in enumerate(('half', 'half', 'full'), 1):
        previous, trial = stages[index - 1:index + 1]
        staged = _rk4_plan._bind(bound[name], initial, _conv.Kernel.simulate_batch,
                                 position_rate=rate, previous_qacc=previous.qacc, previous_act_dot=previous.act_dot)
        _testing.assert_kernel_fields('integrate_rk4', '*', staged,
                                      {key: getattr(trial, key) for key in _rk4_plan.STATE})
        if index < 3:
            rate = _rk4_plan._bind(bound['rotation'], trial, _conv.Kernel.simulate_batch,
                                   initial_qpos=initial.qpos)['position_rate']
    return stages


def _buffers(snapshot, fields, saved):
    from neuron_sim.runtime import device as _device
    data = _device.DeviceData(snapshot.nenv, snapshot.dtype, {}, {}, {})
    for name in fields + BINDING.writes:
        value = getattr(snapshot, name)
        data.fields[name] = value.shape[1:], value.dtype
        parts = data.tensors[name] = []
        for start in range(0, snapshot.nenv, 128):
            if name in BINDING.writes:
                parts.append(None)
                continue
            indices = np.arange(start, start + 128)
            indices[indices >= snapshot.nenv] = 0
            batch = value[indices]
            tensor = _device._upload_batch(batch, name, None)
            saved.append((tensor, batch.tobytes()))
            parts.append(tensor)
    return data


def _unchanged(saved):
    for tensor, expected in saved:
        assert tensor.numpy().tobytes() == expected, tensor.name


def _check(mj_model, model, snapshot, data):
    from neuron_sim.runtime import device as _device
    actual = {name: _device.read_field(data, name) for name in BINDING.reads}
    for name, value in actual.items():
        assert value.tobytes() == getattr(snapshot, name).tobytes(), name
    expected = replay.run(model, snapshot.replace(**actual))
    rows = []
    for index in range(data.nenv):
        row = mujoco.MjData(mj_model)
        for name, value in actual.items():
            getattr(row, name)[:] = value[index]
        mujoco.mj_fwdPosition(mj_model, row)
        rows.append(row)
    table = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())
    assert table['chip']['signed_by']
    ratios = dict(chip=0., cpu=0., kernel=0.)
    for name in BINDING.writes:
        result = _device.read_field(data, name)
        replayed = getattr(expected, name).astype(np.float64)
        assert result.shape == replayed.shape and result.dtype == np.float32
        independent = np.stack([getattr(row, name) for row in rows]).reshape(replayed.shape)
        rule = testing._entry(table['segments'], BINDING.segment, '*', name)
        chip = testing._entry(table['chip'], BINDING.segment, '*', name)
        for key, got, want, entry, tier in (('chip', result, replayed, chip, 'float32'),
                                             ('kernel', result, replayed, rule, 'kernel'),
                                             ('cpu', replayed, independent, rule, 'float32')):
            ratio = np.max(abs(got - want) / (abs(want) + entry['floor'])) / entry[tier]
            assert ratio <= 1, (key, name, ratio)
            ratios[key] = max(ratios[key], float(ratio))
    return ratios


def _run(scene, stages, repeat, fault=None):
    from neuron_sim.runtime import device as _device
    from neuron_sim.rigid.integrators.integrate_rk4 import kernel as integrate_rk4
    mj_model, model, bound, residents, report = scene
    leaf = bound['forward'][0]
    nenv = stages[0].nenv
    order = [0, 1, 2, 3, repeat, 0]
    saved = []
    initial = tuple(dict.fromkeys(integrate_rk4.BINDING.reads + BINDING.reads))
    protected = tuple(name for name in initial if getattr(stages[0], name).size)
    frames = [_buffers(stages[index], protected if not slot else BINDING.reads, saved)
              for slot, index in enumerate(order[:-1])]
    final = _buffers(stages[0], (), saved)
    for name in BINDING.reads:
        final.tensors[name] = frames[0].tensors[name].copy()
        final.fields[name] = frames[0].fields[name]
    frames.append(final)
    refs = {id(tensor.tensor_ref): index for index, (tensor, _) in enumerate(saved)}
    assert len(refs) == len(saved)
    _unchanged(saved)
    _, session = _device._runtime()
    execute = session.execute
    run_record = dict(nenv=nenv, seed=1671 + nenv, protected=protected, order=order, launches=[], ratios=[])
    for slot, (stage, data) in enumerate(zip(order, frames, strict=True)):
        expected = {name: list(data.tensors[name]) for name in BINDING.reads}
        if slot == 2 and fault:
            if fault == 'stale':
                data.tensors['qpos'][-1] = frames[1].tensors['qpos'][-1]
            else:
                data.tensors['xpos'][-1] = frames[0].tensors[fault][-1]
        events = _device._LaunchLog()

        def observe(self, handle, sources, targets, events=events, expected=expected, data=data, stage=stage):
            batch = len(events)
            build, = [index for index, item in enumerate(residents) if item[0].model_ref is handle]
            _, reads, writes = residents[build]
            assert sources.keys() == reads.keys() and targets.keys() == writes.keys()
            assert set(reads.values()) == set(BINDING.reads) and set(writes.values()) == set(BINDING.writes)
            for key, name in reads.items():
                assert sources[key] is expected[name][batch].tensor_ref, f'wrong input {name}'
            for key, name in writes.items():
                assert targets[key] is data.tensors[name][batch].tensor_ref
                assert id(targets[key]) not in refs, 'write to live buffer'
                refs[id(targets[key])] = len(refs)
            run_record['launches'].append(dict(stage=stage, batch=batch, build=build,
                                               inputs=[refs[id(sources[key])] for key in reads],
                                               outputs=[refs[id(targets[key])] for key in writes]))
            return execute(handle, sources, targets)

        start = len(run_record['launches'])
        with patch.object(type(session), 'execute', observe):
            _device._launch(stage_model(model), data, leaf, events)
        assert data.written == set(BINDING.writes)
        assert [event['nenv'] for event in events] == [min(128, nenv - row) for row in range(0, nenv, 128)]
        for record, event, alloc in zip(run_record['launches'][start:], events, events.allocations, strict=True):
            assert event['executed'] == 'chip' and event['kernel'] == leaf.segment and event['seconds'] > 0
            stats = report['builds'][record['build']]
            assert event['instructions'] == stats['emitted'] and event['sbuf_peak'] == stats['sbuf_peak']
            assert alloc['sbuf_allocated'] == stats['sbuf_bytes_per_partition']
            record.update({key: event[key] for key in ('kernel', 'executed', 'nenv', 'seconds')})
        _unchanged(saved)
        run_record['ratios'].append(_check(mj_model, model, stages[stage], data))
        for name in BINDING.writes:
            for batch, tensor in enumerate(data.tensors[name]):
                value = tensor.numpy().tobytes()
                if slot != stage:
                    assert value == frames[stage].tensors[name][batch].numpy().tobytes()
                saved.append((tensor, value))
    report['runs'].append(run_record)


@pytest.fixture(scope='module', params=[1, 17, 128, 129])
def stages(scene, request):
    return _prepare(*scene[:3], request.param, 1671 + request.param)


@pytest.mark.parametrize('repeat', [1, 2, 3])
def test_snapshot_isolation(scene, stages, repeat):
    _run(scene, stages, repeat)


@pytest.mark.parametrize('fault', ['qpos', 'xpos', 'stale'])
def test_reject_live_alias_or_previous_stage(scene, stages, fault):
    with pytest.raises(AssertionError, match='wrong input qpos' if fault == 'stale' else 'write to live buffer'):
        _run(scene, stages, 1, fault)
