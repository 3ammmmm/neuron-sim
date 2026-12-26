"""Replay six-row elliptic contacts through the resident CONTACT sensor kernel."""

import json
from collections import Counter
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import launcher, loader
from neuron_sim.sensors.contact.sensor_contact import reference as numpy_ref
from tests.support import fixtures as testing
from tests.support.segment_chip_measure import harness_path, metrics, mjref
from tests.support.chip_probe import ENGINES
from tests.sensors.contact.test_contact_maxforce_writeback_behaviour_2 import _interval, _solve
from tests.sensors.contact.test_sensor_reduction_scope import CASES, MODES, WIDTH, _reference
from tests.runtime.test_contact_sensor_four_modes_batch129 import _check_rows

pytestmark = pytest.mark.chip

XML = '''<mujoco><option cone="elliptic"/><default><geom condim="6" friction="1 .3 .2"/></default>
  <worldbody><geom name="floor" type="plane" size="3 3 .1"/>
    <body name="bar" pos="0 0 .19"><freejoint/>
      <geom name="left" pos="-.5 0 0" size=".2"/><geom name="right" pos=".5 0 0" size=".2"/>
    </body></worldbody><sensor><clock/>
    <contact geom1="floor" reduce="none" num="2" data="found force torque pos"/>
    <contact body1="bar" reduce="netforce" data="found force torque pos"/>
    <contact geom1="left" geom2="floor" reduce="netforce" data="found force torque pos"/>
    <clock/></sensor></mujoco>'''
FORCE, TORQUE, POS = slice(1, 4), slice(4, 7), slice(7, 10)
CONTACT_MOMENT_CASES = ('arms', 'left', 'right', 'both', 'tie', 'normal', 'unloaded', 'zero')

SEGMENT = 'sensor_contact'
SIZES = (4, 128, 129)
CHANNELS = (*MODES, 'subset')
FRAMES = ((4, 5, 1, 3, 2), (1, 2, 4, 5, 3))


def _snapshot(source, dtype, case, layout, lane):
    state = mujoco.MjData(source)
    state.qpos[:2] = np.array([.071 * lane, -.113 * lane], dtype)
    if layout:
        state.qpos[3:] = np.array([.8, 0, 0, .6], dtype)
    if case == 'empty':
        state.qpos[2] = 1
    mujoco.mj_forward(source, state)
    if case == 'empty':
        assert not state.ncon
        return state
    floor, left, right = (source.geom(name).id for name in ('floor', 'left', 'right'))
    np.testing.assert_array_equal(state.contact.geom, [[floor, left], [floor, right]])
    np.testing.assert_array_equal(state.contact.dim, [6, 6])
    np.testing.assert_array_equal(state.contact.efc_address, [0, 6])
    loads = np.array([[3.1, .71, -.23, .11, -.03, .05], [1.7, -.42, .31, -.07, .06, .02]])
    if case in ('arms', 'right', 'normal'):
        loads[0, 3:] = 0
    if case in ('arms', 'left', 'normal'):
        loads[1, 3:] = 0
    if case == 'tie':
        loads[1, :3] = loads[0, :3] * [1, -1, -1]
    if case == 'normal':
        loads[:, 1:3] = 0
    if case == 'unloaded':
        loads[1] = 0
    if case == 'zero':
        loads[:] = 0
    state.efc_force[:] = (loads * (1 + lane / 8)).ravel()
    if dtype == np.float32:
        mjref.round_data_f32(state)
    for slot in range(2):
        wrench = np.empty(6)
        mujoco.mj_contactForce(source, state, slot, wrench)
        np.testing.assert_array_equal(wrench, state.efc_force.reshape(2, 6)[slot])
    return state


def _bank(dtype):
    source = mujoco.MjModel.from_xml_string(XML)
    if dtype == np.float32:
        source = mjref.round_model_f32(source)
    model = loader.put_model(source)
    states = [_snapshot(source, dtype, case, layout, lane)
              for case in CONTACT_MOMENT_CASES for layout in range(2) for lane in range(4) for _ in range(2)]
    states.append(_snapshot(source, dtype, 'empty', 0, 0))
    data = loader.put_data(source, states, model, dtype)
    changes = {}
    for name in vars(data):
        if name.startswith('contact_') or name in ('efc_active', 'efc_force'):
            values = getattr(data, name).copy()
            slots = values.reshape(len(states), 2, -1)
            slots[1::2] = slots[1::2, ::-1].copy()
            changes[name] = values
    data = data.replace(**changes, sensordata=np.full_like(data.sensordata, -73))
    for state in states[1::2]:
        for field in ('geom', 'pos', 'frame', 'dist'):
            values = getattr(state.contact, field)
            values[:] = values[::-1].copy()
        rows = state.efc_force.reshape(2, 6)
        rows[:] = rows[::-1].copy()
    for state in states:
        state.sensordata[:] = -73
        mujoco.mj_sensorAcc(source, state)
    return source, model, states, data


@harness_path()
def _contacts(source, states, got, dtype):
    records = [mjref.contacts(source, state) for state in states]
    replay = [metrics.replay32_source(source, state.geom_xpos, state.geom_xmat, record)
              for state, record in zip(states, records, strict=True)]
    match = metrics.match_contacts(source, records, got, 'contact_assemble', metrics.Tolerances.load(),
                                   np.dtype(dtype).name, dtype, params=True, pointwise=dtype == np.float64,
                                   replay=replay)
    for result in match.results:
        assert result.ok, result.line()
    np.testing.assert_array_equal(got['contact_geom'][:-1], [state.contact.geom for state in states[:-1]])


def _contact_moment_check(actual, expected):
    testing.assert_fields({'sensordata': actual}, {'sensordata': expected}, 'sensor_acc', dtype=actual.dtype)


def _moments(states, expected):
    raw = expected[:-1, 1:21].reshape(-1, 2, 10)
    frames = np.stack([state.contact.frame for state in states[:-1]]).reshape(-1, 2, 3, 3)
    world = -np.einsum('esij,eski->eskj', frames, raw[..., 1:7].reshape(-1, 2, 2, 3))
    force, intrinsic = world[:, :, 0], world[:, :, 1]
    weights = np.linalg.norm(force, axis=-1, keepdims=True)
    point = (weights * raw[..., POS]).sum(1) / np.maximum(weights.sum(1), mujoco.mjMINVAL)
    moment = np.cross(raw[..., POS] - point[:, None], force).sum(1)
    return point, force.sum(1), moment, intrinsic.sum(1)


def _contact_moment_launch(model, data):
    from neuron_sim.runtime import device as _device
    from neuron_sim.sensors.contact.sensor_contact import kernel as sensor_contact

    kernel = sensor_contact.build(model)
    resident = _device.upload(model, data)
    launches = []
    _device._launch(model, resident, kernel, launches)
    assert [(entry['executed'], entry['nenv']) for entry in launches] == [('chip', 128), ('chip', 1)]
    got = loader.get_data(model, resident)
    for name in kernel.input_names:
        if name != 'sensordata':
            np.testing.assert_array_equal(_device.read_field(resident, name), getattr(data, name), strict=True)
    return got, launches


@pytest.fixture(scope='module', params=[np.float64, np.float32])
def readings(request):
    from tests.support import kernel_contract_checks as _testing

    dtype = request.param
    source, model, states, data = _bank(dtype)
    expected = np.stack([state.sensordata for state in states])
    reference = numpy_ref.run(model, data)
    _contact_moment_check(reference.sensordata, expected)
    if dtype == np.float32:
        got, launches = _contact_moment_launch(model, data)
        _testing.assert_kernel_fields('sensor_acc', '*', {'sensordata': got['sensordata']},
                                      {'sensordata': reference.sensordata})
    else:
        got = loader.get_data(model, reference)
    _contacts(source, states, got, dtype)
    actual = got['sensordata']
    _contact_moment_check(actual, expected)
    np.testing.assert_array_equal(actual[:, [0, -1]], -73)
    np.testing.assert_array_equal(actual[-1, 1:-1], 0)
    point, force, moment, intrinsic = _moments(states, expected)
    net = actual[:-1, 21:31]
    _contact_moment_check(net[:, POS], point)
    _contact_moment_check(net[:, FORCE], force)
    _contact_moment_check(net[:, TORQUE] - intrinsic.astype(dtype), moment)
    grouped = actual[:-1, 1:-1].reshape(len(CONTACT_MOMENT_CASES), 2, 4, 2, 4, 10)
    return grouped, intrinsic.reshape(len(CONTACT_MOMENT_CASES), 2, 4, 2, 3)


@pytest.mark.parametrize('case', CONTACT_MOMENT_CASES)
def test_distribution(readings, case):
    bank, intrinsic = readings
    group = bank[CONTACT_MOMENT_CASES.index(case)]
    np.testing.assert_array_equal(group[:, :, 0, :2], group[:, :, 1, 1::-1])
    np.testing.assert_array_equal(group[:, :, 0, 2:], group[:, :, 1, 2:])
    raw = group[:, :, 0, :2]
    net = group[:, :, 0, 2]
    left = group[:, :, 0, 3]
    np.testing.assert_array_equal(net[..., 0], 2)
    np.testing.assert_array_equal(left[..., 0], 1)
    np.testing.assert_array_equal(raw[0, ..., 1:7], raw[1, ..., 1:7])
    np.testing.assert_array_equal(net[0, :, FORCE], net[1, :, FORCE])
    assert np.all(np.any(raw[0, ..., POS] != raw[1, ..., POS], axis=-1))
    if case not in ('zero', 'unloaded', 'normal'):
        assert np.all(np.any(net[0, :, TORQUE] != net[1, :, TORQUE], axis=-1))
    if case in ('left', 'right', 'both'):
        arms = bank[CONTACT_MOMENT_CASES.index('arms'), :, :, 0, 2]
        _contact_moment_check(net[..., TORQUE] - arms[..., TORQUE], intrinsic[CONTACT_MOMENT_CASES.index(case), :, :, 0])
    if case == 'zero':
        np.testing.assert_array_equal(net[..., 1:], 0)


@pytest.mark.parametrize('fault', ['drop_arm', 'cross_slots'])
def test_reject_fault(monkeypatch, fault):
    from neuron_sim.primitives.vector_math import kernel as _math
    from neuron_sim.sensors.contact.sensor_contact import kernel as sensor_contact

    source, model, states, data = _bank(np.float32)
    cross = _math.emit_cross

    def broken(cx, arm, force):
        if fault == 'drop_arm':
            return sensor_contact._filled(cx, 2, 3)
        swapped = cx.temp(2, 3)
        for slot in range(2):
            cx.issue('copy', swapped.rows(slot, 1), arm.rows(1 - slot, 1))
        result = cross(cx, swapped, force)
        cx.release(swapped)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(_math, 'emit_cross', broken)
        got, launches = _contact_moment_launch(model, data)
    expected = np.stack([state.sensordata for state in states])
    actual = got['sensordata']
    assert np.isfinite(actual).all()
    _contact_moment_check(actual[:, :25], expected[:, :25])
    _contact_moment_check(actual[:, 28:31], expected[:, 28:31])
    with pytest.raises(AssertionError, match='sensordata:'):
        _contact_moment_check(actual[:, 25:28], expected[:, 25:28])


def _scene():
    bodies = ''.join(f'<body pos="{offset} 0 0"><freejoint/><geom name="{name}" size=".25"/></body>'
                     for offset, name in zip((-1, 0, 1), ('left', 'middle', 'right'), strict=True))
    sensors = []
    for name in CHANNELS:
        mode = 'maxforce' if name == 'subset' else name
        target = 'geom2="left"' if name == 'subset' else ''
        fields = 'force' if mode == 'netforce' else 'found force dist pos'
        count = 2 if mode == 'none' else 1
        sensors.append(f'<contact name="{name}" geom1="floor" {target} reduce="{mode}" '
                       f'num="{count}" data="{fields}"/>')
    return mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="elliptic"/>
      <worldbody><geom name="floor" type="plane" size="3 3 .125"/>{bodies}</worldbody>
      <sensor><clock/>{''.join(sensors)}<clock/></sensor></mujoco>''')


def _frame(source, model, dtype, nenv, phase, previous):
    cases = FRAMES[phase]
    states = [_solve(source, dtype, *CASES[cases[lane % len(cases)]]) for lane in range(nenv)]
    data = loader.put_data(source, states, model, dtype)
    _check_rows(source, model, data, states)
    if previous is None:
        previous = -np.arange(1, data.sensordata.size + 1, dtype=dtype).reshape(data.sensordata.shape)
    return states, data.replace(sensordata=previous.copy())


def _check(source, states, before, actual, reference=None):
    from tests.support import kernel_contract_checks as _testing

    np.testing.assert_array_equal(actual[:, [0, -1]], before[:, [0, -1]])
    rule = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']['sensor_acc']['*']['sensordata']
    ratios = {}
    for name in CHANNELS:
        region = _interval(source, name)
        reading = actual[:, region]
        expected, tied = _reference(source, states, name, reading)
        got = {'sensordata': reading}
        testing.assert_fields(got, {'sensordata': expected}, 'sensor_acc', dtype=actual.dtype)
        if reference is not None:
            target = reference[:, region].copy()
            target[tied] = expected[tied]
            _testing.assert_kernel_fields('sensor_acc', '*', got, {'sensordata': target})
        if name != 'netforce':
            records = reading.reshape(len(states), -1, WIDTH)
            np.testing.assert_array_equal(records[..., 0], expected[:, ::WIDTH])
            np.testing.assert_array_equal(records[expected[:, ::WIDTH] == 0], 0)
        else:
            np.testing.assert_array_equal(reading[[state.ncon == 0 for state in states]], 0)
        error = abs(reading - expected) / (abs(expected) + rule['floor'])
        ratios[name] = float(error.max() / rule[actual.dtype.name])
    return ratios


def _launch(model, data, kernel):
    from neuron_sim.runtime import conv as _conv, device as _device

    start = perf_counter()
    resident = launcher.run_segment(model, data, SEGMENT, device='trn')
    elapsed = perf_counter() - start
    log = launcher.last_run()
    assert log['execution'] == 'chip' and log['kernel'] == ops.label('sensor_contact', 'kernel')
    assert 0 < log['sbuf_peak'] == kernel.sbuf_peak <= _conv.CAPACITY
    assert 0 < kernel.sbuf_allocated <= _conv.CAPACITY
    sizes = [min(128, data.nenv - offset) for offset in range(0, data.nenv, 128)]
    assert _device.last_allocations() == [dict(kernel=SEGMENT, nenv=size, sbuf_allocated=kernel.sbuf_allocated)
                                          for size in sizes]
    for event, size in zip(log['launches'], sizes, strict=True):
        assert event['kernel'] == SEGMENT and event['executed'] == 'chip' and event['nenv'] == size
        assert event['instructions'] == kernel.instructions and event['seconds'] > 0
    return _device.read_field(resident, 'sensordata'), elapsed, [event['seconds'] for event in log['launches']]


def _measure(nenv):
    from tests.support.mujoco_reference import mjref
    from nki.compiler import driver
    from neuron_sim.sensors.contact.sensor_contact import kernel as sensor_contact

    source = mjref.round_model_f32(_scene())
    model = loader.put_model(source).cast(np.float32)
    kernel = sensor_contact.build(model)
    assert kernel.sbuf_allocated is None and sensor_contact.BINDING is numpy_ref.BINDING
    compile_neff = driver._compile_bir_to_neff
    builds = []

    def observe(graph, options, inputs):
        compiled = compile_neff(graph, options, inputs)
        folder = Path(options.artifacts_dir)
        path, = (folder / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
        function, = json.loads(path.read_text())['functions']
        counts = Counter(ins['engine'] for block in function['blocks'] for ins in block['instructions'])
        assert counts and counts.keys() <= ENGINES.keys()
        builds.append({name: counts[key] for key, name in ENGINES.items()})
        return compiled

    previous = None
    frames = []
    samples = []
    with patch.object(driver, '_compile_bir_to_neff', observe):
        for phase in range(len(FRAMES)):
            states, data = _frame(source, model, np.float32, nenv, phase, previous)
            reference = numpy_ref.run(model, data).sensordata
            _check(source, states, data.sensordata, reference)
            actual, _, _ = _launch(model, data, kernel)
            ratios = _check(source, states, data.sensordata, actual, reference)
            times, launches = [], []
            for _ in range(5):
                again, seconds, events = _launch(model, data, kernel)
                _check(source, states, data.sensordata, again, reference)
                times.append(seconds)
                launches.append(events)
            frames.append(dict(cases=FRAMES[phase], contact_histogram=dict(Counter(state.ncon for state in states)),
                               max_error_over_C_limit=ratios, seconds=times, launch_seconds=launches,
                               best_env_per_second=nenv / min(times)))
            samples.append((states, data.sensordata, actual))
            previous = actual
    instructions, = builds
    report = dict(nenv=nenv, frames=frames, sbuf_peak=kernel.sbuf_peak, sbuf_allocated=kernel.sbuf_allocated,
                  emitted=kernel.instructions, compiled_instructions=instructions)
    return source, samples, report, model


@pytest.fixture(scope='module', params=SIZES)
def measured(request):
    with pytest.MonkeyPatch.context():
        yield _measure(request.param)


@pytest.mark.parametrize('fault', ('stale', 'wrong_object', 'wrong_reduction'))
def test_reject_wrong_readout(measured, fault):
    source, samples, _, _ = measured
    states, before, actual = samples[1]
    bad = actual.copy()
    if fault == 'stale':
        bad[-1] = samples[0][2][-1]
    elif fault == 'wrong_object':
        bad[1, _interval(source, 'subset')] = actual[1, _interval(source, 'maxforce')]
    else:
        bad[2, _interval(source, 'maxforce')] = actual[2, _interval(source, 'mindist')]
    with pytest.raises(AssertionError, match='sensordata'):
        _check(source, states, before, bad)


def test_reject_other_solve_force(measured):
    from neuron_sim.sensors.contact.sensor_contact import kernel as sensor_contact

    source, samples, report, model = measured
    states, before, actual = samples[0]
    heights, speed = CASES[FRAMES[0][0]]
    other = _solve(source, np.float32, heights, -speed)
    np.testing.assert_array_equal(other.contact.geom, states[0].contact.geom)
    np.testing.assert_array_equal(other.contact.efc_address, states[0].contact.efc_address)
    data = loader.put_data(source, [other, *states[1:]], model, np.float32)
    bad, _, _ = _launch(model, data.replace(sensordata=before), sensor_contact.build(model))
    assert len(bad) == report['nenv']
    np.testing.assert_array_equal(bad[1:], actual[1:])
    with pytest.raises(AssertionError, match='sensordata'):
        _check(source, states, before, bad)


@pytest.mark.parametrize('nenv', SIZES)
def test_float64_C(nenv, monkeypatch):
    source = _scene()
    model = loader.put_model(source).cast(np.float64)
    previous = None
    for phase in range(len(FRAMES)):
        states, data = _frame(source, model, np.float64, nenv, phase, previous)
        previous = numpy_ref.run(model, data).sensordata
        _check(source, states, data.sensordata, previous)
