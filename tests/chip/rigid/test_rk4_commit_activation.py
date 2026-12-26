"""Trainium replay of the final activation commit only, not the RK4 stages."""

import hashlib
from itertools import product

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.rigid.integrators.rk4_finish_act import rk4_finish_act
from tests.support.chip_probe import Probe, inline
from tests.rigid.integrators import test_rk4_final_activation_replay as replay
from tests.primitives.test_prim_recip import program
from tests.rigid.integrators.test_rk4_finish_act import _model
from tests.chip.rigid.test_rk4_stage_state import _field, _increment

pytestmark = pytest.mark.chip

packet = replay.packet


def _probe(model, fault=None):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_commit_activation as _rk4_commit_activation
    width = model.na
    target = model.nu

    def emit(context, frame):
        original = frame.cols(target + 2 * width, width)
        stage = frame.cols(target + 3 * width, width)
        delta = frame.cols(target + 4 * width, width)
        result = _rk4_commit_activation.emit(context, model, stage if fault == 'stage' else original, delta)
        output = context.temp(*frame.shape)
        context.issue('copy', output, frame)
        context.issue('copy', output.cols(target, width), result)
        if fault == 'channel':
            context.issue('copy', output.cols(target + 1), result.cols(0))
        if fault == 'neighbor':
            context.issue('copy', output.cols(target + width), result.cols(0))
        context.release(result)
        return output

    shape = (128, 1, 1, target + 5 * width)
    function, context = program(emit, shape)
    assert context.slot_bytes <= _conv.CAPACITY
    return Probe(inline('rk4_commit_activation', context, function, np.empty(shape, np.float32)))


def _frame(model, original, delta):
    rows = np.arange(len(original), dtype=np.float32)[:, None] / 1024
    ctrl = rows + np.arange(model.nu, dtype=np.float32) + 10
    act_dot = rows - np.arange(model.na, dtype=np.float32) - 20
    stage = original + np.array([-2., 3.], np.float32)
    return np.column_stack((ctrl, np.full_like(original, -99), act_dot, original, stage, delta))


def _check(model, output, frame, expected):
    from tests.support import kernel_contract_checks as _testing
    start, stop = model.nu, model.nu + model.na
    for guard in (slice(None, start), slice(stop, None)):
        np.testing.assert_array_equal(output[:, guard].view('u4'), frame[:, guard].view('u4'), err_msg='guard')
    actual = output[:len(expected), start:stop]
    addresses = [int(base + offset) for base, count in zip(model.actuator_actadr, model.actuator_actnum, strict=True)
                 for offset in range(count)]
    assert sorted(addresses) == list(range(model.na))
    for address in addresses:
        column = slice(address, address + 1)
        _testing.assert_kernel_fields('integrate_rk4', 'actuator', {'act': actual[:, column]},
                                      {'act': expected[:, column]})
    return np.max(np.abs(actual.astype(np.float64) - expected), axis=0).tolist()


def _run(probe, model, original, delta, expected, case):
    assert original.shape == delta.shape == expected.shape == (len(original), model.na)
    assert original.dtype == delta.dtype == expected.dtype == np.float32
    frame = _frame(model, original, delta)
    padded = np.concatenate((frame, np.repeat(frame[:1], -len(frame) % 128, axis=0)))
    probe.bind(padded[:, None, None, :])
    durations = []
    for repeat in range(2):
        durations.append(probe.launch())
        assert len(durations[-1]) == len(padded) // 128
        result, = probe.read()
        assert result.shape == (len(padded), 1, 1, padded.shape[1])
        _check(model, result[:, 0, 0], padded, expected)
        if repeat == 0:
            first = result.copy()
        else:
            np.testing.assert_array_equal(first.view('u4'), result.view('u4'))


def test_replay_packet(packet):
    with np.load(packet, allow_pickle=False) as inputs, np.load(packet.parent / 'reference.npz') as reference:
        mjm = mujoco.MjModel.from_binary_path('model.mjb', {'model.mjb': inputs['mjb'].tobytes()})
        model = loader.put_model(mjm).cast(np.float32)
        _run(_probe(model), model, inputs['act'], inputs['act_increment'], reference['act'], 'replay')


@pytest.fixture(scope='module')
def commit():
    model = loader.put_model(_model()).cast(np.float32)
    return model, _probe(model)


def _inputs(nenv, case):
    rows = np.arange(nenv, dtype=np.float32)
    original = np.column_stack((.125 + rows / 512, -.625 + rows / 512))
    delta = np.zeros_like(original)
    sign = np.where(rows % 2, -1, 1).astype(np.float32)
    if case in ('integrator', 'both'):
        delta[:, 0] = sign * (.25 + rows / 256)
    if case in ('filterexact', 'both'):
        delta[:, 1] = -sign * (.375 + rows / 512)
    return original, delta


@pytest.mark.parametrize('nenv', [128, 129])
@pytest.mark.parametrize('case', ['zero', 'integrator', 'filterexact', 'both'])
def test_activation_commit(commit, nenv, case):
    model, probe = commit
    original, delta = _inputs(nenv, case)
    _run(probe, model, original, delta, rk4_finish_act(model, original, delta), case)


@pytest.mark.parametrize('fault', ['stage', 'channel', 'neighbor'])
def test_reject_wrong_commit(fault):
    model = loader.put_model(_model()).cast(np.float32)
    original, delta = _inputs(129, 'both')
    expected = rk4_finish_act(model, original, delta)
    probe = _probe(model, fault)
    with pytest.raises(AssertionError, match='guard' if fault == 'neighbor' else 'act:'):
        _run(probe, model, original, delta, expected, fault)


STEP = 0.125
STATE = ('qpos', 'qvel', 'act', 'time')
RATES = ('position_rate', 'qacc', 'act_dot')
DELTAS = ('dq', 'dv', 'da')
SIZES = (1, 7, 129)
XML = f'''<mujoco><option timestep="{STEP}" integrator="RK4"/>
<worldbody><body><joint name="rail" type="slide"/><geom size=".1"/>
<body><joint type="ball"/><geom size=".1"/>
<body><joint name="arm" type="hinge"/><geom size=".1"/></body></body></body></worldbody>
<actuator><general joint="rail" dyntype="integrator"/><general joint="arm" dyntype="integrator"/></actuator>
</mujoco>'''


def _build():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_commit_activation as _rk4_commit_activation, rk4_final_increment as _rk4_final_increment, rk4_plan as _rk4_plan
    from neuron_sim.rigid.integrators.rk4_final_position import kernel as _rk4_final_position
    from neuron_sim.rigid.integrators.rk4_final_velocity import kernel as _rk4_final_velocity
    from neuron_sim.rigid.integrators.rk4_stage_state import kernel as _rk4_stage_state
    from neuron_sim.rigid.integrators.rk4_stage_time import kernel as _rk4_stage_time
    mjm = mujoco.MjModel.from_xml_string(XML)
    model = loader.put_model(mjm).cast(np.float32)
    context = _conv.Context(1)
    start = tuple(context.temp(1, width) for width in (model.nq, model.nv, model.na, 1))
    rates = tuple(context.temp(4, width) for width in (model.nv, model.nv, model.na))
    inputs = dict(zip(STATE + RATES, start + rates, strict=True))
    outputs = {}
    for row, duration in enumerate((STEP / 2, STEP / 2, STEP)):
        trial = _rk4_stage_state.emit(context, model, *start, *(rate.rows(row, 1) for rate in rates), duration)
        outputs.update({f'k{row + 2}_{name}': tile for name, tile in zip(STATE, trial, strict=True)})
    delta = _rk4_final_increment.emit(context, *rates, STEP)
    outputs.update(zip(DELTAS, delta, strict=True))
    outputs.update(end_qpos=_rk4_final_position.emit(context, model, start[0], delta[0]),
                   end_qvel=_rk4_final_velocity.emit(context, start[1], delta[1]),
                   end_act=_rk4_commit_activation.emit(context, model, start[2], delta[2]),
                   end_time=_rk4_stage_time.emit(context, start[3], STEP, 3))
    outputs.update({f'start_{name}': inputs[name] for name in STATE})
    probe = Probe(_rk4_plan._leaf('rk4_cancel', context, inputs.items(), outputs.items()))
    assert max(context.peak, probe.stats['sbuf_bytes_per_partition']) <= _conv.CAPACITY
    return mjm, probe


def _rk4_cancel_inputs(size, partial):
    rng = np.random.default_rng(1592 + size)
    position = rng.uniform(-1, 1, (size, 6))
    position[:, 1:5] /= np.linalg.norm(position[:, 1:5], axis=1, keepdims=True)
    data = dict(qpos=position.astype('f'), qvel=rng.uniform(-.5, .5, (size, 5)).astype('f'),
                act=rng.uniform(.1, .8, (size, 2)).astype('f'), time=np.arange(1, size + 1, dtype='f')[:, None] / 32)
    profiles = ((3, -5, 8, -9), (-6, 7, -5, 2), (9, -7, 4, -3))
    for name, profile, width in zip(RATES, profiles, (5, 5, 2), strict=True):
        scale = rng.integers(8, 25, (size, 1, width)).astype('f') / 16
        scale[:, :, 1::2] *= -1
        data[name] = scale * np.array(profile, 'f')[None, :, None]
        if partial:
            data[name][:, 3] *= .875
    return data


def _advance(model, data, delta, duration):
    position = data['qpos'].astype(float)
    for coordinates, tangent in zip(position, delta[0], strict=True):
        mujoco.mj_integratePos(model, coordinates, tangent, 1.)
    return dict(qpos=position, qvel=data['qvel'] + delta[1], act=data['act'] + delta[2],
                time=data['time'].astype(float) + duration)


def _reference(model, data):
    rates = [data[name].astype(float) for name in RATES]
    terms = [rate * np.array([1., 2., 2., 1.])[None, :, None] * STEP / 6 for rate in rates]
    states = {'end': _advance(model, data, [parts.sum(axis=1) for parts in terms], STEP)}
    for row, fraction in enumerate((.5, .5, 1.)):
        duration = fraction * STEP
        states[f'k{row + 2}'] = _advance(model, data, [rate[:, row] * duration for rate in rates], duration)
    return terms, states


def _rk4_cancel_run(graph, data):
    model, probe = graph
    size = len(data['time'])
    lanes = np.arange(size + (-size % 128)) % size
    packed = {name: data[name][lanes].reshape(len(lanes), 1, -1, data[name].shape[-1]) for name in probe.kernel.reads}
    probe.bind(*packed.values())
    timings = probe.launch()
    assert len(timings) == len(lanes) // 128 and min(timings) > 0
    readback = probe.view.read(*probe.kernel.reads, *probe.kernel.writes)
    for name, value in packed.items():
        np.testing.assert_array_equal(readback[name].view('u4'), value.view('u4'), err_msg=name)
    actual = {name: readback[name][:size, 0, 0] for name in probe.kernel.writes}
    for name in STATE:
        np.testing.assert_array_equal(actual['start_' + name].view('u4'), data[name].view('u4'), err_msg=name)
    terms, states = _reference(model, data)
    errors = {key + '_' + name: _field(name, actual[key + '_' + name], value)
              for key, state in states.items() for name, value in state.items()}
    ratios = {}
    for name, parts in zip(DELTAS, terms, strict=True):
        assert actual[name].shape == parts[:, 0].shape and actual[name].dtype == np.float32
        errors[name], ratios[name] = _increment(actual[name], parts)
    record = dict(nenv=size, launch_us=timings, max_abs=errors, increment_error_over_bound=ratios)
    for label, names in (('inputs', probe.kernel.reads), ('outputs', probe.kernel.writes)):
        values = [readback[name][:size, 0] for name in names]
        record[label + '_sha256'] = hashlib.sha256(b''.join(value.tobytes() for value in values)).hexdigest()
        record[label + '_last'] = {name: value[-1].tolist() for name, value in zip(names, values, strict=True)}
    return actual, record


@pytest.fixture(scope='module')
def graph():
    return _build()


@pytest.mark.parametrize('size,partial', list(product(SIZES, (False, True))))
def test_cancellation(graph, size, partial):
    data = _rk4_cancel_inputs(size, partial)
    _, states = _reference(graph[0], data)
    actual, _ = _rk4_cancel_run(graph, data)
    for name in RATES:
        parts = data[name] * np.array([1, 2, 2, 1])[None, :, None]
        residual = abs(parts.sum(axis=1))
        assert np.all(residual < abs(parts).sum(axis=1))
        assert np.all(residual > 0) if partial else np.all(residual == 0)
    for stage in ('k2', 'k3', 'k4'):
        for name in STATE[:3]:
            with pytest.raises(AssertionError, match=f'^{name}:'):
                _field(name, actual['end_' + name], states[stage][name])


@pytest.mark.parametrize('channel,row', list(product(range(3), range(4))))
def test_single_stage(graph, channel, row):
    data = _rk4_cancel_inputs(7, False)
    base, _ = _rk4_cancel_run(graph, data)
    data[RATES[channel]][:, row] += 1.5
    changed, _ = _rk4_cancel_run(graph, data)
    for index, name in enumerate(DELTAS):
        if index == channel:
            assert np.all(changed[name] > base[name])
        else:
            np.testing.assert_array_equal(changed[name], base[name])
        for stage in range(2, 5):
            key = f'k{stage}_{STATE[index]}'
            if index == channel and stage == row + 2:
                assert not np.array_equal(changed[key], base[key])
            else:
                np.testing.assert_array_equal(changed[key], base[key])


def test_equal_middle_weights(graph):
    data = _rk4_cancel_inputs(129, True)
    terms, states = _reference(graph[0], data)
    swapped = data | {name: data[name][:, [0, 2, 1, 3]] for name in RATES}
    actual, _ = _rk4_cancel_run(graph, swapped)
    for name, parts in zip(DELTAS, terms, strict=True):
        _increment(actual[name], parts)
    for name in STATE[:3]:
        _field(name, actual['end_' + name], states['end'][name])
        for stage in ('k3', 'k4'):
            with pytest.raises(AssertionError, match=f'^{name}:'):
                _field(name, actual[stage + '_' + name], states[stage][name])


@pytest.mark.parametrize('row,source', [(row, None) for row in range(4)] + [(3, 0), (0, 3)])
def test_missing_or_repeated_stage(graph, row, source):
    data = _rk4_cancel_inputs(7, True)
    terms, states = _reference(graph[0], data)
    for name in RATES:
        data[name][:, row] = 0 if source is None else data[name][:, source]
    actual, _ = _rk4_cancel_run(graph, data)
    for name, parts in zip(DELTAS, terms, strict=True):
        with pytest.raises(AssertionError):
            _increment(actual[name], parts)
    for name in STATE[:3]:
        with pytest.raises(AssertionError, match=f'^{name}:'):
            _field(name, actual['end_' + name], states['end'][name])
