"""Independent slide-joint RK4 leaf with prescribed acceleration samples."""

from dataclasses import replace
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from tests.support.chip_probe import Probe
from tests.chip.rigid.test_rk4_stage_state import STEP, XML, _field, _finish, _reference, _run, _stages

pytestmark = pytest.mark.chip

RK4_ROTATION_STEP = .125
SIZES = (1, 7, 128, 129)
ROTATIONS = ((slice(3, 7), slice(3, 6)), (slice(8, 12), slice(7, 10)))
WEIGHTS = RK4_ROTATION_STEP * np.array([1., 2., 2., 1.])[None, :, None] / 6
RK4_ROTATION_XML = f'''<mujoco><option integrator="RK4" timestep="{RK4_ROTATION_STEP}"/><worldbody>
<body><freejoint/><geom size=".1"/></body>
<body><joint type="hinge"/><geom size=".1"/></body>
<body><joint type="ball"/><geom size=".1"/></body>
<body><joint type="slide"/><geom size=".1"/></body>
</worldbody></mujoco>'''


def _rk4_rotation_finish(model):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_final_increment as _rk4_final_increment, rk4_plan as _rk4_plan
    from neuron_sim.rigid.integrators.rk4_final_position import kernel as _rk4_final_position
    from neuron_sim.rigid.integrators.rk4_final_velocity import kernel as _rk4_final_velocity
    from neuron_sim.rigid.integrators.rk4_stage_time import kernel as _rk4_stage_time
    context = _conv.Context(1)
    start = context.temp(1, model.nq)
    rates, acc = context.temp(4, model.nv), context.temp(4, model.nv)
    dq, dv, _ = _rk4_final_increment.emit(context, rates, acc, context.temp(4, 0), RK4_ROTATION_STEP)
    position = _rk4_final_position.emit(context, model, start, dq)
    velocity = _rk4_final_velocity.emit(context, rates.rows(0, 1), dv)
    clock = context.temp(1, 1)
    end = _rk4_stage_time.emit(context, clock, RK4_ROTATION_STEP, 3)
    ports = [('start', start), ('rates', rates), ('acc', acc), ('clock', clock)]
    outputs = [('dq', dq), ('dv', dv), ('qpos', position), ('qvel', velocity), ('time', end)]
    return _rk4_plan._leaf('rk4_weight_commit', context, ports, outputs)


def _build():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan, rk4_smooth_stage as _rk4_smooth_stage
    mjm = mujoco.MjModel.from_xml_string(RK4_ROTATION_XML)
    model = loader.put_model(mjm).cast(np.float32)
    assert list(mjm.jnt_qposadr) == [0, 7, 8, 12] and list(mjm.jnt_dofadr) == [0, 6, 7, 10]
    probes = {}
    for name, duration in [('half', RK4_ROTATION_STEP / 2), ('full', RK4_ROTATION_STEP)]:
        stage = _rk4_smooth_stage._state_kernel(model, 1, duration)
        probes[name] = Probe(replace(stage, reads=tuple('in_' + field for field in stage.reads)))
    probes['rate'] = Probe(_rk4_plan._position_rate(model, 1))
    probes['finish'] = Probe(_rk4_rotation_finish(model))
    for probe in probes.values():
        assert probe.stats['neff_bytes'] > 0 and probe.stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    return mjm, probes


def _inputs(mjm, size):
    rng = np.random.default_rng(1432)
    start = rng.uniform(-1, 1, (size, mjm.nq))
    velocity = rng.uniform(-1, 1, (size, mjm.nv))
    acc = rng.uniform(-6, 6, (size, 4, mjm.nv))
    for index, (quat, spin) in enumerate(ROTATIONS):
        samples = rng.normal(size=(size, 4))
        start[:, quat] = samples / np.linalg.norm(samples, axis=1, keepdims=True)
        velocity[:, spin] += np.roll([1.5, -.75, .5], index)
        acc[:, :, spin] += np.roll([[4, 22, -8], [-18, 3, 21], [15, -23, 2], [-7, 12, 20]], index, axis=1)
        assert np.all(np.linalg.norm(np.cross(acc[:, 1, spin], acc[:, 2, spin]), axis=1) > 0)
    clock = np.arange(size)[:, None] / 32
    return tuple(array.astype(np.float32) for array in (start, velocity, clock, acc))


def _integrate(mjm, start, delta):
    result = start.astype(np.float64)
    for position, displacement in zip(result, delta.astype(np.float64), strict=True):
        mujoco.mj_integratePos(mjm, position, displacement, 1.)
    return result


def _rk4_rotation_reference(mjm, inputs):
    start, velocity, clock, acc = (array.astype(np.float64) for array in inputs)
    rates = [velocity]
    expected = {}
    for row, duration in enumerate((RK4_ROTATION_STEP / 2, RK4_ROTATION_STEP / 2, RK4_ROTATION_STEP)):
        delta = duration * rates[-1]
        trial = velocity + duration * acc[:, row]
        rate = trial.copy()
        for _, spin in ROTATIONS:
            rotation = delta[:, spin]
            half = np.linalg.norm(rotation, axis=1, keepdims=True) / 2
            axis = rotation / (2 * half)
            cross = np.cross(axis, trial[:, spin])
            rate[:, spin] += half * cross + (1 - half / np.tan(half)) * np.cross(axis, cross)
        rates.append(rate)
        expected[f'k{row + 2}'] = dict(qpos=_integrate(mjm, start, delta), qvel=trial, time=clock + duration,
                                      rate=rate)
    dq, dv = WEIGHTS * np.stack(rates, axis=1), WEIGHTS * acc
    expected['final'] = dict(qpos=_integrate(mjm, start, dq.sum(axis=1)), qvel=velocity + dv.sum(axis=1),
                             time=clock + RK4_ROTATION_STEP, dq=dq, dv=dv)
    return expected


def _launch(probe, log, label, *inputs):
    size = len(inputs[0])
    lanes = np.arange((size + 127) // 128 * 128)
    lanes[size:] = 0
    probe.bind(*(array[lanes].reshape(len(lanes), *shape[1:])
                 for array, shape in zip(inputs, probe.kernel.shapes, strict=True)))
    timings = probe.launch()
    assert len(timings) == len(lanes) // 128 and min(timings) > 0
    log[label] = dict(kernel=probe.kernel.segment, execute_us=timings)
    result = {}
    for name, values in zip(probe.kernel.writes, probe.read(), strict=True):
        assert values.dtype == np.float32 and np.isfinite(values).all()
        result[name] = values[:size, 0, 0].copy()
    return result


def _rk4_rotation_run(probes, inputs, log):
    start, velocity, clock, acc = inputs
    rates = [velocity]
    states = {}
    for row, leaf in enumerate(('half', 'half', 'full')):
        key = f'k{row + 2}'
        trial = _launch(probes[leaf], log, key + '_' + leaf, start, velocity, clock, rates[-1], acc[:, row])
        correction = _launch(probes['rate'], log, key + '_rate', start, trial['qpos'], trial['qvel'])
        rates.append(correction['position_rate'])
        states[key] = dict(**trial, rate=rates[-1])
    states['final'] = _launch(probes['finish'], log, 'finish', start, np.stack(rates, axis=1), acc, clock)
    return states


def _check(name, actual, reference):
    from tests.support import kernel_contract_checks as _testing
    if name in ('dq', 'dv', 'rate'):
        expected = reference if name == 'rate' else reference.sum(axis=1)
        scale = abs(reference) if name == 'rate' else abs(reference).sum(axis=1)
        error = abs(actual - expected)
        ratio = np.max(error / (16 * np.finfo(np.float32).eps * (1 + scale)))
        assert ratio <= 1, (name, ratio)
        return dict(max_abs=error.max(), bound_ratio=ratio)
    if name == 'qpos':
        actual = actual.copy()
        for quat, _ in ROTATIONS:
            block = actual[:, quat]
            assert np.max(abs(np.linalg.norm(block.astype(np.float64), axis=1) - 1)) <= 16 * np.finfo(np.float32).eps
            block[(block * reference[:, quat]).sum(axis=1) < 0] *= -1
    testing.assert_fields({name: actual}, {name: reference}, 'integrate_rk4', dtype=np.float32)
    _testing.assert_kernel_fields('integrate_rk4', '*', {name: actual}, {name: reference.astype(np.float32)})
    return dict(max_abs=abs(actual - reference).max())


def _validate(states, expected):
    np.testing.assert_array_equal(states['k2']['time'], states['k3']['time'])
    return {key: {name: _check(name, states[key][name], value) for name, value in fields.items()}
            for key, fields in expected.items()}


def _faults(probes, inputs, states, expected, log):
    start, velocity, clock, acc = inputs
    rates = np.stack([velocity, *(states[key]['rate'] for key in ('k2', 'k3', 'k4'))], axis=1)
    chained = _launch(probes['half'], log, 'chain', states['k2']['qpos'], velocity, clock, rates[:, 1], acc[:, 1])
    with pytest.raises(AssertionError, match='^qpos:'):
        _check('qpos', chained['qpos'], expected['k3']['qpos'])
    for fault in ('omit_k2', 'omit_k3', 'adjacent', 'world', 'uncorrected', 'trial_base'):
        wrong = rates.copy()
        base = start
        if fault.startswith('omit'):
            for _, spin in ROTATIONS:
                wrong[:, int(fault[-1]) - 1, spin] = 0
        elif fault == 'adjacent':
            wrong[:, :, 7:10] = rates[:, :, 6:9]
        elif fault == 'world':
            for quat, spin in ROTATIONS:
                for row, orientation in enumerate(start[:, quat]):
                    matrix = np.empty(9)
                    mujoco.mju_quat2Mat(matrix, orientation.astype(np.float64))
                    wrong[row, :, spin] = rates[row, :, spin] @ matrix.reshape(3, 3)
        elif fault == 'uncorrected':
            wrong[:, 1:] = np.stack([states[key]['qvel'] for key in ('k2', 'k3', 'k4')], axis=1)
        else:
            base = states['k4']['qpos']
        bad = _launch(probes['finish'], log, fault, base, wrong, acc, clock)
        with pytest.raises(AssertionError, match='^qpos:'):
            _check('qpos', bad['qpos'], expected['final']['qpos'])


def _sample(graph, size):
    mjm, probes = graph
    inputs = _inputs(mjm, size)
    expected = _rk4_rotation_reference(mjm, inputs)
    launches = {'first': {}}
    first = _rk4_rotation_run(probes, inputs, launches['first'])
    return SimpleNamespace(mjm=mjm, probes=probes, inputs=inputs, states=first, expected=expected,
                           launches=launches, errors={}, size=size)


@pytest.fixture(scope='module')
def graph():
    return _build()


@pytest.fixture(scope='module', params=SIZES)
def case(graph, request):
    return _sample(graph, request.param)


def test_rotation_handoff(case):
    case.errors['first'] = _validate(case.states, case.expected)
    for _, spin in ROTATIONS:
        cross = np.cross(case.states['k2']['qvel'][:, spin], case.states['k3']['qvel'][:, spin])
        assert np.all(np.linalg.norm(cross, axis=1) > 0)


def test_swap_half_derivatives(case):
    start, velocity, clock, acc = case.inputs
    swapped = start, velocity, clock, acc[:, [0, 2, 1, 3]]
    case.launches['swap'] = {}
    states = _rk4_rotation_run(case.probes, swapped, case.launches['swap'])
    case.errors['swap'] = _validate(states, _rk4_rotation_reference(case.mjm, swapped))
    with pytest.raises(AssertionError, match='^qpos:'):
        _check('qpos', states['final']['qpos'], case.expected['final']['qpos'])


def test_reverse_and_repeat(case):
    for label, indices in [('reverse', np.arange(case.size)[::-1]), ('repeat', np.arange(case.size))]:
        case.launches[label] = {}
        states = _rk4_rotation_run(case.probes, tuple(array[indices] for array in case.inputs), case.launches[label])
        restored = {key: {name: array[indices] for name, array in fields.items()} for key, fields in states.items()}
        case.errors[label] = _validate(restored, case.expected)
        for key, fields in case.states.items():
            for name, value in fields.items():
                np.testing.assert_array_equal(restored[key][name].view('u4'), value.view('u4'))


def test_reject_wrong_rotations(case):
    case.launches['rejected'] = {}
    _faults(case.probes, case.inputs, case.states, case.expected, case.launches['rejected'])


def _measure(graph, size):
    case = _sample(graph, size)
    test_rotation_handoff(case)
    test_swap_half_derivatives(case)
    test_reverse_and_repeat(case)
    test_reject_wrong_rotations(case)
    return dict(nenv=size, launches=case.launches, errors=case.errors, bitwise_reverse_repeat=True)


CASES = {
    'from_rest': (1, (3, -6, 9, -9)),
    'velocity_return': (129, (3, -6, 9, -9)),
    'position_return': (7, (3, -12, 6, 12)),
    'ordinary': (17, (3, -6, 9, 6)),
}


def _rk4_velocity_return_inputs(kind):
    """For a = 2*s*c/h, dq/h = v0 + s*(c1+c2+c3)/3 and dv = s*(c1+2*c2+2*c3+c4)/3."""
    count, coefficients = CASES[kind]
    row = np.arange(count, dtype=np.float32)[:, None]
    scale = np.concatenate((1 + row / 128, -.5 - row / 256), axis=1)
    return SimpleNamespace(nenv=count, time=(row + 1) / 32, qpos=scale / 4 - row / 64,
                           qvel=np.zeros_like(scale) if kind == 'from_rest' else scale,
                           qacc=(2 / STEP) * scale[:, None] * np.array(coefficients, np.float32)[:, None])


def _rk4_velocity_return_build():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_final_increment as _rk4_final_increment, rk4_plan as _rk4_plan
    from neuron_sim.rigid.integrators.rk4_final_position import kernel as _rk4_final_position
    from neuron_sim.rigid.integrators.rk4_final_velocity import kernel as _rk4_final_velocity
    from neuron_sim.rigid.integrators.rk4_stage_state import kernel as _rk4_stage_state
    model = loader.put_model(mujoco.MjModel.from_xml_string(XML)).cast(np.float32)
    context = _conv.Context(1)
    inputs = dict(qpos=context.temp(1, model.nq), qvel=context.temp(1, model.nv),
                  time=context.temp(1, 1), qacc=context.temp(4, model.nv))
    start, initial, clock, acceleration = inputs.values()
    rates = context.temp(4, model.nv)
    act, act_dot = context.temp(1, model.na), context.temp(4, model.na)
    outputs = dict(rates=rates)
    context.issue('copy', rates.rows(0, 1), initial)
    for stage, duration in enumerate((STEP / 2, STEP / 2, STEP), start=2):
        source = stage - 2
        position, velocity, _, time = _rk4_stage_state.emit(
            context, model, start, initial, act, clock, rates.rows(source, 1),
            acceleration.rows(source, 1), act_dot.rows(source, 1), duration)
        outputs[f'pos{stage}'], outputs[f'time{stage}'] = position, time
        context.issue('copy', rates.rows(source + 1, 1), velocity)
        context.release(velocity)
    dq, dv, _ = _rk4_final_increment.emit(context, rates, acceleration, act_dot, STEP)
    final = _rk4_final_velocity.emit(context, initial, dv)
    outputs.update(dq=dq, dv=dv, final=final, qpos_end=_rk4_final_position.emit(context, model, start, dq))
    outputs['endpoint_only'] = _rk4_final_position.emit(context, model, start, context.binary('scale', final, STEP))
    for name in ('qpos', 'qvel', 'time'):
        outputs[f'{name}_start'] = context.binary('copy', inputs[name])
    assert context.slot_bytes <= _conv.CAPACITY
    leaf = _rk4_plan._leaf('rk4_velocity_return', context, inputs.items(), outputs.items())
    return model, leaf, {name: tile.shape for name, tile in outputs.items()}


def _rk4_velocity_return_measure(graph, kind):
    data = _rk4_velocity_return_inputs(kind)
    ref = _reference(data)
    expected = data.qpos + ref.dq.sum(axis=1)
    actual, seconds = _run(graph, data)
    return SimpleNamespace(kind=kind, data=data, ref=ref, expected=expected, actual=actual, seconds=seconds)


@pytest.fixture(scope='module')
def rk4_velocity_return_graph():
    return _rk4_velocity_return_build()


@pytest.fixture(scope='module', params=CASES)
def sample(rk4_velocity_return_graph, request):
    return _rk4_velocity_return_measure(rk4_velocity_return_graph, request.param)


def _check_stages(sample):
    for name in ('qpos', 'qvel', 'time'):
        np.testing.assert_array_equal(sample.actual[f'{name}_start'], getattr(sample.data, name), err_msg=name)
    return _stages(sample.actual, sample.ref)


def _check_end(sample):
    actual, data = sample.actual, sample.data
    errors, ratios = _finish(actual, sample.ref)
    errors['qpos_end'] = _field('qpos', actual['qpos_end'], sample.expected)
    for field, endpoint, unchanged in (
        ('qvel', 'final', sample.kind in ('from_rest', 'velocity_return')),
        ('qpos', 'qpos_end', sample.kind == 'position_return'),
    ):
        initial = getattr(data, field)
        if unchanged:
            np.testing.assert_array_equal(actual[endpoint], initial)
        else:
            assert np.all(actual[endpoint] != initial)
    return errors, ratios


def _reject_shortcuts(sample):
    wrong = sample.actual['endpoint_only']
    _field('qpos', wrong, sample.data.qpos + STEP * sample.ref.final)
    with pytest.raises(AssertionError, match='^qpos:'):
        _field('qpos', wrong, sample.expected)
    if sample.kind in ('velocity_return', 'from_rest'):
        with pytest.raises(AssertionError, match='^qpos:'):
            _field('qpos', sample.actual['qpos_start'], sample.expected)


def test_snapshot_and_stage_sources(sample):
    _check_stages(sample)


def test_weighted_slide_endpoints(sample):
    _check_end(sample)


def test_reject_endpoint_shortcuts(sample):
    _reject_shortcuts(sample)
