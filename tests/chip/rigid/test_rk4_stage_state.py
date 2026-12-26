"""Replay the RK stage packets through three inline stage-state calls on one Trainium core.

Resident leaf bindings only.

One Trainium leaf, supplied accelerations, no forward or complete RK4 step.
"""

from dataclasses import replace
from functools import cache
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.rk4_stage_state import reference as numpy_ref
from tests.rigid.integrators import test_rk_stage_replay as replay
from neuron_sim.rigid.integrators.rk4_stage_state import reference as _rk4_stage_state
from neuron_sim.rigid.core.com_pos import reference as reference_pos
from neuron_sim.rigid.core.com_vel import reference as reference_vel
from neuron_sim.rigid.core.kinematics import reference as reference_kin
from tests.support.chip_probe import Probe
from tests.support.segment_chip_measure import metrics, runner, segments
from neuron_sim.rigid.integrators.integrate_rk4 import reference as integrate_rk4

pytestmark = pytest.mark.chip

FIELDS = replay.FIELDS


@pytest.fixture(scope='module', params=(1, 7, 128, 129))
def packet(request, tmp_path_factory):
    path = tmp_path_factory.mktemp('rk4_stage') / 'stages.npz'
    replay.freeze(path, request.param)
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


@cache
def _model(xml, timestep, active):
    if not active:
        root = ElementTree.fromstring(xml)
        root.remove(root.find('actuator'))
        xml = ElementTree.tostring(root, encoding='unicode')
    _, model = replay._model(xml, timestep)
    assert bool(model.na) == active
    return model


def _case(packet, active):
    model = _model(packet['xml'].item(), packet['timestep'].item(), active)
    state = {name: packet[name] for name in FIELDS}
    state['act'] = state['act'][:, :model.na]
    initial = loader.make_data(model, len(state['time']), np.float32).replace(**state)
    assert np.all(initial.time != 0)
    rows = [(packet[f'position_rate_{stage}'], packet[f'qacc_{stage}'], packet[f'act_dot_{stage}'][:, :model.na])
            for stage in (1, 2)]
    rows.append(tuple(first - second for first, second in zip(*rows, strict=True)))
    return model, initial, rows


def _build(model, group, fault):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan
    from neuron_sim.rigid.integrators.rk4_stage_state import kernel as _rk4_stage_state
    cx = _conv.Context(group)
    state = tuple(cx.temp(1, width) for width in (model.nq, model.nv, model.na, 1))
    rates = tuple(cx.temp(3, width) for width in (model.nv, model.nv, model.na))
    ports = list(zip(FIELDS + replay.RATES, state + rates, strict=True))
    outputs = []
    source = state
    for row, fraction in enumerate((0.5, 0.5, 1.0)):
        step = model.opt.timestep * (1.0 if fault == 'full' else fraction)
        stage = _rk4_stage_state.emit(cx, model, *source, *(tile.rows(row, 1) for tile in rates), step)
        outputs.extend((f'x{row + 1}_{name}', tile) for name, tile in zip(FIELDS, stage, strict=True))
        if fault == 'chain':
            source = stage
    outputs.extend((f'x0_{name}', tile) for name, tile in zip(FIELDS, state, strict=True))
    assert cx.instructions['DMA'] == 0 and cx.peak <= _conv.CAPACITY
    return _rk4_plan._leaf(f'rk4_stage_{fault}', cx, ports, outputs)


def _rk4_stage_run(model, initial, rows, fault=None):
    from neuron_sim.runtime import device as _device
    group = (initial.nenv + 127) // 128
    kernel = _build(model, group, fault)
    state = {name: getattr(initial, name) for name in FIELDS}
    rates = dict(zip(replay.RATES, (np.stack(values, axis=1) for values in zip(*rows, strict=True)), strict=True))
    args, = kernel.batches(SimpleNamespace(nenv=initial.nenv, **state, **rates))
    # Partition rows (128, G, ...) are staged as 128 * G environment rows under envs_per_partition=G.
    packed = _device.DeviceData(128 * group, np.dtype(np.float32), {}, {}, {}, envs_per_partition=group)
    for name, array in zip(kernel.reads, args, strict=True):
        if group > 1:
            assert array.shape[:2] == (128, group), (name, array.shape)
            array = np.ascontiguousarray(array.reshape(128 * group, *array.shape[2:]))
        packed.fields[name] = (array.shape[1:], array.dtype)
        packed.tensors[name] = [_device._upload_batch(array, name, None)]
    for name in kernel.writes:
        packed.fields[name] = packed.fields[name.split('_', 1)[1]]
        packed.tensors[name] = [None]
    launches = []
    _device._launch(model, packed, kernel, launches)
    launch, = launches
    assert launch['executed'] == 'chip' and packed.written == set(kernel.writes)
    results = []
    for stage in range(4):
        fields = {}
        for name, original in state.items():
            if original.size:
                raw = _device.read_field(packed, f'x{stage}_{name}')
                fields[name] = raw.reshape(128 * group, -1)[:initial.nenv].reshape(original.shape)
            else:
                fields[name] = np.empty_like(original)
            if stage == 0:
                assert fields[name].tobytes() == original.tobytes(), name
        results.append(fields)
    return results, launch


def _check(model, initial, rows, results, packet=None):
    errors = {}
    for stage in (1, 2, 3):
        reference = numpy_ref.run(model, initial, rows, stage)
        want = {name: getattr(reference, name) for name in FIELDS}
        got = results[stage]
        testing.assert_fields(got, want, 'integrate_rk4', replay.MODEL if model.na else '*', np.float32)
        if packet is not None and stage < 3 and model.na:
            frozen = {name: packet[f'expected_{stage}_{name}'] for name in FIELDS}
            testing.assert_fields(got, frozen, 'integrate_rk4', replay.MODEL, np.float32)
        errors[f'x{stage}'] = {name: float(np.max(abs(got[name] - want[name]), initial=0)) for name in FIELDS}
    return errors


def _last(results):
    return {f'x{stage}': {name: value[-1].tolist() for name, value in fields.items()}
            for stage, fields in enumerate(results)}


@pytest.mark.parametrize('active', [False, True], ids=['no_act', 'act'])
def test_stage_replay(packet, active):
    model, initial, rows = _case(packet, active)
    results, launch = _rk4_stage_run(model, initial, rows)
    errors = _check(model, initial, rows, results, packet)
    record = dict(nenv=initial.nenv, na=model.na, launch=launch, last=_last(results), max_abs=errors)
    if initial.nenv in (128, 129):
        changed = [tuple(rate.copy() for rate in row) for row in rows]
        for rate in changed[1]:
            rate[-1] += np.float32(2)
        other, repeat = _rk4_stage_run(model, initial, changed)
        record['perturbed_max_abs'] = _check(model, initial, changed, other)
        for stage, fields in enumerate(results):
            for name, before in fields.items():
                after = other[stage][name]
                if stage == 2 and name != 'time' and before.size:
                    assert before[-1].tobytes() != after[-1].tobytes(), name
                    assert before[:-1].tobytes() == after[:-1].tobytes(), name
                else:
                    assert before.tobytes() == after.tobytes(), name
        record.update(perturbed_x2=_last(other)['x2'], perturbed_seconds=repeat['seconds'])


@pytest.mark.parametrize('fault', ['full', 'chain'])
def test_reject_wrong_stage(packet, fault):
    model, initial, rows = _case(packet, True)
    results, _ = _rk4_stage_run(model, initial, rows, fault)
    with pytest.raises(AssertionError, match=r'^qpos: .* > '):
        _check(model, initial, rows, results, packet)


TABLE = metrics.CaseTolerances(metrics.Tolerances.load(), {})
SIZES = (1, 7, 129)
PATHS = ('position', 'velocity', 'both')
STATE = ('qpos', 'qvel', 'act', 'time')
RATES = dict(position_rate='qvel', previous_qacc='qacc', previous_act_dot='act_dot')
PARTIAL_STATE_VERSION_XML = '''<mujoco>
  <option integrator="RK4" timestep=".125"/>
  <worldbody>
    <body><joint name="first" axis="0 0 1"/>
      <geom size=".08" pos=".2 0 0"/>
      <body pos=".4 0 .2"><joint axis="0 1 0"/>
        <geom size=".06" pos=".3 0 0"/><site pos=".45 .1 0"/>
      </body>
    </body>
  </worldbody>
  <actuator><general joint="first" dyntype="filter"/></actuator>
</mujoco>'''


@cache
def _scene():
    from neuron_sim.rigid.integrators import rk4_smooth_stage as _rk4_smooth_stage
    from neuron_sim.rigid.core.com_pos import kernel as com_pos
    from neuron_sim.rigid.core.com_vel import kernel as com_vel
    from neuron_sim.rigid.core.kinematics import kernel as kinematics
    source = mujoco.MjModel.from_xml_string(PARTIAL_STATE_VERSION_XML)
    model = loader.put_model(source).cast(np.float32)
    state = _rk4_smooth_stage._state_kernel(model, 1, source.opt.timestep / 2)
    return source, model, state, kinematics.build(model), com_pos.build(model), com_vel.build(model)


@cache
def _probes():
    return {id(kernel): Probe(kernel) for kernel in _scene()[2:]}


def _initial(model, size):
    host = loader.make_data(model, size, np.float32)
    lane = np.arange(size, dtype=np.float32)[:, None] / 512
    return host.replace(qpos=lane + np.array([.25, -.5], np.float32),
                        qvel=lane + np.array([1.5, -2], np.float32),
                        qacc=lane + np.array([-4, 3], np.float32),
                        act=.25 + lane, act_dot=.75 - lane, time=1 + lane[:, 0])


def _plan(path, fault):
    from neuron_sim.runtime.resident_plan import Plan, Stage
    _, _, state, frames, center, speed = _scene()
    inputs = {name: name for name in (*STATE, 'qacc', 'act_dot')}
    values, steps = {}, []

    def advance(label, fields):
        ports = dict(fields, position_rate=fields['qvel'], previous_qacc='qacc', previous_act_dot='act_dot')
        outputs = {name: label + '_' + name for name in STATE}
        values.update({value: name for name, value in outputs.items()})
        steps.append(Stage(label, state, ports, outputs, auxiliary=RATES))
        return outputs

    full = advance('full', {name: name for name in STATE})
    candidate = advance('candidate', full)
    selected = full.copy()
    if path in ('position', 'both'):
        selected['qpos'] = candidate['qpos']
    if path in ('velocity', 'both'):
        selected['qvel'] = candidate['qvel']
    if fault:
        assert selected[fault] == full[fault]
        selected[fault] = candidate[fault]
    advance('readback', selected)
    for kernel in (frames, center, speed):
        ports = {name: selected.get(name, name) for name in kernel.input_names}
        outputs = {name: name for name in kernel.output_names}
        values.update(outputs)
        steps.append(Stage(kernel.segment, kernel, ports, outputs))
    return Plan(inputs, values, tuple(steps), selected)


def _partial_state_version_reference(model, host, path):
    def advance(data):
        return _rk4_stage_state.run(model, data, [(data.qvel, host.qacc, host.act_dot)], 1)

    full = advance(host)
    candidate = advance(full)
    mixed = full.replace(qpos=full.qpos if path == 'velocity' else candidate.qpos,
                         qvel=full.qvel if path == 'position' else candidate.qvel)
    frames = reference_kin.run(model, mixed)
    center = reference_pos.run(model, frames)
    return mixed, dict(full=full, candidate=candidate, readback=advance(mixed),
                       kinematics=frames, com_pos=center, com_vel=reference_vel.run(model, center))


def _compare(source, step, actual, reference):
    key = 'integrate_rk4' if step.kernel.segment == 'rk4_stage_state' else step.kernel.segment
    segment = segments.get(key)
    assert set(segment.writes) == actual.keys() == set(step.kernel.writes)
    expected = [{'dense': {name: getattr(reference, name)[row] for name in actual}} for row in range(reference.nenv)]
    case = runner.Case(segment, key, 'partial_state_version', 'partial.xml', None, reference.nenv, 0, 0, 1,
                       source, source, [], expected, {})
    checks = runner.compare(case, actual, TABLE, 'chip', 'float32')
    assert {check.field for check in checks} == actual.keys()
    assert all(check.n and np.isfinite(check.err) for check in checks)
    return checks


def _execute(bound, slots):
    from neuron_sim.runtime import device as _device
    _, session = _device._runtime()
    execute = type(session).execute
    completed = []

    def observe(runtime, model_ref, inputs, outputs):
        index, batch = divmod(len(completed), bound.batches)
        step = bound.program.steps[index]
        executable, sources, targets = bound.calls[index]
        assert model_ref is executable.model_ref
        for refs, mapping, ports in ((inputs, sources, step.inputs), (outputs, targets, step.outputs)):
            assert refs.keys() == mapping.keys()
            for key, port in mapping.items():
                assert refs[key] is slots[ports[port]][batch].tensor_ref
        result = execute(runtime, model_ref, inputs, outputs)
        completed.append((step.path, batch))
        return result

    with patch.object(type(session), 'execute', observe):
        events = bound.run()
    assert completed == [(event['path'], event['batch']) for event in events]
    return events


def _partial_state_version_run(size, path, fault=None):
    from neuron_sim.runtime import device as _device
    from neuron_sim.runtime.resident_plan import bind
    source, model, *_ = _scene()
    host = _initial(model, size)
    mixed, expected = _partial_state_version_reference(model, host, path)
    data = _device.upload(model, host)
    probes = _probes()
    with patch.object(_device, '_compile', lambda kernel: probes[id(kernel)].executable):
        bound = bind(model, data, _plan(path, fault))
    slots = {name: bound.tensors(name) for name in bound.program.specs}
    events = _execute(bound, slots)
    assert [(item['path'], item['batch']) for item in events] == [
        (stage, batch) for stage in expected for batch in range((size + 127) // 128)]
    assert all(item['seconds'] > 0 for item in events)
    assert data.written == set(STATE)

    def rows(name):
        return np.concatenate([tensor.numpy() for tensor in slots[name]])[:size]

    if fault:
        observed, alternate = _partial_state_version_reference(model, host, 'both')
    else:
        observed, alternate = mixed, expected
    for name in STATE:
        np.testing.assert_array_equal(rows(name), getattr(host, name))
        assert data.tensors[name] is slots[bound.program.commits[name]]
        np.testing.assert_array_equal(rows(bound.program.commits[name]), getattr(observed, name))
    errors, rejected, absolute = {}, {}, {}
    for step in bound.program.steps:
        actual = {name: rows(value) for name, value in step.outputs.items()}
        checks = _compare(source, step, actual, expected[step.path])
        failures = {check.field: float(check.err / check.tol) for check in checks if not check.ok}
        if fault:
            if failures:
                rejected[step.path] = failures
            checks = _compare(source, step, actual, alternate[step.path])
        for check in checks:
            assert check.ok, check.line()
        errors[step.path] = {check.field: float(check.err / check.tol) for check in checks}
        absolute[step.path] = max(float(np.max(abs(value - getattr(alternate[step.path], name))))
                                  for name, value in actual.items())
    if fault:
        assert fault in rejected['readback']
        assert 'cvel' in rejected['com_vel']
        if fault == 'qpos':
            assert 'xpos' in rejected['kinematics']
        else:
            assert set(rejected) == {'readback', 'com_vel'}
    return dict(nenv=size, path=path, fault=fault, rejected_ratios=rejected, launches=events,
                sources=bound.program.commits, chip_ratios=errors, max_abs=absolute,
                inputs={step.path: step.inputs for step in bound.program.steps},
                plan_hbm_bytes=sum(int(np.prod(tensor.shape)) * tensor.dtype.itemsize
                                   for parts in bound.storage.values() for tensor in parts))


@pytest.mark.parametrize('size', SIZES)
@pytest.mark.parametrize('path', PATHS)
def test_partial_state(size, path):
    _partial_state_version_run(size, path)


@pytest.mark.parametrize(('path', 'fault'), [('position', 'qvel'), ('velocity', 'qpos')])
def test_reject_wrong_retained_state(path, fault):
    _partial_state_version_run(129, path, fault)


SEGMENT = 'integrate_rk4'
MODEL = 'ball_slide_free_slide'
RK4_FREE_TRANSLATION_CANCEL_SIZES = {1: (1, 128), 2: (129,)}
CASES = ('translation_cancel', 'angular_cancel', 'both_move')
RK4_FREE_TRANSLATION_CANCEL_FIELDS = ('qpos', 'qvel', 'act', 'time')
RK4_FREE_TRANSLATION_CANCEL_XML = '''<mujoco>
  <option timestep="0.0625" integrator="RK4"/>
  <worldbody>
    <body><joint type="ball"/><geom size=".1"/></body>
    <body><joint type="slide" name="left"/><geom size=".1"/></body>
    <body><freejoint name="root"/><geom size=".1"/></body>
    <body><joint type="slide" name="right"/><geom size=".1"/></body>
  </worldbody>
  <actuator><general joint="right" dyntype="integrator"/></actuator>
</mujoco>'''


@pytest.fixture(scope='module', params=tuple(RK4_FREE_TRANSLATION_CANCEL_SIZES))
def device(request):
    return _setup(request.param)


def _setup(group):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan
    mjm = mujoco.MjModel.from_xml_string(RK4_FREE_TRANSLATION_CANCEL_XML)
    model = loader.put_model(mjm).cast(np.float32)
    assert tuple(model.jnt_qposadr) == (0, 4, 5, 12)
    assert tuple(model.jnt_dofadr) == (0, 3, 4, 10)
    kernel = _rk4_plan._finish(model, group)
    assert kernel.reads == RK4_FREE_TRANSLATION_CANCEL_FIELDS + _rk4_plan.RATES and kernel.writes == RK4_FREE_TRANSLATION_CANCEL_FIELDS
    reads = tuple('initial_' + name for name in RK4_FREE_TRANSLATION_CANCEL_FIELDS) + _rk4_plan.RATES
    probe = Probe(replace(kernel, reads=reads))
    assert probe.stats['neff_bytes'] > 0
    assert max(kernel.sbuf_peak, probe.stats['sbuf_bytes_per_partition']) <= _conv.CAPACITY
    return mjm, model, probe


def _packet(model, nenv, case):
    initial = loader.make_data(model, nenv, dtype=np.float32)
    lane = np.arange(nenv, dtype=np.float32)
    initial.qpos[:] = [1, 0, 0, 0, -.75, .25, -.5, .875, .5, -.5, .5, .5, 1.25]
    initial.qpos[1::2, 8:12] = [.5, .5, -.5, .5]
    initial.act[:, 0] = .25 + lane / 512
    initial.time[:] = .5 + lane / 256
    scale = (3 * (1 + lane / 256))[:, None]
    scale[1::2] *= -1
    cancel = scale * np.array([1, 2, -4, 3], np.float32)
    move = scale * np.array([1, -3, 2, 5], np.float32)
    linear = cancel if case == 'translation_cancel' else move
    angular = cancel if case == 'angular_cancel' else move[:, ::-1]
    rates = np.zeros((nenv, 4, model.nv), np.float32)
    rates[:, :, 3] = move / 2
    rates[:, :, 4:7] = linear[..., None] * [1, -.5, .25]
    rates[:, :, 7:10] = angular[..., None] * [-.25, 1, .5]
    rates[:, :, 10] = -move[:, ::-1] / 4
    assert np.all(np.diff(np.sort(rates[:, :, 3:], axis=1), axis=1) > 0)
    weighted = np.einsum('s,esd->ed', [1., 2., 2., 1.], rates)
    for columns, zero in [(slice(4, 7), 'translation_cancel'), (slice(7, 10), 'angular_cancel')]:
        assert np.all((weighted[:, columns] == 0) == (case == zero))
    assert np.all(weighted[:, [3, 10]] != 0)
    qacc = np.empty_like(rates)
    for stage, fraction in enumerate((.5, .5, 1.)):
        qacc[:, stage] = (rates[:, stage + 1] - rates[:, 0]) / (model.opt.timestep * fraction)
    qacc[:, 3] = rates[:, 3] / 2
    act_dot = move[..., None] / 8
    initial = initial.replace(qvel=rates[:, 0], qacc=qacc[:, 0], act_dot=act_dot[:, 0])
    return initial, (rates, qacc, act_dot), weighted / 6


def _rk4_free_translation_cancel_reference(model, initial, derivatives):
    stages = list(zip(*(field.swapaxes(0, 1) for field in derivatives), strict=True))
    calls = []

    def forward(dynamics, state):
        stage = len(calls) + 1
        expected = _rk4_stage_state.run(model, initial, stages, stage)
        for name in RK4_FREE_TRANSLATION_CANCEL_FIELDS:
            np.testing.assert_array_equal(getattr(state, name), getattr(expected, name))
        velocity, qacc, act_dot = stages[stage]
        np.testing.assert_array_equal(state.qvel, velocity)
        calls.append(stage)
        return state.replace(qacc=qacc, act_dot=act_dot)

    result = integrate_rk4.run(model, initial, forward=forward)
    assert calls == [1, 2, 3]
    return {name: getattr(result, name) for name in RK4_FREE_TRANSLATION_CANCEL_FIELDS}


def _rk4_free_translation_cancel_check(mjm, model, probe, nenv, case):
    from tests.support import kernel_contract_checks as _testing
    initial, derivatives, velocity = _packet(model, nenv, case)
    arrays = [getattr(initial, name) for name in RK4_FREE_TRANSLATION_CANCEL_FIELDS]
    lanes = np.arange(128 * probe.kernel.G) % nenv
    probe.bind(*(array[lanes].reshape(shape) for array, shape in
                 zip((*arrays, *derivatives), probe.kernel.shapes, strict=True)))
    launches = probe.launch()
    assert len(launches) == 1 and launches[0] > 0
    actual = {}
    for name, output in zip(RK4_FREE_TRANSLATION_CANCEL_FIELDS, probe.read(), strict=True):
        start = getattr(initial, name)
        assert output.shape == (128, probe.kernel.G, 1, start.size // nenv)
        assert output.dtype == np.float32 and np.isfinite(output).all()
        actual[name] = output.reshape(len(lanes), -1)[:nenv].reshape(start.shape)
    expected = _rk4_free_translation_cancel_reference(model, initial, derivatives)
    _testing.assert_kernel_fields(SEGMENT, MODEL, actual, expected)
    position = initial.qpos.astype(np.float64)
    for row, rate in zip(position, velocity, strict=True):
        mujoco.mj_integratePos(mjm, row, rate, mjm.opt.timestep)
    testing.assert_fields(actual, {'qpos': position}, SEGMENT, MODEL, np.float32)
    changed = actual['qpos'] != initial.qpos
    assert changed[:, [4, 12]].all()
    assert np.all(changed[:, 5:8] == (case != 'translation_cancel'))
    if case != 'angular_cancel':
        assert changed[:, 8:12].any(axis=1).all()
    errors = {name: float(abs(actual[name] - expected[name]).max()) for name in RK4_FREE_TRANSLATION_CANCEL_FIELDS}
    return dict(nenv=nenv, case=case, chip_launch_us=launches[0], max_abs_vs_reference=errors,
                qpos_max_abs_vs_mujoco=float(abs(actual['qpos'] - position).max()))


@pytest.mark.parametrize('case', CASES)
def test_free_commit(device, case):
    for nenv in RK4_FREE_TRANSLATION_CANCEL_SIZES[device[2].kernel.G]:
        _rk4_free_translation_cancel_check(*device, nenv, case)


STEP = 0.125
RK4_STAGE_WEIGHT_HANDOFF_CASES = (1, 7, 129)
XML = f'''<mujoco><option timestep="{STEP}" integrator="RK4"/>
<worldbody><body><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>
<geom size=".1"/></body></worldbody></mujoco>'''


def _rk4_stage_weight_handoff_build():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_final_increment as _rk4_final_increment, rk4_plan as _rk4_plan
    from neuron_sim.rigid.integrators.rk4_final_velocity import kernel as _rk4_final_velocity
    from neuron_sim.rigid.integrators.rk4_stage_state import kernel as _rk4_stage_state
    model = loader.put_model(mujoco.MjModel.from_xml_string(XML)).cast(np.float32)
    context = _conv.Context(1)
    qpos, qvel, clock = context.temp(1, 2), context.temp(1, 2), context.temp(1, 1)
    acc, rates = context.temp(4, 2), context.temp(4, 2)
    act, act_dot = context.temp(1, 0), context.temp(4, 0)
    inputs = dict(qpos=qpos, qvel=qvel, time=clock, qacc=acc)
    outputs = dict(rates=rates)
    context.issue('copy', rates.rows(0, 1), qvel)
    for row, duration in enumerate((STEP / 2, STEP / 2, STEP)):
        position, velocity, _, time = _rk4_stage_state.emit(
            context, model, qpos, qvel, act, clock, rates.rows(row, 1), acc.rows(row, 1),
            act_dot.rows(row, 1), duration)
        outputs[f'pos{row + 2}'] = position
        outputs[f'time{row + 2}'] = time
        context.issue('copy', rates.rows(row + 1, 1), velocity)
        context.release(velocity)
    dq, dv, _ = _rk4_final_increment.emit(context, rates, acc, act_dot, STEP)
    outputs.update(dq=dq, dv=dv, final=_rk4_final_velocity.emit(context, qvel, dv),
                   trial_base=_rk4_final_velocity.emit(context, rates.rows(3, 1), dv))
    assert context.instructions['DMA'] == 0 and context.slot_bytes <= _conv.CAPACITY
    leaf = _rk4_plan._leaf('rk4_stage_weight_handoff', context, inputs.items(), outputs.items())
    return model, leaf, {name: tile.shape for name, tile in outputs.items()}


def _inputs(nenv):
    rng = np.random.default_rng(1328 + nenv)
    qpos = rng.uniform(-1, 1, (nenv, 2)).astype(np.float32)
    qvel = rng.uniform(.1, .3, (nenv, 2)).astype(np.float32)
    time = np.arange(1, nenv + 1, dtype=np.float32)[:, None] / 32
    qacc = np.array([[-9, 4], [6, -8], [-4, 11], [12, -3]], np.float32)
    qacc = qacc + rng.uniform(-.5, .5, (nenv, 4, 2)).astype(np.float32)
    if nenv == 1:
        qvel.fill(0)
        qacc.fill(0)
    return SimpleNamespace(nenv=nenv, qpos=qpos, qvel=qvel, time=time, qacc=qacc)


def _run(graph, data):
    from neuron_sim.runtime import device as _device
    model, leaf, shapes = graph
    state = _device.DeviceData(data.nenv, np.dtype(np.float32), {}, {}, {})
    batches = list(leaf.batches(data))
    for index, name in enumerate(leaf.reads):
        state.tensors[name] = [_device._upload_batch(batch[index], name, None) for batch in batches]
    for name, shape in shapes.items():
        state.fields[name] = ((1, *shape), state.dtype)
        state.tensors[name] = [None] * len(batches)
    launches = []
    _device._launch(model, state, leaf, launches)
    assert [event['nenv'] for event in launches] == [min(128, data.nenv - start) for start in range(0, data.nenv, 128)]
    assert all(event['executed'] == 'chip' and event['seconds'] > 0 for event in launches)
    assert state.written == set(leaf.writes)
    result = {}
    for name in leaf.writes:
        values = _device.read_field(state, name)
        assert values.dtype == np.float32 and np.isfinite(values).all(), name
        result[name] = values[:, 0] if name == 'rates' else values[:, 0, 0]
    return result, [event['seconds'] for event in launches]


def _field(name, actual, expected):
    from tests.support import kernel_contract_checks as _testing
    got = {name: actual}
    _testing.assert_kernel_fields('integrate_rk4', '*', got, {name: expected.astype(np.float32)})
    testing.assert_fields(got, {name: expected}, 'integrate_rk4', dtype=np.float32)
    return float(np.max(abs(actual - expected)))


def _increment(actual, terms):
    error = abs(actual - terms.sum(axis=1))
    ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(terms).sum(axis=1)))
    assert ratio.max() <= 1, ratio.max()
    return float(error.max()), float(ratio.max())


def _reference(data):
    initial, acc = data.qvel.astype(np.float64), data.qacc.astype(np.float64)
    intervals = STEP * np.array([.5, .5, 1.])[None, :, None]
    trials = initial[:, None] + intervals * acc[:, :3]
    rates = np.concatenate((initial[:, None], trials), axis=1)
    weights = STEP * np.array([1., 2., 2., 1.])[None, :, None] / 6
    return SimpleNamespace(rates=rates, positions=data.qpos[:, None] + intervals * rates[:, :3],
                           times=data.time[:, None] + intervals, dq=weights * rates, dv=weights * acc,
                           final=initial + (weights * acc).sum(axis=1))


def _stages(actual, ref):
    rates = actual['rates']
    np.testing.assert_array_equal(rates[:, 0], ref.rates[:, 0])
    np.testing.assert_array_equal(actual['time2'], actual['time3'])
    errors = {}
    for row in range(3):
        stage = row + 2
        errors[f'time{stage}'] = _field('time', actual[f'time{stage}'], ref.times[:, row])
        errors[f'pos{stage}'] = _field('qpos', actual[f'pos{stage}'], ref.positions[:, row])
        errors[f'vel{stage}'] = _field('qvel', rates[:, row + 1], ref.rates[:, row + 1])
    return errors


def _finish(actual, ref):
    errors = {'final': _field('qvel', actual['final'], ref.final)}
    ratios = {}
    for name in ('dq', 'dv'):
        errors[name], ratios[name] = _increment(actual[name], getattr(ref, name))
    terms = actual['rates'].astype(np.float64) * (STEP / 6) * np.array([1, 2, 2, 1])[None, :, None]
    errors['dq_from_rates'], ratios['dq_from_rates'] = _increment(actual['dq'], terms)
    return errors, ratios


def _measure(graph, nenv):
    data = _inputs(nenv)
    first, seconds = _run(graph, data)
    timings = {'first': seconds}
    bad = None
    if nenv > 1:
        replaced = data.qacc.copy()
        replaced[:, 2] = replaced[:, 1]
        bad, timings['reuse_second'] = _run(graph, SimpleNamespace(**(vars(data) | {'qacc': replaced})))
    repeat, timings['repeat'] = _run(graph, data)
    return SimpleNamespace(data=data, ref=_reference(data), first=first, repeat=repeat, bad=bad, timings=timings)


@pytest.fixture(scope='module')
def graph():
    return _rk4_stage_weight_handoff_build()


@pytest.fixture(scope='module', params=RK4_STAGE_WEIGHT_HANDOFF_CASES)
def case(graph, request):
    return _measure(graph, request.param)


def test_stage_handoff(case):
    _stages(case.first, case.ref)
    rates = case.first['rates']
    if case.data.nenv == 1:
        np.testing.assert_array_equal(rates, 0)
    else:
        assert np.all(rates[:, 1, 0] < 0) and np.all(rates[:, 2, 0] > 0)
        assert np.all(rates[:, 1, 1] > 0) and np.all(rates[:, 2, 1] < 0)


def test_weighted_increments_and_commit(case):
    _finish(case.first, case.ref)
    if case.data.nenv == 1:
        for name in ('dq', 'dv', 'final'):
            np.testing.assert_array_equal(case.first[name], 0)


def test_bitwise_repeat(case):
    for name, values in case.first.items():
        np.testing.assert_array_equal(values.view(np.uint32), case.repeat[name].view(np.uint32), err_msg=name)


def test_fault_discrimination(case):
    if case.bad is None:
        np.testing.assert_array_equal(case.first['trial_base'], case.first['final'])
        return
    np.testing.assert_array_equal(case.bad['rates'][:, :3], case.first['rates'][:, :3])
    with pytest.raises(AssertionError, match='^qvel:'):
        _stages(case.bad, case.ref)
    for name in ('dq', 'dv'):
        with pytest.raises(AssertionError):
            _increment(case.bad[name], getattr(case.ref, name))
    for wrong in (case.bad['final'], case.first['trial_base']):
        with pytest.raises(AssertionError, match='^qvel:'):
            _field('qvel', wrong, case.ref.final)
