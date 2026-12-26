"""Trace real launches; inspect derivative storage only after the commit."""

import json
from collections import Counter
from copy import copy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from neuron_sim.runtime.accounting import Recorder
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.integrate_rk4.static import advance_tables
from neuron_sim.rigid.integrators.integrate_rk4 import reference as reference_rk4
from tests.support.chip_probe import Probe
from tests.runtime.test_resident_rk4_kernel import MODELS, SEGMENT, check_graph, frame, scene

pytestmark = pytest.mark.chip

STEP = .125
SIZES = (1, 7, 128, 129)
CASES = ('left_only', 'right_only', 'both', 'reverse_slide', 'slide_only')
BALLS = ((slice(1, 5), slice(1, 4)), (slice(6, 10), slice(5, 8)))
XML = f'''<mujoco><option integrator="RK4" timestep="{STEP}"/><worldbody>
<body><joint type="hinge"/><geom size=".1"/></body>
<body><joint type="ball"/><geom size=".1"/></body>
<body><joint type="slide"/><geom size=".1"/></body>
<body><joint type="ball"/><geom size=".1"/></body>
<body><joint type="hinge"/><geom size=".1"/></body>
</worldbody></mujoco>'''


def _build():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan

    mjm = mujoco.MjModel.from_xml_string(XML)
    assert list(mjm.jnt_qposadr) == [0, 1, 5, 6, 10]
    assert list(mjm.jnt_dofadr) == [0, 1, 4, 5, 8]
    scalar, projection = advance_tables(loader.put_model(mjm).cast(np.float32))
    assert projection is None
    leaf = _rk4_plan._finish(scalar, 1)
    assert leaf.reads == ('qpos', 'qvel', 'time', 'position_rate', 'previous_qacc')
    assert leaf.writes == ('qpos', 'qvel', 'time')
    assert leaf.shapes == tuple((128, 1, *shape) for shape in ((1, 11), (1, 9), (1, 1), (4, 9), (4, 9)))
    probe = Probe(replace(leaf, reads=tuple('start_' + name for name in leaf.reads)))
    assert probe.stats['neff_bytes'] > 0
    assert max(leaf.sbuf_peak, probe.stats['sbuf_bytes_per_partition']) <= _conv.CAPACITY
    return mjm, probe


def _inputs(mjm, size, case):
    lane = np.arange(size, dtype=np.float32)[:, None] / 256
    qpos = np.zeros((size, mjm.nq), np.float32)
    qpos[:, [0, 5, 10]] = lane + [-2., .375, 1.25]
    rates = np.zeros((size, 4, mjm.nv), np.float32)
    acc = np.zeros_like(rates)
    for index, (quat, spin) in enumerate(BALLS):
        base = ([3, -2, 1, 4], [-2, 1, 4, 3])[index]
        orientation = base + lane * [1, -2, 3, 1]
        qpos[:, quat] = orientation / np.linalg.norm(orientation, axis=1, keepdims=True)
        if case in ('slide_only', ('right_only', 'left_only')[index]):
            continue
        axes = ([[3, -1, 2], [2, -3, 1], [4, -2, 3], [1, -2, 4]],
                [[-1, 3, -2], [-4, 1, -2], [-2, 3, -1], [-3, 4, -2]])[index]
        rates[:, :, spin] = (1 + lane[:, :, None]) * axes
        acc[:, :, spin] = (index + 1) * np.roll(rates[:, :, spin], 1, axis=2)
    if case in ('both', 'reverse_slide'):
        left, right = (rates[:, :, spin] for _, spin in BALLS)
        assert np.all((left * right).sum(axis=2) < 0)
        assert np.all(np.linalg.norm(np.cross(left, right), axis=2) > 0)
    direction = -1 if case == 'reverse_slide' else 1
    rates[:, :, 4] = direction * (1 + lane) * [1., .5, -.75, -2.]
    acc[:, :, 4] = direction * (1 + lane) * [-8., -28., -24., -16.]
    rates[:, :, 8] = (1 + lane) * [-.5, .25, .75, 1.5]
    acc[:, :, 8] = (1 + lane) * [12., 20., 16., -4.]
    return qpos, rates[:, 0].copy(), 2 + lane, rates, acc


def _reference(mjm, inputs):
    qpos, qvel, clock, rates, acc = (array.astype(np.float64) for array in inputs)
    weights = np.array([1., 2., 2., 1.]) / 6
    for position, velocity in zip(qpos, weights @ rates, strict=True):
        mujoco.mj_integratePos(mjm, position, velocity, STEP)
    return dict(qpos=qpos, qvel=qvel + STEP * (weights @ acc), time=clock + STEP)


def _launch(probe, inputs):
    size = len(inputs[0])
    lanes = np.arange((size + 127) // 128 * 128) % size
    probe.bind(*(array[lanes].reshape(len(lanes), *shape[1:])
                 for array, shape in zip(inputs, probe.kernel.shapes, strict=True)))
    timings = probe.launch()
    assert len(timings) == len(lanes) // 128 and min(timings) > 0
    actual = {}
    for name, output, start in zip(probe.kernel.writes, probe.read(), inputs[:3], strict=True):
        assert output.shape == (len(lanes), 1, 1, start.shape[1])
        assert output.dtype == np.float32 and np.isfinite(output).all()
        actual[name] = output[:size, 0, 0].copy()
    return actual, timings


def _check(name, value, expected):
    from tests.support import kernel_contract_checks as _testing

    testing.assert_fields({name: value}, {name: expected}, 'integrate_rk4', dtype=np.float32)
    _testing.assert_kernel_fields('integrate_rk4', '*', {name: value}, {name: expected.astype(np.float32)})
    table = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']
    entry = testing._comparison_entry(table, 'integrate_rk4', '*', name, expected)
    error = abs(value - expected)
    return dict(max_abs=error.max(), float32_ratio=np.max(error / (abs(expected) + entry['floor'])) / entry['float32'])


def _run(mjm, probe, size, case):
    inputs = _inputs(mjm, size, case)
    expected = _reference(mjm, inputs)
    actual, timings = _launch(probe, inputs)
    errors = {name: _check(name, actual[name], value) for name, value in expected.items()}
    for name, start in zip(('qpos', 'qvel'), inputs[:2], strict=True):
        np.testing.assert_array_equal(actual[name][:, 0].view('u4'), start[:, 0].view('u4'))
    assert np.all(actual['qvel'][:, 4] * inputs[1][:, 4] < 0)
    rotations = []
    for quat, spin in BALLS:
        block = actual['qpos'][:, quat].astype(np.float64)
        norm_error = np.max(abs(np.linalg.norm(block, axis=1) - 1))
        delta = np.empty((size, 3))
        for row in range(size):
            mujoco.mju_subQuat(delta[row], block[row], expected['qpos'][row, quat])
        angle = np.max(np.linalg.norm(delta, axis=1))
        assert max(norm_error, angle) <= 16 * np.finfo(np.float32).eps
        if not inputs[3][:, :, spin].any():
            np.testing.assert_array_equal(actual['qvel'][:, spin], inputs[1][:, spin])
        rotations.append(dict(norm_error=norm_error, angle_rad=angle))
    record = dict(nenv=size, case=case, execute_us=timings, errors=errors, rotations=rotations)
    if case == 'reverse_slide':
        baseline, record['baseline_us'] = _launch(probe, _inputs(mjm, size, 'both'))
        for name, index in (('qpos', 5), ('qvel', 4)):
            keep = np.arange(actual[name].shape[1]) != index
            np.testing.assert_array_equal(actual[name][:, keep].view('u4'), baseline[name][:, keep].view('u4'))
            assert np.all(actual[name][:, index] != baseline[name][:, index])
    return record


def _reject(mjm, probe, fault):
    inputs = _inputs(mjm, 129, 'both')
    expected = _reference(mjm, inputs)
    indices = np.arange(mjm.nv)
    if fault == 'swap':
        indices[1:4], indices[5:8] = np.arange(5, 8), np.arange(1, 4)
    else:
        indices[5:8] = mjm.jnt_qposadr[3] + np.arange(3)
    wrong = (*inputs[:3], *(array[:, :, indices] for array in inputs[3:]))
    actual, timings = _launch(probe, wrong)
    for name in ('qpos', 'qvel'):
        with pytest.raises(AssertionError, match=f'^{name}:'):
            _check(name, actual[name], expected[name])
    return dict(fault=fault, rejected=['qpos', 'qvel'], nenv=129, execute_us=timings)


@pytest.fixture(scope='module')
def graph():
    return _build()


@pytest.mark.parametrize('size', SIZES)
@pytest.mark.parametrize('case', CASES)
def test_two_ball_commit(graph, size, case):
    _run(*graph, size, case)


@pytest.mark.parametrize('fault', ('swap', 'qpos_address'))
def test_reject_wrong_address(graph, fault):
    _reject(*graph, fault)


@pytest.fixture(scope='module')
def instruction_counts():
    from neuron_sim.runtime import device as _device

    compile_neff = _device._compile_neff
    counts = {}

    def measure(kernel, folder):
        result = compile_neff(kernel, folder)
        path, = (Path(folder) / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
        function, = json.loads(path.read_text())['functions']
        counts[kernel.build_key] = Counter(ins['engine'] for block in function['blocks']
                                           for ins in block['instructions'])
        return result

    with pytest.MonkeyPatch.context() as context:
        context.setattr(_device, '_compile_neff', measure)
        yield counts


@pytest.fixture(scope='module', params=MODELS)
def setup(request, instruction_counts):
    if request.param == 'pendula':
        source, model, _ = request.getfixturevalue('pendula_level3')
    else:
        source, model = scene(request.param)
    return request.param, source, model, instruction_counts


def forbidden(*args, **kwargs):
    pytest.fail('host state access during RK4')


@pytest.fixture(scope='module')
def pendula_level3(instruction_counts):
    from neuron_sim.runtime import device as _device
    from tests.support.mujoco_reference import adapters
    from tests.support.mujoco_reference import kernel_compare
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import runner
    from tests.support.mujoco_reference import segments

    segment = segments.get(SEGMENT)
    entry, = runner.plan_cases(segment, ['pendula'], nenv=128, seed=0, groups=1)
    case = runner.build_case(segment, entry['model'], entry['xml'], nenv=entry['nenv'],
                             variant=entry['variant'], seed=entry['seed'], group=entry['group'])
    adapter = adapters.EngineAdapter()
    tolerances = metrics.Tolerances.load()
    numpy_ref, blocked = runner.execute(adapter, case, 'float32', 'reference')
    assert not blocked
    kernel_compare.SimWatch.patch()
    with kernel_compare.SimWatch(adapter.root) as watch, patch.object(_device, 'upload', wraps=_device.upload) as upload:
        chip, blocked = runner.execute(adapter, case, 'float32', 'trn')
    upload.assert_called_once()
    model = upload.call_args.args[0]
    results = watch.chip_verdict() + runner.compare(case, chip, tolerances, 'float32', 'float32', blocked)
    rules = tolerances.for_model(case.model)
    for field in kernel_compare.direct_fields(segment, case.cand_only, case.undeclared):
        level = 'float32' if field == 'qvel' else 'chip'
        floor, tolerance = rules.lookup(case.key, field, level)
        results.append(metrics.check_array('chip/reference:' + field, chip[field], numpy_ref[field].astype(np.float64),
                                           floor, tolerance, np.float32))
    return case.mjm_e, model, results


def test_pendula_level3(pendula_level3):
    for result in pendula_level3[2]:
        assert result.ok, result.line()


def trace_reference(model, host):
    original = reference_rk4.run
    stages = []

    def traced(model, data, *, forward):
        def observe(dynamics, trial):
            result = forward(dynamics, trial)
            stages.append(result)
            return result

        return original(model, data, forward=observe)

    with patch.object(reference_rk4, 'run', traced):
        expected = launcher.run_segment(model, host, SEGMENT, device='reference')
    assert len(stages) == 3
    return expected, stages


def check_contact_replay(source, stages, index, rules):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    probe = mujoco.MjData(source)
    for stage, result in enumerate(stages, 1):
        probe.qpos[:] = result.qpos[index]
        mujoco.mj_fwdPosition(source, probe)
        probe.geom_xpos[:] = result.geom_xpos[index]
        probe.geom_xmat[:] = result.geom_xmat[index].reshape(-1, 9)
        mujoco.mj_collision(source, probe)
        contacts = mjref.contacts(source, probe)
        replay = metrics.replay32_source(source, probe.geom_xpos, probe.geom_xmat, contacts)
        fields = {key: getattr(result, key)[index:index + 1] for key in
                  ('contact_geom', 'contact_pos', 'contact_dist', 'contact_includemargin', 'contact_frame')}
        match = metrics.match_contacts(source, [contacts], fields, 'contact_assemble', rules,
                                      'float32', np.float32, replay=[replay])
        for check in match.results:
            assert check.ok, (index, stage, check.line())


def boundary_states(source, states, stages, program, storage, rules):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    exceptions = {}
    trials = []

    def capture(model, trial):
        trials.append((trial.qpos.copy(), mjref.contacts(model, trial)))

    previous = mujoco.get_mjcb_control()
    for index, initial in enumerate(states):
        trials.clear()
        final = copy(initial)
        try:
            mujoco.set_mjcb_control(capture)
            mujoco.mj_RungeKutta(source, final, 4)
        finally:
            mujoco.set_mjcb_control(previous)
        for stage, ((_, want), result) in enumerate(zip(trials, stages, strict=True), 1):
            got = {key: getattr(result, 'contact_' + key)[index] for key in ('geom', 'pos', 'dist', 'includemargin')}
            _, unmatched, problems = metrics.boundary_align(source, want, got, 'float32')
            assert not problems, (index, stage, problems)
            for side, slot, reason in unmatched:
                assert reason == 'margin', (index, stage, side, slot, reason)
                contact = want if side == 'mujoco' else got
                pair = tuple(map(int, contact['geom'][slot]))
                margin = float(contact['includemargin'][slot])
                band = metrics.boundary_band(source, pair, margin, contact['pos'][slot])
                distances = []
                probe = mujoco.MjData(source)
                for position, _ in trials:
                    probe.qpos[:] = position
                    mujoco.mj_fwdPosition(source, probe)
                    distances.append(mujoco.mj_geomDistance(source, probe, *pair, 1., None))
                if side == 'engine' and not np.any(np.all(want['geom'] == pair, axis=1)):
                    assert abs(distances[stage - 1] - margin) <= band, (index, stage, pair, distances)
                    candidate = int(result.contact_cand[index, slot])
                    assert candidate >= 0
                exceptions[index] = final
        if index in exceptions:
            check_contact_replay(source, stages, index, rules)
    assert len(exceptions) <= 2, list(exceptions)
    return exceptions


def check_outputs(actual, expected, exceptions, rules):
    from tests.support.mujoco_reference import metrics

    rows = np.ones(len(actual['time']), dtype=bool)
    rows[list(exceptions)] = False
    errors = {}
    for field, value in actual.items():
        reference = getattr(expected, field).astype(np.float64)
        result = metrics.check_array(field, value[rows], reference[rows], *rules.lookup(SEGMENT, field, 'chip'),
                                     np.float32, env_ids=np.flatnonzero(rows))
        assert result.ok, result.line()
        errors[field] = float(np.max(abs(value[rows] - reference[rows]), initial=0.))
        for index, final in exceptions.items():
            observed = value[index:index + 1]
            target = np.asarray(getattr(final, field)).reshape(observed.shape)
            check = metrics.check_array(field, observed, target, *rules.lookup(SEGMENT, field, 'float32'), np.float32)
            assert check.ok, f'env {index} C {field}: {check.line()}'
    return errors


def run(model, data):
    from neuron_sim.runtime import device as _device
    from neuron_sim.rigid.integrators import rk4_plan as rk

    runtime, session = _device._runtime()
    execute = type(session).execute
    calls = []

    def traced(*args, **kwargs):
        calls.append(1)
        return execute(*args, **kwargs)

    with patch.object(type(session), 'execute', traced), patch.object(runtime.NrtpyTensor, 'numpy', forbidden), \
            patch.object(_device, 'read_field', forbidden), patch.object(_device, 'read', forbidden), \
            patch.object(rk, '_bind', forbidden):
        assert launcher.run_segment(model, data, SEGMENT, device='trn') is data
    events = launcher.last_run()['launches']
    assert len(events) == len(calls)
    assert all(event['executed'] == 'chip' for event in events)
    (program, storage), = data.workspaces.values()
    check_graph(program, model)
    assert [(event['path'], event['batch'], event['nenv']) for event in events] == [
        (step.path, start // 128, min(data.nenv - start, 128))
        for step in program.steps for start in range(0, data.nenv, 128)]
    return program, storage, events


def inspect_step(program, storage, data, host):
    from neuron_sim.runtime import device as _device

    def read(value):
        tensors = storage[program.slots[value]]
        return np.concatenate([tensor.numpy() for tensor in tensors])[:data.nenv]

    for step in program.steps:
        if step.path == 'initial':
            for key, value in step.outputs.items():
                np.testing.assert_array_equal(read(value), getattr(host, key))
        if step.kernel.segment == 'rk4_pack':
            packed = read(step.outputs['rates'])
            for row in range(4):
                np.testing.assert_array_equal(packed[:, row], read(step.inputs[f'rate_{row}']))
            if step.path == 'pack_previous_qacc':
                np.testing.assert_array_equal(_device.read_field(data, 'qacc_warmstart'), packed[:, 3])
                weighted = sum(packed[:, row] * weight for row, weight in enumerate((1/6, 1/3, 1/3, 1/6)))
                np.testing.assert_array_equal(_device.read_field(data, 'qacc'), weighted)


@pytest.mark.parametrize('size', [128, 129])
def test_chip(setup, size):
    from neuron_sim.runtime import device as _device
    from neuron_sim.rigid.integrators import rk4_plan as rk
    from tests.support.mujoco_reference import metrics

    name, source, model, counts = setup
    rules = metrics.Tolerances.load().for_model(name)
    host, states = frame(source, model, size, 1)
    data = _device.upload(model, host)
    ids = np.arange(size)
    cache = None
    actual = warm = None
    for number in range(2):
        if number:
            if size == 129:
                host, states = frame(source, model, size, 7)
                changed = ('time', 'qpos', 'qvel', 'ctrl', 'qacc', 'qacc_warmstart')
            else:
                for index, state in enumerate(states):
                    state.time = actual['time'][index]
                    state.qpos[:] = actual['qpos'][index]
                    state.qvel[:] = actual['qvel'][index]
                    state.qacc_warmstart[:] = warm[index]
                    mujoco.mj_forward(source, state)
                host = loader.put_data(source, states, model, np.float32)
                changed = ('qacc',)
            for field in changed:
                _device.write(data, field, ids, getattr(host, field), Recorder())
        program, storage, events = run(model, data)
        identity = id(program), [event['build_id'] for event in events]
        if cache is not None:
            assert identity == cache
        cache = identity
        inspect_step(program, storage, data, host)
        actual = {key: _device.read_field(data, key) for key in rk.STATE}
        warm = _device.read_field(data, 'qacc_warmstart')
        expected, stages = trace_reference(model, host)
        exceptions = boundary_states(source, states, stages, program, storage, rules) if name != 'pendula' else {}
        check_outputs(actual, expected, exceptions, rules)
        if name == 'humanoid' and number == 0:
            assert 23 in exceptions
            corrupted = actual | {'qvel': actual['qvel'].copy()}
            corrupted['qvel'][23, 13] += 1
            with pytest.raises(AssertionError, match='env 23 C qvel'):
                check_outputs(corrupted, expected, exceptions, rules)
        instructions = Counter()
        for step in program.steps:
            instructions.update(counts[step.kernel.build_key])
