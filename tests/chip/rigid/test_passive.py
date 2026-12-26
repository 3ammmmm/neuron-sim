"""Resident velocity, passive and actuation launches; diagnostic sum on the host.

Interleave RK4 half steps and passive forces on resident Trainium tensors.
"""

import copy
from collections import Counter
from functools import cache
from hashlib import sha256
from inspect import getclosurevars
from statistics import median

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.actuation.core.actuation import reference as actuation
from neuron_sim.rigid.core.passive import reference as passive
from neuron_sim.rigid.core.velocity import reference as velocity
from neuron_sim.rigid.integrators.integrate_rk4.static import stage_model
from neuron_sim.rigid.core.passive import reference as passive_ref
from neuron_sim.rigid.tendons.tendon import reference as tendon_ref
from neuron_sim.rigid.core.velocity import reference as velocity_ref
from neuron_sim.types import DisableBit
from tests.support.chip_probe import SIZES, Probe
from tests.chip.rigid.test_tendon import check_tangent_path
from tests.rigid.tendons.test_shared_tendon_power import _balance, _reference, _source
from tests.rigid.tendons.test_tendon_dual_force_acceleration import STAGES
from tests.chip.actuation.test_transmission import chip_result, launch, overwrite
from tests.support.segment_chip_measure import kernel_compare, metrics, runner, segments
from tests.support import segment_chip_measure as chip_measure

pytestmark = pytest.mark.chip

SHAPES = ('sphere', 'cylinder')
MODES = ('both', 'no_motor', 'no_passive')
CHAIN = STAGES[:-1]
TABLE = metrics.CaseTolerances(metrics.Tolerances.load(), {})
COMPARISON = (runner, TABLE)


def _build(shape):
    from neuron_sim.rigid.core.passive import kernel as passive
    source = _source(COMPARISON, np.float32, shape=shape)
    model = loader.put_model(source).cast(np.float32)
    probes = {stage.BINDING.segment: Probe(stage.build(model)) for stage, _ in CHAIN}
    unloaded = copy.copy(source)
    unloaded.tendon_stiffness[:] = unloaded.tendon_damping[:] = 0
    bare = loader.put_model(unloaded).cast(np.float32)
    alternate = dict(probes, passive=Probe(passive.build(bare)))
    return {'both': (source, model, probes), 'no_motor': (source, model, probes),
            'no_passive': (unloaded, bare, alternate)}


def _frame(source, model, size, frame_index, mode):
    data = loader.make_data(model, size, np.float32)
    rows = np.arange(size)
    height = (.75, .25, .125, .75)[frame_index]
    data.qpos[:, 0] = (rows % 7) / 128
    data.qpos[:, 1] = height
    data.qpos[:, 2] = height + (rows % 5 + 1) / 64
    if frame_index == 2:
        data.qpos[:3] = [[0, .501, .501], [0, .5, .5], [0, .499, .499]]
    data.qvel[:] = np.array([.3125, -.4375, .1875]) * np.where(rows[:, None] % 2, -1, 1)
    data.qvel[-1] = 0
    data.ctrl[:, 0] = 0 if mode == 'no_motor' else np.where(rows % 3, -.625, .75) + rows / 4096
    states = _reference(source, data)
    pose = {}
    for name in CHAIN[0][0].build(model).input_names:
        values = np.stack([getattr(state, name) for state in states]).astype(np.float32)
        pose[name] = values.reshape(getattr(data, name).shape)
    return data.replace(**pose), states


def _launch(probes, view):
    times = []
    for probe in probes.values():
        probe.view = view
        samples = probe.launch()
        assert len(samples) == view._data.nenv // 128
        times.extend(samples)
    return sum(times)


def _case(source, states, spec):
    records = [runner.snapshot(spec, source, state, {}) for state in states]
    return runner.Case(spec, spec.name, '*', 'inline', None, len(states), 1425, 0, 1,
                       source, source, states, records, {})


def _compare(source, model, states, inputs, actual, shape, frame_index):
    from tests.support import kernel_contract_checks as _testing
    ratios = {}
    local = inputs
    for stage, numpy_ref in CHAIN:
        name = stage.BINDING.segment
        spec = segments.get(name)
        reference = numpy_ref.run(model, local)
        got = {field: getattr(actual, field) for field in spec.writes}
        want = {field: getattr(reference, field) for field in spec.writes}
        local = local.replace(**got)
        expected = states
        if name == 'tendon' and shape == 'sphere' and frame_index == 2 and actual.ten_wrapnum[1, 0] == 4:
            expected = states.copy()
            expected[1] = copy.copy(states[1])
            point = {key: value[1:2] for key, value in got.items()}
            target = {key: value[1:2] for key, value in want.items()}
            check_tangent_path(source, expected[1], point, target)
            _testing.assert_kernel_fields(name, '*', point, target)
            for field in ('ten_wrapnum', 'wrap_obj', 'wrap_xpos'):
                want[field] = want[field].copy()
                want[field][1, :target[field].shape[1]] = target[field][0]
        case = _case(source, expected, spec)
        checks = runner.compare(case, got, TABLE, 'float32', np.float32)
        checks += kernel_compare.kernel_vs_reference(case, got, want, TABLE, 'chip')
        assert len(checks) == 2 * len(spec.writes)
        assert all(item.ok for item in checks), [item.line() for item in checks if not item.ok]
        ratios[name] = float(max(item.err / item.tol for item in checks if item.tol))
    return ratios


def _power(source, states, data):
    total = data.qfrc_passive + data.qfrc_actuator
    return _balance(COMPARISON, source, states, data.replace(qfrc_smooth=total))


def _faults(source, states, view, probes, previous, actual):
    for segment, field, stale in [('passive', 'qfrc_passive', ('ten_length', 'ten_J', 'ten_velocity')),
                                  ('actuation', 'qfrc_actuator', ('actuator_moment',))]:
        correct = getattr(actual, field)
        faults = {'double': 2 * correct}
        for key in stale:
            view._store(key, np.arange(actual.nenv), getattr(previous, key))
            probes[segment].launch()
            faults[key] = view.read(field)[field]
            view._store(key, np.arange(actual.nenv), getattr(actual, key))
        probes[segment].launch()
        np.testing.assert_array_equal(view.read(field)[field], correct)
        spec = segments.get(segment)
        case = _case(source, states, spec)
        outputs = {key: getattr(actual, key) for key in spec.writes}
        for fault, bad in faults.items():
            with pytest.raises(AssertionError, match=field.removeprefix('qfrc_') + '_power'):
                _power(source, states, actual.replace(**{field: bad}))
            checks = runner.compare(case, outputs | {field: bad}, TABLE, 'float32', np.float32)
            assert [item.field for item in checks if not item.ok] == [field], fault


def _run(bundle, shape, size, mode, timed=False):
    from tests.support import kernel_contract_checks as _testing
    source, model, probes = bundle[mode]
    fields = [field for probe in probes.values() for field in probe.kernel.writes]
    initial = loader.make_data(model, size, np.float32)
    view = _testing.resident_view(model, initial.replace(**{
        field: np.full_like(getattr(initial, field), 17) for field in fields}))
    history = []
    ratios = {}
    for frame_index in range(4):
        inputs, states = _frame(source, model, size, frame_index, mode)
        for key in (*probes['tendon'].kernel.input_names, 'qpos', 'qvel', 'ctrl'):
            view._store(key, np.arange(size), getattr(inputs, key))
        _launch(probes, view)
        first = view.read(*fields)
        _launch(probes, view)
        for key, repeat in view.read(*fields).items():
            assert np.isfinite(repeat).all()
            np.testing.assert_array_equal(first[key].view('I'), repeat.view('I'), err_msg=key)
        actual = inputs.replace(**first)
        errors = _compare(source, model, states, inputs, actual, shape, frame_index)
        errors['power_and_projection'] = max(_power(source, states, actual).values())
        for key, value in errors.items():
            ratios[key] = max(ratios.get(key, 0.), value)
        if frame_index == 1 and mode == 'both':
            _faults(source, states, view, probes, history[0], actual)
        history.append(actual)
    report = dict(max_error_over_bound=ratios, deterministic_frames=len(history))
    if timed:
        steps = [_launch(probes, view) for _ in range(1000 // (size // 128))]
        report.update(launches_per_stage=1000, median_chain_us=median(steps), us_per_env=median(steps) / size)
    return history, report


@pytest.fixture(scope='module', params=SHAPES)
def device(request):
    return request.param, _build(request.param)


@pytest.fixture(scope='module', params=SIZES)
def runs(device, request):
    shape, bundle = device
    return {mode: _run(bundle, shape, request.param, mode)[0] for mode in MODES}


def test_switch(runs):
    clear, enter, deep, exit_frame = runs['both']
    for data, count in ((clear, 2), (enter, 4), (exit_frame, 2)):
        np.testing.assert_array_equal(data.ten_wrapnum, count)
    np.testing.assert_array_equal(deep.ten_wrapnum[[0, 2], 0], [2, 4])
    np.testing.assert_array_equal(deep.ten_wrapnum[3:], 4)
    for key in ('ten_length', 'ten_J', 'actuator_moment', 'ten_velocity', 'actuator_velocity',
                'qfrc_spring', 'qfrc_damper', 'qfrc_passive', 'qfrc_actuator'):
        assert not np.array_equal(getattr(clear, key), getattr(enter, key)), key
        np.testing.assert_array_equal(getattr(clear, key), getattr(exit_frame, key))


@pytest.mark.parametrize('mode,removed,kept', [('no_motor', 'actuator', 'passive'),
                                               ('no_passive', 'passive', 'actuator')])
def test_isolation(runs, mode, removed, kept):
    for both, single in zip(runs['both'], runs[mode], strict=True):
        assert np.any(getattr(both, 'qfrc_' + removed))
        np.testing.assert_array_equal(getattr(single, 'qfrc_' + removed), 0)
        for key in ('ten_length', 'ten_J', 'ten_velocity', 'actuator_moment', 'actuator_velocity', 'qfrc_' + kept):
            np.testing.assert_array_equal(getattr(single, key), getattr(both, key))


def _resources(bundle):
    probes = dict(bundle['both'][2], passive_off=bundle['no_passive'][2]['passive'])
    return {name: probe.stats for name, probe in probes.items()}


def measure():
    models = {}
    for shape in SHAPES:
        bundle = _build(shape)
        runs = {}
        for size in SIZES:
            runs[size] = {mode: _run(bundle, shape, size, mode, True)[1] for mode in MODES}
        models[shape] = dict(resources=_resources(bundle), runs=runs)
    return dict(target='trn2', G=1, models=models,
                timing='Median sum of blocking execute times on resident exit frame, after warmup; no speed gate',
                resources='Post-coloring BIR counts and non-reserved SB interval union per partition')


DAMPING_BIAS_STAGES = (velocity, passive, actuation)
FIELDS = ('actuator_velocity', *passive.BINDING.writes, 'actuator_force', 'qfrc_actuator')
PATHS = ('qfrc_passive', 'qfrc_actuator')


def make_model(nv):
    slide = '<joint name="slide" type="slide" axis="1 0 0" damping=".75"/>' if nv == 2 else ''
    drive = '<general joint="slide" gear="-1" biasprm="0 0 .75"/>' if nv == 2 else ''
    xml = f'''<mujoco><default><general biastype="affine" gainprm="1"/></default>
      <worldbody><body><joint name="pivot" damping="1.5"/>{slide}<geom size=".1"/></body></worldbody>
      <actuator><general joint="pivot" gear="2" biasprm="0 0 .375"/>{drive}</actuator></mujoco>'''
    mjm = mujoco.MjModel.from_xml_string(xml)
    return mjm, loader.put_model(mjm).cast(np.float32)


@pytest.fixture(scope='module', params=[1, 2])
def models(request):
    return *make_model(request.param), metrics.Tolerances.load().for_model('*')


def frame(mjm, model, nenv, sign, mode):
    sources = []
    for row in range(nenv):
        state = mujoco.MjData(mjm)
        speed = sign * np.array([.625 + row / 512, -.375 - row / 256])[:model.nv]
        state.qvel[:] = speed
        if mode in ('aligned', 'passive_only'):
            bias = mjm.actuator_biasprm[:, 2] * mjm.actuator_gear[:, 0] * speed
            state.ctrl[:] = -2 * bias if mode == 'aligned' else -bias
        elif mode == 'actuator_only':
            state.qvel[:] = 0
            state.ctrl[:] = speed
        elif mode == 'near_cancel':
            state.qvel[:] *= 1.03
            state.ctrl[:] = sign * 1.e-5
        else:
            assert mode == 'cancel'
        sources.append(state)
    inputs = testing.staged(mjm, sources, 'mj_fwdPosition')
    outputs = testing.staged(mjm, inputs, 'mj_fwdVelocity', 'mj_fwdActuation')
    return loader.put_data(mjm, inputs, model, np.float32), loader.put_data(mjm, outputs, model, np.float64)


def sum_error(actual, expected):
    total = actual['qfrc_passive'] + actual['qfrc_actuator']
    damping, drive = expected.qfrc_passive, expected.qfrc_actuator
    error = abs(total - (damping + drive))
    bound = 16 * np.finfo(np.float32).eps * (abs(damping) + abs(drive) + 1)
    return total, dict(max_abs=float(error.max()), max_ratio=float((error / bound).max()))


def compare(model, data, expected, actual, rules):
    errors = {}
    for stage in DAMPING_BIAS_STAGES:
        segment = stage.BINDING.segment
        replay = stage.run(model, data)
        got = {name: actual[name] for name in stage.BINDING.writes if name in actual}
        reference = {name: getattr(expected, name) for name in got}
        testing.assert_fields(got, reference, segment, '*', np.float32)
        for name, value in got.items():
            result = chip_result(rules, segment, name, value, getattr(replay, name))
            assert result.ok, result.line()
            errors[name] = dict(chip_scaled=float(result.err), c_abs=float(abs(value - reference[name]).max()))
        data = data.replace(**got)
    assert errors.keys() == set(FIELDS)
    total, errors['sum'] = sum_error(actual, expected)
    assert errors['sum']['max_ratio'] <= 1, errors
    return total, errors


def check_point(mode, actual, total):
    damping, drive = (actual[name] for name in PATHS)
    np.testing.assert_array_equal(actual['qfrc_damper'], damping)
    assert np.all((damping == 0) == (mode == 'actuator_only'))
    assert np.all((drive == 0) == (mode == 'passive_only'))
    if mode == 'aligned':
        assert np.all(damping * drive > 0)
    elif mode == 'cancel':
        assert np.all(total == 0)
    elif mode == 'near_cancel':
        assert np.all((abs(total) > 0) & (abs(total) < np.minimum(abs(damping), abs(drive))))
    else:
        np.testing.assert_array_equal(total, drive if mode == 'actuator_only' else damping)


def negatives(model, view, previous, data, expected, actual):
    reports = []
    velocity_now = actual['actuator_velocity']
    for fault, stages, rejected in (
        ('stale_qvel', DAMPING_BIAS_STAGES, ('actuator_velocity', 'qfrc_damper', *PATHS, 'actuator_force')),
        ('stale_actuator_velocity', (passive, actuation), ('actuator_velocity', 'actuator_force', 'qfrc_actuator')),
        ('no_drive', (actuation,), ('actuator_force', 'qfrc_actuator')),
        ('no_damping', (passive, actuation), ('qfrc_damper', 'qfrc_passive')),
    ):
        if fault == 'stale_qvel':
            overwrite(view, 'qvel', previous.qvel)
        elif fault == 'stale_actuator_velocity':
            overwrite(view, 'qvel', data.qvel)
        elif fault == 'no_drive':
            overwrite(view, 'actuator_velocity', np.zeros_like(velocity_now))
        else:
            overwrite(view, 'actuator_velocity', velocity_now)
            overwrite(view, 'qvel', np.zeros_like(data.qvel))
        records = launch(model, view, stages)
        wrong = view.read(*FIELDS)
        if fault == 'no_drive':
            assert np.all(wrong['qfrc_actuator'] == 0)
        if fault == 'no_damping':
            assert np.all(wrong['qfrc_passive'] == 0)
        errors = {}
        for name in rejected:
            segment = next(stage.BINDING.segment for stage in DAMPING_BIAS_STAGES if name in stage.BINDING.writes)
            assert np.isfinite(wrong[name]).all()
            with pytest.raises(AssertionError, match=name):
                testing.assert_fields(wrong, {name: getattr(expected, name)}, segment, '*', np.float32)
            errors[name] = float(abs(wrong[name] - getattr(expected, name)).max())
        for name in PATHS:
            if name not in rejected:
                np.testing.assert_array_equal(wrong[name], getattr(expected, name))
        _, error = sum_error(wrong, expected)
        if fault == 'stale_qvel':
            assert error['max_ratio'] == 0
        else:
            assert error['max_ratio'] > 1
        reports.append(dict(fault=fault, launches=records, rejected_c_abs=errors, sum=error))
    return reports


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('sign', [1, -1])
def test_damping_bias(models, nenv, sign):
    from tests.support import kernel_contract_checks as _testing
    mjm, model, rules = models
    report = dict(nv=model.nv, nenv=nenv, sign=sign, frames=[])
    previous = None
    for mode, direction in (('aligned', sign), ('cancel', -sign), ('passive_only', sign),
                            ('actuator_only', -sign), ('near_cancel', -sign)):
        data, expected = frame(mjm, model, nenv, direction, mode)
        if previous is None:
            view = _testing.resident_view(model, data)
        else:
            for name in ('qvel', 'ctrl'):
                overwrite(view, name, getattr(data, name))
        records = launch(model, view, DAMPING_BIAS_STAGES)
        actual = view.read(*FIELDS)
        total, errors = compare(model, data, expected, actual, rules)
        check_point(mode, actual, total)
        tail = {name: actual[name][-1].tolist() for name in FIELDS}
        tail.update(qvel=data.qvel[-1].tolist(), ctrl=data.ctrl[-1].tolist(), sum=total[-1].tolist())
        report['frames'].append(dict(mode=mode, launches=records, last_row=tail, errors=errors))
        if mode == 'cancel' and nenv == 129 and sign == 1:
            report['negative'] = negatives(model, view, previous, data, expected, actual)
        previous = data


XML = """
<mujoco>
  <option integrator="RK4"/>
  <worldbody><body><joint type="slide" stiffness="4" damping="2"/>
    <geom type="sphere" size=".1"/>
  </body></worldbody>
  <sensor><clock/></sensor>
</mujoco>
"""
STAGE_MODEL_VERSIONS_SIZES = (7, 129)
FAULTS = ('swap_half', 'model', 'version', 'overwrite')
TOL = chip_measure.metrics.Tolerances.load().for_model('*')


@cache
def _models():
    from neuron_sim.rigid.integrators.integrate_rk4 import kernel as integrate_rk4
    from neuron_sim.rigid.core.passive import kernel as passive
    models = {}
    for key, timestep in [('A', .125), ('B', .25)]:
        source = mujoco.MjModel.from_xml_string(XML)
        source.opt.timestep = timestep
        if key == 'B':
            source.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_DAMPER)
        outer = loader.put_model(source).cast(np.float32)
        stage = stage_model(outer)
        assert stage is not outer and stage.opt.disableflags == outer.opt.disableflags | DisableBit.SENSOR
        bound = getclosurevars(integrate_rk4.build(outer).run).nonlocals
        consumer = passive.build(stage)
        assert any(node is consumer for node in bound['forward'])
        assert consumer.input_names == (('qpos', 'qvel') if key == 'A' else ('qpos',))
        assert consumer.output_names == passive.BINDING.writes
        assert bound['half'].writes == ('qpos', 'qvel', 'time')
        models[key] = source, stage, bound['half'], consumer
    assert models['A'][1].sizes == models['B'][1].sizes
    return models


def _stage_model_versions_reference(source, inputs):
    step = source.opt.timestep / 2
    values = {name: array.astype(np.float64) for name, array in inputs.items()}
    for position, rate in zip(values['qpos'], values['position_rate'], strict=True):
        mujoco.mj_integratePos(source, position, rate, step)
    return dict(qpos=values['qpos'], qvel=values['qvel'] + step * values['previous_qacc'], time=values['time'] + step)


def _forces(source, state, outputs):
    row = mujoco.MjData(source)
    result = {name: [] for name in outputs}
    for index, position in enumerate(state['qpos']):
        row.qpos[:] = position
        row.qvel[:] = state['qvel'][index]
        row.time = state['time'][index]
        mujoco.mj_passive(source, row)
        for name in outputs:
            result[name].append(getattr(row, name).copy())
    return {name: np.stack(rows) for name, rows in result.items()}


def _stage_model_versions_compare(segment, actual, expected):
    testing.assert_fields(actual, expected, segment, dtype=np.float32)
    ratios = {}
    for name, reference in expected.items():
        floor, bound = TOL.lookup(segment, name, 'chip')
        target = reference.astype(np.float32).astype(np.float64)
        error = float(np.max(abs(actual[name] - target) / (abs(target) + floor)))
        assert error <= bound, f'{name}: {error} > {bound}'
        ratios[name] = error / bound
    return ratios


class Transfers(Counter):
    def transfer(self, direction, size):
        assert direction == 'out'
        self['downloads'] += 1
        self['bytes_out'] += size


def _stage_model_versions_run(nenv, fault=None):
    from neuron_sim.runtime import device as _device
    models = _models()
    rows = [min(128, nenv - start) for start in range(0, nenv, 128)]
    lane = np.arange(nenv, dtype=np.float32) / 256
    transfers = Transfers()
    inputs, states, trials, results = {}, {}, {}, {}
    events, slots, owners = [], {}, {}

    def upload(name, array):
        indices = np.arange(len(rows) * 128)
        indices[nenv:] = 0
        return [_device._upload_batch(array[batch], name, transfers) for batch in indices.reshape(-1, 128)]

    def retain(label, data, names):
        slots[label] = {name: data.tensors[name].copy() for name in names}
        for name, tensors in slots[label].items():
            for batch, tensor in enumerate(tensors):
                previous = owners.get(id(tensor))
                if fault == 'overwrite' and label == 'A2' and name == 'qpos':
                    assert previous == ('A1', name, batch)
                else:
                    assert previous is None, f'early overwrite: {previous}'
                owners[id(tensor)] = (label, name, batch)

    for index, label in enumerate(('A1', 'B1', 'A2')):
        speed = (lane + 1 + index)[:, None]
        values = dict(qpos=(lane + .25 + index)[:, None], qvel=speed, time=lane + index,
                      position_rate=speed.copy(), previous_qacc=(lane - 2 - index)[:, None])
        inputs[label] = values
        states[label] = _stage_model_versions_reference(models[label[0]][0], values)
        fields = {name: (array.shape[1:], array.dtype) for name, array in values.items()}
        tensors = {name: upload(name, array) for name, array in values.items()}
        trials[label] = _device.DeviceData(nenv, lane.dtype, fields, tensors, {})
        retain(label + '.input', trials[label], values)

    def launch_leaf(key, leaf, data, label, expected_source):
        reads = leaf.input_names or leaf.reads
        writes = leaf.output_names or leaf.writes
        origins = []
        for batch in range(len(rows)):
            sources = {}
            for name in reads:
                version, field, part = owners[id(data.tensors[name][batch])]
                assert (field, part) == (name, batch)
                sources[name] = version
            origins.append(sources)
        launches = []
        _device._launch(models[key][1], data, leaf, launches, transfers)
        assert data.written == set(writes)
        retain(label, data, writes)
        for batch, (count, item) in enumerate(zip(rows, launches, strict=True)):
            assert (item['kernel'], item['executed'], item['nenv']) == (leaf.segment, 'chip', count)
            assert item['seconds'] > 0 and item['instructions'] == leaf.instructions
            assert item['sbuf_peak'] == leaf.sbuf_peak
            events.append(dict(id=len(events), model=key, batch=batch, reads=origins[batch],
                               expected_source=expected_source, output=label, **item))

    def produce(label):
        data = trials[label]
        if label == 'A2' and fault == 'overwrite':
            for batch, tensor in enumerate(slots['A1']['qpos']):
                data.spare['qpos', batch] = tensor
        key = label[0]
        if fault == 'swap_half' and label in ('A1', 'B1'):
            key = 'B' if key == 'A' else 'A'
        launch_leaf(key, models[key][2], data, label, label + '.input')

    def consume(label, output):
        last = output == 'A1.repeat'
        key = 'B' if last and fault == 'model' else label[0]
        version = 'B1' if last and fault == 'version' else label
        leaf = models[key][3]
        tensors = {name: slots[version][name] for name in leaf.input_names}
        tensors.update({name: [None] * len(rows) for name in leaf.output_names})
        fields = {name: ((1,), lane.dtype) for name in tensors}
        data = _device.DeviceData(nenv, lane.dtype, fields, tensors, {})
        launch_leaf(key, leaf, data, output, label)
        results[output] = label

    produce('A1')
    produce('B1')
    consume('A1', 'A1.first')
    produce('A2')
    consume('B1', 'B1.first')
    consume('A2', 'A2.first')
    consume('A1', 'A1.repeat')
    assert transfers == {'uploads': 15 * len(rows), 'bytes_in': 15 * len(rows) * 512}
    for event in events:
        expected = event['expected_source']
        last = event['output'] == 'A1.repeat'
        want_model = 'B' if last and fault == 'model' else expected[0]
        if fault == 'swap_half' and event['output'] in ('A1', 'B1'):
            want_model = {'A1': 'B', 'B1': 'A'}[event['output']]
        assert event['model'] == want_model
        for name, origin in event['reads'].items():
            want = expected
            if last and fault == 'version':
                want = 'B1'
            if last and fault == 'overwrite' and name == 'qpos':
                want = 'A2'
            assert origin == want

    snapshots, digests, ratios = {}, {}, {}
    for label, tensors in slots.items():
        fields = {name: (tuple(parts[0].shape[1:]), lane.dtype) for name, parts in tensors.items()}
        data = _device.DeviceData(nenv, lane.dtype, fields, tensors, {})
        snapshot = {name: _device.read(data, name, np.arange(nenv), transfers) for name in tensors}
        snapshots[label] = snapshot
        digests[label] = {name: sha256(array.tobytes()).hexdigest() for name, array in snapshot.items()}
    assert transfers['downloads'] == 44 * len(rows)
    assert transfers['bytes_out'] == transfers['downloads'] * 512
    rejections = {}
    observed_states = states.copy()
    for label, values in inputs.items():
        for name, array in values.items():
            assert snapshots[label + '.input'][name].tobytes() == array.tobytes()
        expected = states[label].copy()
        if fault == 'swap_half' and label in ('A1', 'B1'):
            with pytest.raises(AssertionError, match='^qpos: .* > ') as caught:
                _stage_model_versions_compare('integrate_rk4', snapshots[label], expected)
            rejections[label] = str(caught.value).splitlines()[0]
            other = 'B' if label == 'A1' else 'A'
            expected = observed_states[label] = _stage_model_versions_reference(models[other][0], values)
        if fault == 'overwrite' and label == 'A1':
            with pytest.raises(AssertionError, match='^qpos: .* > ') as caught:
                _stage_model_versions_compare('integrate_rk4', snapshots[label], expected)
            rejections[label] = str(caught.value).splitlines()[0]
            expected['qpos'] = states['A2']['qpos']
        ratios[label] = _stage_model_versions_compare('integrate_rk4', snapshots[label], expected)

    for output, label in results.items():
        actual = snapshots[output]
        expected = _forces(models[label[0]][0], observed_states[label], actual)
        if fault in ('model', 'version', 'overwrite') and output == 'A1.repeat':
            with pytest.raises(AssertionError, match='^qfrc_passive: .* > ') as caught:
                _stage_model_versions_compare('passive', actual, {'qfrc_passive': expected['qfrc_passive']})
            rejections[output] = str(caught.value).splitlines()[0]
            state = states['B1' if fault == 'version' else 'A1'].copy()
            if fault == 'overwrite':
                state['qpos'] = states['A2']['qpos']
            expected = _forces(models['B' if fault == 'model' else 'A'][0], state, actual)
        ratios[output] = _stage_model_versions_compare('passive', actual, expected)
    if not fault:
        assert digests['A1.first'] == digests['A1.repeat']
    return dict(nenv=nenv, fault=fault, rejections=rejections, launches=events, transfers=transfers,
                sha256=digests, chip_ratios=ratios)


@pytest.mark.parametrize('nenv', STAGE_MODEL_VERSIONS_SIZES)
def test_interleaved_stages(nenv):
    _stage_model_versions_run(nenv)


@pytest.mark.parametrize('nenv', STAGE_MODEL_VERSIONS_SIZES)
@pytest.mark.parametrize('fault', FAULTS)
def test_reject_wrong_stage(nenv, fault):
    assert _stage_model_versions_run(nenv, fault)['rejections']


RULES = metrics.Tolerances.load().for_model('*')
COEF = np.array([1.5, -.75])
LOCAL = np.array([.5, 1.25])
CABLE = 2.
MATRIX = np.diag(LOCAL) + CABLE * np.outer(COEF, COEF)
SPEEDS = {'same': (1, 1), 'opposite': (1, -2), 'cancel': (1, 2), 'first_only': (1, 0),
          'second_only': (0, 1), 'rest': (0, 0), 'reverse_transfer': (1, 3)}
CONFIGS = {'both': (LOCAL, CABLE), 'joint': (LOCAL, 0.), 'tendon_only': (np.zeros(2), CABLE),
           'no_cross': (MATRIX.diagonal(), 0.), 'double': (LOCAL, 2 * CABLE)}
PATH = ('ten_length', 'ten_J', 'ten_wrapadr', 'ten_wrapnum')


def _coupled_damping_build():
    from neuron_sim.rigid.core.passive import kernel as passive
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from neuron_sim.rigid.core.velocity import kernel as velocity
    models = {}
    probes = {}
    for name, (joint, damping) in CONFIGS.items():
        source = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody><body>
          <joint name="x" type="slide" axis="1 0 0" damping="{joint[0]}"/>
          <joint name="y" type="slide" axis="0 1 0" damping="{joint[1]}"/><geom size=".1"/>
          </body></worldbody><tendon><fixed damping="{damping}">
          <joint joint="x" coef="{COEF[0]}"/><joint joint="y" coef="{COEF[1]}"/>
          </fixed></tendon></mujoco>''')
        model = loader.put_model(source).cast(np.float32)
        models[name] = source, model
        probes[name] = Probe(passive.build(model))
    model = models['both'][1]
    probes['tendon'] = Probe(tendon.build(model))
    probes['velocity'] = Probe(velocity.build(model))
    return models, probes


def _coupled_damping_run(bundle, mode, size, fault=None):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.core.passive import kernel as passive
    FORCES = passive.BINDING.writes
    models, probes = bundle
    data = loader.make_data(models['both'][1], size, np.float32)
    rows = np.arange(size)
    data.qpos[:] = np.column_stack((rows / 512 - .125, (rows % 7) / 32))
    data.qvel[:] = np.outer(np.where(rows % 2, -1, 1) * (.25 + rows / 512), SPEEDS[mode])
    for field in (*PATH, 'ten_velocity', *FORCES):
        getattr(data, field).fill(17)
    view = _testing.resident_view(models['both'][1], data)
    timings = {}

    def launch_probe(name):
        probe = probes[name]
        probe.view = view
        timings[name] = probe.launch()
        assert len(timings[name]) == (size + 127) // 128

    launch_probe('tendon')
    launch_probe('velocity')
    forces = {}
    for name in (fault,) if fault else ('both', 'joint', 'tendon_only'):
        launch_probe(name)
        forces[name] = view.read(*FORCES)
    path = view.read(*PATH, 'ten_velocity')
    speed = data.qvel.astype(np.float64)
    rate = speed @ COEF
    total = -speed @ MATRIX
    if fault:
        faulty_matrix = np.diag(MATRIX.diagonal()) if fault == 'no_cross' else MATRIX + CABLE * np.outer(COEF, COEF)
        states = _states(models['both'][0], data)
        independent = np.stack([state.qfrc_passive for state in states])
        rejected = {}
        for field in ('qfrc_damper', 'qfrc_passive'):
            wrong = forces[fault][field]
            np.testing.assert_array_equal(wrong, -speed @ faulty_matrix)
            with pytest.raises(AssertionError, match=field):
                testing.assert_fields({field: wrong}, {field: total}, 'passive', '*', np.float32)
            rejected[field] = float(np.max(abs(wrong - total)))
        with pytest.raises(AssertionError, match='qfrc_passive'):
            _forward(forces[fault]['qfrc_passive'], independent)
        assert np.all(np.sum(speed * forces[fault]['qfrc_passive'], axis=1) != np.sum(speed * total, axis=1))
        return dict(matrix=faulty_matrix.tolist(), max_abs_error=rejected, launch_us=timings)

    np.testing.assert_array_equal(path['ten_J'][:, 0], np.broadcast_to(COEF, speed.shape))
    np.testing.assert_array_equal(path['ten_length'][:, 0], data.qpos @ COEF)
    np.testing.assert_array_equal(path['ten_velocity'][:, 0], rate)
    np.testing.assert_array_equal(path['ten_wrapnum'], 0)
    targets = {'both': total, 'joint': -speed * LOCAL, 'tendon_only': -CABLE * rate[:, None] * COEF}
    power = {'joint': -(speed**2 @ LOCAL), 'tendon_only': -CABLE * rate**2}
    power['both'] = power['joint'] + power['tendon_only']
    errors = {}
    for name, actual in forces.items():
        errors[name] = _coupled_damping_compare(*models[name], data, path, actual, name == 'both')
        for field in ('qfrc_damper', 'qfrc_passive'):
            np.testing.assert_array_equal(actual[field], targets[name])
        work = speed * actual['qfrc_passive']
        np.testing.assert_array_equal(work.sum(axis=1), power[name])
        assert np.all(power[name] <= 0)
        if name == 'tendon_only' and mode in ('same', 'reverse_transfer'):
            assert np.all(work.prod(axis=1) < 0)
    np.testing.assert_array_equal(forces['both']['qfrc_passive'],
                                  forces['joint']['qfrc_passive'] + forces['tendon_only']['qfrc_passive'])
    return dict(nenv=size, launch_us=timings, errors=errors, qvel=speed[0].tolist(),
                ten_velocity=float(path['ten_velocity'][0, 0]),
                force={key: value['qfrc_passive'][0].tolist() for key, value in forces.items()},
                power={key: float(speed[0] @ value['qfrc_passive'][0]) for key, value in forces.items()})


def _forward(actual, reference):
    testing.assert_fields({'qfrc_passive': actual}, {'qfrc_passive': reference}, 'forward', '*', np.float32)


def _states(source, data):
    states = []
    for position, speed in zip(data.qpos, data.qvel, strict=True):
        state = mujoco.MjData(source)
        state.qpos[:] = position
        state.qvel[:] = speed
        mujoco.mj_forward(source, state)
        states.append(state)
    return states


def _coupled_damping_compare(source, model, data, path, forces, check_path):
    from neuron_sim.rigid.core.passive import kernel as passive
    FORCES = passive.BINDING.writes
    states = _states(source, data)
    independent = np.stack([state.qfrc_passive for state in states])
    _forward(forces['qfrc_passive'], independent)
    ratios = {}

    def compare_stage(stage, inputs, got, expected):
        segment = stage.BINDING.segment
        testing.assert_fields(got, expected, segment, '*', np.float32)
        numpy_ref = stage.run(model, inputs)
        for field, value in got.items():
            if value.dtype.kind == 'i':
                np.testing.assert_array_equal(value, getattr(numpy_ref, field))
            else:
                result = chip_result(RULES, segment, field, value, getattr(numpy_ref, field))
                assert result.ok, result.line()
                ratios[field] = float(result.err / result.tol)

    if check_path:
        expected = {field: np.stack([getattr(state, field) for state in states]) for field in PATH}
        np.testing.assert_array_equal(source.ten_J_colind, [0, 1])
        expected['ten_J'] = expected['ten_J'][:, None, :]
        compare_stage(tendon_ref, data, {field: path[field] for field in PATH}, expected)
        rates = (path['ten_J'].astype(np.float64) @ data.qvel[..., None])[..., 0]
        compare_stage(velocity_ref, data.replace(ten_J=path['ten_J']), {'ten_velocity': path['ten_velocity']},
                      {'ten_velocity': rates})
    for row, state in enumerate(states):
        state.ten_J[:] = path['ten_J'][row, 0]
        state.ten_length[:] = path['ten_length'][row]
        state.ten_velocity[:] = path['ten_velocity'][row]
        mujoco.mj_passive(source, state)
    expected = {field: np.stack([getattr(state, field) for state in states]) for field in FORCES}
    compare_stage(passive_ref, data.replace(**path), forces, expected)
    return dict(max_chip_ratio=max(ratios.values()),
                forward_abs=float(np.max(abs(forces['qfrc_passive'] - independent))))


@pytest.fixture(scope='module')
def coupled_damping_device():
    return _coupled_damping_build()
