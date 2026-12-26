"""Two resident implicitfast launches, with independent C and same-entry witnesses.

INTEGRATE_RECORD=1 python -m pytest -q -s tests/chip/rigid/test_integrate_implicit.py"""

import fcntl
import hashlib
import json
import os
from collections import Counter
from copy import copy
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import mujoco
import mujoco as mj
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import launcher, layout, loader, plan
from neuron_sim.types import GainType, JointType
from neuron_sim.rigid.integrators.integrate_euler.static import BINDING as EULER_BINDING
from neuron_sim.rigid.integrators.integrate_implicit.static import BINDING
from tests.support.chip_probe import ENGINES, SIZES, Probe, empty_launch, resources
from tests.support.cases import muscle_implicit_reference as ref
from tests.rigid.integrators.test_deriv import affine_model
from tests.rigid.integrators.test_implicit_muscle_entry import FIELDS, SEGMENT, fields, inputs, scene, numpy_ref
from tests.chip.rigid.test_integrate_rk4 import inspect_step
from tests.chip.rigid.test_integrate_rk4 import run as trace_rk4
from tests.chip.actuation.test_transmission import launch, overwrite
from tests.support import machine
from tests.support import segment_chip_measure as cm
from tests.support import segment_chip_measure as chip_measure
from tests.support.segment_chip_measure import metrics, mjref

pytestmark = pytest.mark.chip

ROOT = Path(__file__).resolve().parents[3]
IMPLICIT_DERIVATIVE_MODEL_SWITCH_SEGMENT = BINDING.segment
SPEC = cm.segments.get(IMPLICIT_DERIVATIVE_MODEL_SWITCH_SEGMENT)
TABLE = cm.metrics.CaseTolerances(cm.metrics.Tolerances.load(), {})
COUNTS = (128, 129)
SEED = 1648
SEQUENCE = (
    ('initial', 'actuator', .1, .15),
    ('switch', 'affine', -.7, .2),
    ('return', 'actuator', .1, .15),
    ('velocity', 'actuator', -1.5, .15),
    ('activation', 'actuator', -1.5, .9),
    ('both', 'actuator', .8, .3),
    ('affine_hit', 'affine', .5, -.1),
    ('replay', 'actuator', .8, .3),
)


def prepare(source, model, name, count, speed, activation):
    rng = np.random.default_rng(SEED)
    frames = []
    for index in range(count):
        pose = rng.uniform(.35, 1.75, source.nq)
        velocity = speed * rng.uniform(.7, 1.3)
        level = activation + rng.uniform(-.05, .05)
        if name == 'actuator':
            point = ref.point(source, pose, velocity, level)
        else:
            point = ref.Point(pose, np.array([velocity]), np.array([level]), np.array([.25]))
        frame = ref.forward(source, point, np.float32, cm.mjref)
        frame.time = index / 1024 + (name == 'affine')
        frames.append(frame)
    data = loader.put_data(source, frames, model, np.float32)
    exits = [ref.c_exit(source, frame) for frame in frames]
    expected = [cm.runner.snapshot(SPEC, source, state, None) for state in exits]
    case = cm.runner.Case(SPEC, IMPLICIT_DERIVATIVE_MODEL_SWITCH_SEGMENT, name,
                          ref.ARM if name == 'actuator' else 'affine.xml', None,
                          count, SEED, 1, 1, source, source, frames, expected, {})
    derivative = numpy_ref.deriv_smooth_vel(model, data)
    reference = np.stack([state.qDeriv for state in exits])
    error = abs(derivative - reference) / (1 + abs(reference))
    assert np.max(error) <= 16 * np.finfo(np.float32).eps, np.max(error)
    return case, data, derivative, reference, float(error.max())


def velocity_residual(case, model, data, derivative, velocity):
    """Check (M - h D) v_out = (M - h D) v_in + h F without subtracting nearby velocities."""
    step = case.mjm_r.opt.timestep
    packed = data.M - step * derivative[:, model.mapD2M]
    matrix = layout.table(model)['M'].get(model, packed)
    force = data.qfrc_smooth.astype(float) + data.qfrc_constraint
    rhs = np.einsum('eij,ej->ei', matrix, data.qvel) + step * force
    residual = cm.metrics.backward_error(matrix, velocity, rhs)
    limits = TABLE.for_model(case.model).lookup('solve_m', 'solve_m_residual', 'chip')
    check = cm.metrics.check_array('solve_m_residual', residual, np.zeros_like(residual), *limits, np.float64)
    assert check.ok, check.line()
    return float(check.err / check.tol)


def compile_observer(build, compile_neff):
    def observe(kernel, folder):
        compiled, tensors = compile_neff(kernel, folder)
        binary = Path(compiled.neff_path).read_bytes()
        path, = (Path(folder) / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
        function, = json.loads(path.read_text())['functions']
        counts = Counter(op['engine'] for block in function['blocks'] for op in block['instructions'])
        assert counts.keys() <= ENGINES.keys()
        build.update(neff_sha256=hashlib.sha256(binary).hexdigest(), neff_bytes=len(binary),
                     compiled_instructions={name: counts[key] for key, name in ENGINES.items()},
                     emitted=kernel.instructions, sbuf_peak=kernel.sbuf_peak,
                     inputs=dict(zip(kernel.input_names, kernel.shapes, strict=True)))
        return compiled, tensors
    return observe


def implicit_derivative_model_switch_launch(model, data, name, builds, residents):
    from neuron_sim.runtime import conv as _conv, device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.integrators.integrate_implicit import kernel as integrate_implicit

    kernel = integrate_implicit.build(model, G=1)
    tag = f'{name}-{data.nenv}'
    hit = tag in residents
    key = (_device.__name__, IMPLICIT_DERIVATIVE_MODEL_SWITCH_SEGMENT, data.nenv, kernel.G)
    assert (key in model._tables) == hit
    assert ('actuator_velocity' in kernel.input_names) == (name == 'actuator')
    assert set(kernel.input_names) <= set(BINDING.reads)
    view = _testing.resident_view(model, data)
    digest = hashlib.sha256()
    for field in (*kernel.input_names, 'qLD', 'qLDiagInv'):
        value = _device.read_field(view._data, field)
        np.testing.assert_array_equal(value, getattr(data, field))
        digest.update(value.tobytes())
    build = builds.setdefault(tag, {})
    observer = compile_observer(build, _device._compile_neff)
    with (patch.object(_device, '_compile_neff', side_effect=observer) as compile_call,
          cm.kernel_compare.SimWatch(ROOT) as watch, cm.mjref.blocked() as calls):
        result = launcher.run_segment(model, view._data, IMPLICIT_DERIVATIVE_MODEL_SWITCH_SEGMENT, device='trn')
    record = launcher.last_run()
    assert not calls and all(check.ok for check in watch.chip_verdict())
    assert compile_call.call_count == int(not hit)
    assert result is view._data and record['executed'] == 'chip'
    resident = model._tables[key]
    assert resident.build_key == kernel.build_key
    assert model._tables[(_device.__name__, IMPLICIT_DERIVATIVE_MODEL_SWITCH_SEGMENT, 'build')] is kernel
    if hit:
        assert residents[tag] is resident
    else:
        assert all(resident is not other for other in residents.values())
        residents[tag] = resident
        build['sbuf_allocated'] = resident.sbuf_allocated
    used = kernel.sbuf_allocated
    assert used == build['sbuf_allocated'] == resident.sbuf_allocated and 0 < used <= _conv.CAPACITY
    rows = [min(128, data.nenv - start) for start in range(0, data.nenv, 128)]
    allocations = _device.last_allocations()
    assert allocations == [dict(kernel=IMPLICIT_DERIVATIVE_MODEL_SWITCH_SEGMENT, nenv=size, sbuf_allocated=used)
                           for size in rows]
    times = []
    for event, size in zip(record['launches'], rows, strict=True):
        assert (event['executed'] == 'chip' and event['kernel'] == IMPLICIT_DERIVATIVE_MODEL_SWITCH_SEGMENT
                and event['nenv'] == size)
        assert event['instructions'] == kernel.instructions and event['sbuf_peak'] == kernel.sbuf_peak
        assert event['seconds'] > 0
        times.append(event['seconds'])
    return view.read(*BINDING.writes), dict(build=tag, cache_hit=hit, input_sha256=digest.hexdigest(),
                                           rows=rows, launch_seconds=times, sbuf_allocated=used)


def implicit_derivative_model_switch_fields(state):
    return {field: getattr(state, field) for field in BINDING.writes}


def fractions(results):
    assert len(results) == len(BINDING.writes)
    assert all(item.ok and item.n for item in results), [item.line() for item in results if not item.ok]
    return {item.field.split(':')[-1]: float(item.err / item.tol) for item in results}


def reject(case, actual, wrong, field):
    results = cm.kernel_compare.kernel_vs_reference(case, actual, implicit_derivative_model_switch_fields(wrong), TABLE,
                                                    'chip')
    check, = [item for item in results if item.field == f'kernel_vs_reference:{field}']
    assert not check.ok and np.isfinite(check.err) and check.err > check.tol, check.line()
    return float(check.err / check.tol)


def measure(count):
    sources = dict(actuator=ref.model_for('actuator', np.float32, cm.mjref),
                   affine=cm.mjref.round_model_f32(affine_model(dynamic=True)))
    models = {name: loader.put_model(source).cast(np.float32) for name, source in sources.items()}
    builds, residents, runs, outputs = {}, {}, {}, {}
    previous = previous_derivative = None
    for label, name, speed, activation in SEQUENCE:
        model = models[name]
        case, data, derivative, reference, error = prepare(sources[name], model, name, count, speed, activation)
        actual, run = implicit_derivative_model_switch_launch(model, data, name, builds, residents)
        expected = implicit_derivative_model_switch_fields(
            launcher.run_segment(model, data, IMPLICIT_DERIVATIVE_MODEL_SWITCH_SEGMENT, device='reference'))
        run['chip_vs_reference'] = fractions(
            cm.kernel_compare.kernel_vs_reference(case, actual, expected, TABLE, 'chip'))
        run['chip_vs_mujoco'] = fractions(cm.runner.compare(case, actual, TABLE, 'float32', np.float32))
        run['derivative_max_scaled'] = error
        run['solve_m_residual_fraction'] = velocity_residual(case, model, data, reference, actual['qvel'])
        if label in ('velocity', 'activation', 'both'):
            for field in ('actuator_velocity', 'qvel', 'act'):
                unchanged = label == ('velocity' if field == 'act' else 'activation')
                assert np.array_equal(getattr(previous, field), getattr(data, field)) == unchanged
            with patch.object(numpy_ref, 'deriv_smooth_vel', return_value=previous_derivative):
                stale = numpy_ref.run(model, data)
            run['stale_derivative_fraction'] = reject(case, actual, stale, 'qvel')
            if label in ('activation', 'both'):
                old_act = numpy_ref.deriv_smooth_vel(model, data.replace(act=previous.act))
                with patch.object(numpy_ref, 'deriv_smooth_vel', return_value=old_act):
                    wrong = numpy_ref.run(model, data)
                run['old_activation_fraction'] = reject(case, actual, wrong, 'qvel')
        elif previous is not None:
            contaminated = data.qvel.copy()
            contaminated[:, 0] = previous.qvel[:, 0]
            wrong = numpy_ref.run(model, data.replace(qvel=contaminated))
            run['cross_model_fraction'] = reject(case, actual, wrong, 'qvel')
        if label in ('return', 'replay'):
            original = 'initial' if label == 'return' else 'both'
            assert run['input_sha256'] == runs[original]['input_sha256']
            for field in BINDING.writes:
                assert actual[field].tobytes() == outputs[original][field].tobytes()
        previous, previous_derivative = data, derivative
        runs[label], outputs[label] = run, actual
    return dict(nenv=count, builds=builds, runs=runs)


TOL = chip_measure.metrics.Tolerances.load().for_model('*')


def compare(actual, reference):
    errors = {}
    for name in FIELDS:
        floor, limit = TOL.lookup(SEGMENT, name, 'chip')
        delta = abs(actual[name].astype(float) - reference[name])
        scaled = delta / (abs(reference[name].astype(float)) + floor)
        fraction = float(scaled.max() / limit)
        assert fraction <= 1, (name, fraction)
        errors[name] = dict(max_abs=float(delta.max()), bound_fraction=fraction,
                            worst_env=int(scaled.reshape(len(delta), -1).max(axis=1).argmax()))
    return errors


def exercise(source, model, mode, count):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.integrators.integrate_implicit import kernel as integrate_implicit

    data, reference, _ = inputs(source, model, count, mode)
    expected = fields(numpy_ref.run(model, data))
    kernel = integrate_implicit.build(model)
    digest = hashlib.sha256(b''.join(getattr(data, name).tobytes() for name in kernel.input_names))
    times = []
    for repeat in range(2):
        view = _testing.resident_view(model, data)
        result = launcher.run_segment(model, view._data, SEGMENT, device='trn')
        record = launcher.last_run()
        assert result is view._data and record['executed'] == 'chip' and record['uploads'] == 0
        assert len(record['launches']) == count // 128
        for event in record['launches']:
            assert event['kernel'] == SEGMENT and event['executed'] == 'chip' and event['nenv'] == 128
            times.append(event['seconds'] * 1e6)
        actual = view.read(*FIELDS)
        if repeat == 0:
            first = actual
        for name in FIELDS:
            assert actual[name].dtype == np.float32 and actual[name].tobytes() == first[name].tobytes()
    return dict(nenv=count, input_sha256=digest.hexdigest(), identical_runs=2,
                vs_reference=compare(actual, expected), vs_mujoco=compare(actual, reference),
                launches=len(times), median_launch_us=median(times))


def implicit_muscle_entry_measure():
    from nki.compiler import driver
    from neuron_sim.rigid.integrators.integrate_implicit import kernel as integrate_implicit

    source, model = scene(np.float32)
    kernel = integrate_implicit.build(model)
    stats = dict(build_sbuf_bytes_per_partition=kernel.sbuf_peak, emitted=kernel.instructions)
    compile_neff = driver._compile_bir_to_neff

    def observe(graph, options, inputs):
        args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        compiled = compile_neff(graph, replace(options, neuronx_cc_args=args), inputs)
        stats.update(resources(Path(options.artifacts_dir)))
        return compiled

    with patch.object(driver, '_compile_bir_to_neff', observe):
        runs = {mode: exercise(source, model, mode, count) for mode, count in [('mixed', 128), ('grid', 512)]}
    assert 0 < stats['sbuf_bytes_per_partition'] <= 212984
    return dict(segment=SEGMENT, target='trn2', G=1, dtype='float32', seed=958, resources=stats, runs=runs)


REPORT = Path(__file__).resolve().parents[3] / 'docs/chip/integrate.json'
MODELS = ('pendula', 'humanoid', 'actuator', 'quadruped')
CASES = [(module, name) for module in ('integrate_euler', 'integrate_implicit', 'integrate_rk4')
         for name in (('pendula', 'humanoid', 'boxstack') if module == 'integrate_rk4' else MODELS)]
RUNS = 1000


def observe(builds):
    from neuron_sim.runtime import conv as _conv, device as _device

    compile_neff = _device._compile_neff

    def capture(kernel, folder):
        start = perf_counter()
        result = compile_neff(kernel, folder)
        elapsed = perf_counter() - start
        path, = (Path(folder) / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
        function, = json.loads(path.read_text())['functions']
        counts = Counter(ins['engine'] for block in function['blocks'] for ins in block['instructions'])
        assert counts.keys() <= ENGINES.keys() | {'ALL'}, counts
        neff = Path(result[0].neff_path).read_bytes()
        used = _conv._allocated_bytes(folder)
        assert 0 < used == kernel.sbuf_allocated <= _conv.CAPACITY
        builds[kernel.build_key] = dict(
            kernel=kernel.segment, sha256=hashlib.sha256(neff).hexdigest(), neff_bytes=len(neff),
            compile_s=elapsed, emitted=kernel.instructions, sbuf_peak=kernel.sbuf_peak,
            sbuf_estimate=kernel.sbuf_estimate, sbuf_allocated=used,
            compiled={label: counts[key] for key, label in (ENGINES | {'ALL': 'ALL'}).items()})
        return result

    return patch.object(_device, '_compile_neff', capture)


def rotation_errors(model, initial, actual, reference):
    offsets = [int(addr) + (3 if kind == JointType.FREE else 0)
               for kind, addr in zip(model.jnt_type, model.jnt_qposadr, strict=True)
               if kind in (JointType.FREE, JointType.BALL)]
    if not offsets:
        return None
    columns = np.array(offsets)[:, None] + np.arange(4)
    start = initial[:, columns].astype(float)
    start /= np.linalg.norm(start, axis=-1, keepdims=True)

    def components(position):
        quat = position[:, columns].astype(float)
        norm = np.linalg.norm(quat, axis=-1)
        assert np.all(norm > 0)
        unit = quat / norm[..., None]
        cosine = np.sum(start * unit, axis=-1)
        sine = np.linalg.norm(unit - cosine[..., None] * start, axis=-1)
        return sine, cosine, norm

    sine, cosine, norm = components(actual)
    ref_sin, ref_cos, _ = components(reference)
    return dict(joints=len(offsets), sin_abs_max=float(abs(sine - ref_sin).max()),
                cos_abs_max=float(abs(cosine - ref_cos).max()), norm_abs_max=float(abs(norm - 1).max()))


def trace(module, name, model, data, builds, host):
    from neuron_sim.runtime import conv as _conv, device as _device
    from neuron_sim.rigid.integrators.integrate_rk4 import kernel as integrate_rk4

    segment = module.BINDING.segment
    if module is integrate_rk4:
        program, storage, events = trace_rk4(model, data)
        inspect_step(program, storage, data, host)
        leaves = [(step.path, step.kernel) for step in program.steps]
        if name != 'pendula':
            for stage in range(1, 4):
                assert any(event['path'].startswith(f'stage{stage}_contact_assemble/') for event in events)
    else:
        assert launcher.run_segment(model, data, segment, device='trn') is data
        events = launcher.last_run()['launches']
        leaves = [(segment, module.build(model))]
    batches = data.nenv // 128
    assert len(events) == len(leaves) * batches
    stats, order, instructions = {}, [], Counter()
    allocations = _device.last_allocations()
    assert len(allocations) == len(events)
    for index, (path, kernel) in enumerate(leaves):
        build = builds[kernel.build_key]
        key = build['sha256']
        stats[key] = build
        instructions.update(build['compiled'])
        times = []
        for batch in range(batches):
            slot = index * batches + batch
            event = events[slot]
            assert event['executed'] == 'chip' and event['nenv'] == 128
            assert event['kernel'] == kernel.segment == allocations[slot]['kernel']
            assert event['sbuf_peak'] == build['sbuf_peak'] <= _conv.CAPACITY
            assert allocations[slot]['sbuf_allocated'] == build['sbuf_allocated'] == kernel.sbuf_allocated
            times.append(event['seconds'] * 1e6)
        order.append(dict(path=path, build=key, batch_us=times))
    return dict(builds=stats, launch_order=order, launches=len(events),
                compiled_per_batch=dict(instructions),
                sbuf_allocated=max(row['sbuf_allocated'] for row in stats.values()),
                sbuf_peak=max(row['sbuf_peak'] for row in stats.values()))


def rewind(data):
    for (field, batch), old in data.spare.items():
        data.spare[field, batch], data.tensors[field][batch] = data.tensors[field][batch], old
    for program, storage in data.workspaces.values():
        for field, value in program.commits.items():
            slot = program.slots[value]
            storage[slot], data.tensors[field] = data.tensors[field], storage[slot]


def benchmark(model, data, segment, count, baseline, runs):
    samples = []
    for _ in range(runs):
        rewind(data)
        assert launcher.run_segment(model, data, segment, device='trn') is data
        record = launcher.last_run()
        assert record['execution'] == 'chip' and record['uploads'] == 0
        events = record['launches']
        assert len(events) == count and all(event['executed'] == 'chip' for event in events)
        samples.append(sum(event['seconds'] for event in events) * 1e6)
    elapsed = median(samples)
    return dict(runs=runs, median_us=elapsed, us_per_env_step=elapsed / data.nenv,
                fixed_estimate_us=count * baseline)


def check_repeat(data, first):
    from neuron_sim.runtime import device as _device

    for field, value in first.items():
        actual = _device.read_field(data, field)
        assert actual.dtype == np.float32 and np.isfinite(actual).all(), field
        assert actual.tobytes() == value.tobytes(), field


def integrate_measure(module, name, model, case, builds, baseline):
    from neuron_sim.runtime import device as _device
    from neuron_sim.rigid.integrators.integrate_rk4 import kernel as integrate_rk4

    segment = case.seg.name
    host = loader.put_data(case.mjm_e, case.inputs, model, np.float32)
    reference_data = launcher.run_segment(model, host, segment, device='reference')
    data = _device.upload(model, host)
    result = trace(module, name, model, data, builds, host)
    actual = {field: _device.read_field(data, field) for field in module.BINDING.writes}
    second = _device.upload(model, host)
    trace(module, name, model, second, builds, host)
    check_repeat(second, actual)
    rules = cm.metrics.Tolerances.load()
    outputs = {field: getattr(reference_data, field) for field in case.seg.writes}
    pendula_rk4 = module is integrate_rk4 and name == 'pendula'
    signed = pendula_rk4 and (case.nenv, case.seed, case.group) == (128, 0, 0)
    verdict = []
    if signed:
        result['ruling'] = 'qvel vs C and the NumPy reference uses float32; all other fields use chip.'
        result['vs_c'] = {}
    errors = {}
    for field, reference in outputs.items():
        level = 'float32' if signed and field == 'qvel' else 'chip'
        floor, limit = rules.for_model(name).lookup(case.key, field, level)
        errors[field] = dict(**cm.compare(actual[field], reference, floor), floor=floor, chip_limit=limit)
        if signed:
            target = np.stack([item['dense'][field] for item in case.expected])
            result['vs_c'][field] = cm.compare(actual[field], target, floor)
            for label, values in [('C', target), ('reference', reference)]:
                verdict.append(cm.metrics.check_array(f'chip/{label}:{field}', actual[field],
                                                      values.astype(np.float64), floor, limit, np.float32))
    expected = np.stack([item['dense']['qpos'] for item in case.expected])
    if pendula_rk4 and (case.nenv, case.seed, case.group) == (1024, 0, 1):
        index = (389, 9)
        floor, limit = rules.for_model(name).lookup(case.key, 'qpos', 'chip')
        delta = float(cm.metrics.scaled(actual['qpos'], expected, floor)[index])
        result['diagnostic'] = dict(qpos_index=index, chip=float(actual['qpos'][index]),
                                    c=float(expected[index]), numpy_ref=float(outputs['qpos'][index]),
                                    initial_qvel_abs_max=float(np.abs(host.qvel[index[0]]).max()),
                                    chip_c_scaled=delta, chip_limit=limit, agrees_with_c=delta <= limit)
    runs = RUNS if name == 'humanoid' else 3
    result.update(nenv=case.nenv, group=case.group, seed=case.seed, vs_reference32=errors,
                  quaternion=rotation_errors(model, host.qpos, actual['qpos'], expected),
                  timing=benchmark(model, data, segment, result['launches'], baseline, runs))
    check_repeat(data, actual)
    if not signed:
        verdict = cm.kernel_compare.kernel_vs_reference(case, actual, outputs, rules, 'chip')
    result['chip_failures'] = [item.line() for item in verdict if not item.ok]
    corrupted = actual | {'time': actual['time'] - np.float32(2 * model.opt.timestep)}
    faulty = cm.kernel_compare.kernel_vs_reference(case, corrupted, outputs, rules, 'chip')
    assert any(not item.ok and 'time' in item.line() for item in faulty)
    return result


@pytest.fixture(scope='module')
def report():
    cm.adapters.need_chip()
    versions = machine.image()['versions']
    record = dict(target='trn2', G=1, dtype='float32', versions=versions,
                  rerecord=__doc__,
                  empty_launch_us=empty_launch(), cases={},
                  protocol='Median of sums of blocking execute times (humanoid 1000 runs per segment and size, '
                           'others 3 supplementary runs), same HBM inputs; fixed estimate = '
                           'calls x median of 1000 time copies. Order is path then batch. BIR after coloring, '
                           'repeated leaves counted, ALL separate, SBUF bytes/partition. Quaternion: absolute '
                           'half-angle sine magnitude and cosine errors vs MuJoCo increments, norm vs one.')
    yield record


@pytest.fixture(scope='module', params=CASES, ids=[f'{mod}-{name}' for mod, name in CASES], name='scene')
def integrate_scene(request, report):
    from neuron_sim.runtime import conv as _conv

    module, name = request.param
    module = ops.locate(module, 'kernel')
    segment = module.BINDING.segment
    xml = cm.mjref.model_files(name)[0]
    case = cm.runner.build_case(cm.segments.get(segment), name, xml, nenv=128, seed=0)
    model = loader.put_model(case.mjm_e)
    if name == 'actuator':
        assert np.any(model.actuator_gaintype == GainType.MUSCLE) and model.na
    declared = module.sbuf_bytes(model, 1)
    assert 0 < declared == module.build(model, 1).sbuf_peak <= _conv.CAPACITY
    row = report['cases'][f'{segment}/{name}'] = dict(xml=Path(xml).name, public_sbuf_bytes=declared, runs=[])
    builds = {}
    with observe(builds):
        yield module, model, case, row, builds


@pytest.mark.parametrize('size', [128, 1024])
def test_integrate(scene, report, size):
    from neuron_sim.rigid.integrators.integrate_rk4 import kernel as integrate_rk4

    module, model, case, row, builds = scene
    if size != case.nenv:
        case = cm.runner.build_case(case.seg, case.model, case.xml, nenv=size, seed=0, group=1)
    run = integrate_measure(module, case.model, model, case, builds, report['empty_launch_us'])
    row['runs'].append(run)
    if os.getenv('INTEGRATE_RECORD') == '1':
        REPORT.write_text(json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False) + '\n')
    if module is not integrate_rk4:
        assert row['public_sbuf_bytes'] == run['sbuf_peak']
    if size == 128:
        assert not run['chip_failures'], '\n'.join(run['chip_failures'])


IMPLICIT_BLOCK_SEED = 1242
PROFILES = {'zero': 0., 'light': .5, 'strong': 4.}
XML = """<mujoco>
  <option integrator="implicitfast" timestep="0.015625" gravity="0 0 0"/>
  <worldbody>
    <body><freejoint name="left"/>
      <inertial pos=".13 -.08 .05" mass="2" diaginertia=".24 .36 .45"/>
    </body>
    <body><freejoint name="right"/>
      <inertial pos="-.09 .16 .07" mass="3" diaginertia=".55 .42 .31"/>
    </body>
    <body><joint name="base" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
      <body><joint name="tip" type="slide" axis="1 1 0"/>
        <inertial pos="0 0 0" mass="1.5" diaginertia="1 1 1"/>
      </body>
    </body>
  </worldbody>
  <tendon><fixed name="pair"><joint joint="base" coef="1"/><joint joint="tip" coef="-2"/></fixed></tendon>
  <actuator>
    <general joint="left" gear="1 -.5 .3 .7 1 -.4" gaintype="affine" gainprm="0 0 -2"/>
    <general joint="right" gear="-.4 1 .6 1 -.7 .3" gaintype="affine" gainprm="0 0 -3"/>
    <general tendon="pair" dyntype="filter" dynprm=".0625" gaintype="affine" gainprm="0 0 -5"/>
  </actuator>
</mujoco>"""


def implicit_block_inputs(mjm, model, size, strength, seed=IMPLICIT_BLOCK_SEED, order=None):
    rng = np.random.default_rng(seed)
    sources = []
    for index in range(size):
        state = mujoco.MjData(mjm)
        state.time = index / 128
        state.qpos[:] = rng.normal(size=mjm.nq)
        mujoco.mj_normalizeQuat(mjm, state.qpos)
        state.qvel[:] = rng.uniform(-3, 3, mjm.nv)
        state.qfrc_applied[:] = rng.uniform(-8, 8, mjm.nv)
        state.ctrl[:] = strength * rng.uniform(.5, 1.5, mjm.nu)
        state.act[0] = state.ctrl[-1]
        state.ctrl[-1] *= .5
        mujoco.mj_forward(mjm, state)
        sources.append(state)
    if order is not None:
        sources = [sources[index] for index in order]
    return loader.put_data(mjm, sources, model, np.float32)


def equation(mjm, data, strength):
    """Smooth force is quadratic in velocity here, so unit central differences are exact."""
    step = mjm.opt.timestep
    mass = np.zeros((data.nenv, mjm.nv, mjm.nv))
    rows = np.repeat(np.arange(mjm.nv), mjm.M_rownnz)
    mass[:, rows, mjm.M_colind] = mass[:, mjm.M_colind, rows] = data.M
    derivative = np.empty_like(mass)
    damping = np.empty_like(mass)
    state = mujoco.MjData(mjm)
    for env in range(data.nenv):
        state.qpos[:] = data.qpos[env]
        state.ctrl[:] = data.ctrl[env]
        state.act[:] = data.act[env]
        state.qvel[:] = data.qvel[env]
        for col in range(mjm.nv):
            state.qvel[col] += 1
            mujoco.mj_forward(mjm, state)
            force = state.qfrc_smooth.copy()
            actuator = state.qfrc_actuator.copy()
            state.qvel[col] -= 2
            mujoco.mj_forward(mjm, state)
            derivative[env, :, col] = (force - state.qfrc_smooth) / 2
            damping[env, :, col] = (actuator - state.qfrc_actuator) / 2
            state.qvel[col] += 1
    matrix = mass - step * derivative
    rhs = data.qfrc_smooth.astype(float) + data.qfrc_constraint

    def exit_velocity(system):
        return data.qvel + step * np.linalg.solve(system, rhs[..., None])[..., 0]

    velocity = exit_velocity(matrix)
    position = data.qpos.astype(float)
    for pos, vel in zip(position, velocity, strict=True):
        mujoco.mj_integratePos(mjm, pos, vel, step)
    activation = data.act.astype(float) + step * data.act_dot.astype(float)
    expected = dict(qpos=position, qvel=velocity, time=data.time.astype(float) + step,
                    qacc_warmstart=data.qacc, act=activation)
    wrong = {'mass_only': exit_velocity(mass)}
    offdiag = 1 - np.eye(mjm.nv)
    for block in (slice(0, 6), slice(6, 12)):
        local = matrix[:, block, block]
        assert np.all(np.any(data.qvel[:, block] != 0, axis=1))
        assert np.all(np.any(local != local.transpose(0, 2, 1), axis=(1, 2)))
        assert np.all(np.any((mass * offdiag)[:, block, block], axis=(1, 2)))
        stale = matrix.copy()
        stale[:, block, block] = mass[:, block, block]
        wrong[f'old_free_block_{block.start}'] = exit_velocity(stale)
    if strength:
        stale = matrix.copy()
        stale[:, 12:, 12:] = mass[:, 12:, 12:]
        wrong['old_sparse_factor'] = exit_velocity(stale)
        for start, stop in ((0, 6), (6, 12), (12, 14)):
            omitted = np.zeros_like(matrix)
            omitted[:, start:stop, start:stop] = (damping * offdiag)[:, start:stop, start:stop]
            assert np.all(np.any(omitted, axis=(1, 2)))
            wrong[f'diagonal_only_{start}'] = exit_velocity(matrix + step * omitted)
    else:
        assert not damping.any()
    return expected, wrong, matrix, step * rhs


def solve_errors(matrix, delta, impulse, expected):
    terms = matrix * delta[:, None, :]
    error = abs(terms.sum(axis=2) - impulse)
    bound = 16 * np.finfo(np.float32).eps * (abs(terms).sum(axis=2) + abs(impulse) + 1)
    condition = np.linalg.cond(matrix, np.inf)
    assert np.isfinite(condition).all()
    forward = 16 * np.finfo(np.float32).eps * condition[:, None] * (abs(expected) + 1)
    ratios = dict(residual=float(np.max(error / bound)), forward=float(np.max(abs(delta - expected) / forward)))
    assert all(value <= 1 for value in ratios.values()), ratios
    return dict(max_condition=float(condition.max()), **ratios)


def check(case, actual, reference):
    tolerances = cm.metrics.Tolerances.load()
    assert tolerances.has_chip()
    checks = cm.kernel_compare.kernel_vs_reference(case, actual, reference, tolerances, 'chip')
    assert len(checks) == len(case.seg.writes) and all(item.ok for item in checks), [item.line() for item in checks]
    return {field: float(item.err) for field, item in zip(case.seg.writes, checks, strict=True)}


def validate(probe, mjm, model, data, strength, seed):
    from tests.support import kernel_contract_checks as _testing

    case = cm.runner.Case(cm.reference_segment(SEGMENT), SEGMENT, 'implicit_block', 'inline.xml', None, data.nenv,
                          seed, 0, 1, mjm, mjm, [], [], {})
    expected, wrong, matrix, impulse = equation(mjm, data, strength)
    reference = numpy_ref.run(model, data)
    batches = (data.nenv + 127) // 128
    fields = probe.kernel.writes
    for repeat in range(2):
        probe.view = _testing.resident_view(model, data)
        assert len(probe.launch()) == batches
        values = probe.view.read(*fields)
        if not repeat:
            actual = values
        else:
            for field in fields:
                np.testing.assert_array_equal(actual[field].view('uint32'), values[field].view('uint32'), err_msg=field)
    errors = check(case, actual, expected)
    if strength:
        assert np.all(actual['act'] != data.act)
    np.testing.assert_array_equal(actual['qacc_warmstart'].view('uint32'), data.qacc.view('uint32'))
    ratios = solve_errors(matrix, actual['qvel'].astype(float) - data.qvel, impulse, expected['qvel'] - data.qvel)
    reference_errors = check(case, actual, {name: getattr(reference, name) for name in fields})
    return actual, errors, ratios, reference_errors, wrong


def resident_timing(probe, size, fixed):
    batches = size // 128
    state = probe.view._data
    steps = []
    for _ in range(1000 // batches):
        for slot in state.spare:
            name, batch = slot
            state.tensors[name][batch], state.spare[slot] = state.spare[slot], state.tensors[name][batch]
        steps.append(probe.launch())
    times = [duration for step in steps for duration in step]
    launch = median(times)
    return dict(launches=len(times), launches_per_step=batches, median_launch_us=launch,
                fixed_us=fixed, fixed_fraction=fixed / launch, us_per_env_step=median(map(sum, steps)) / size), times


def implicit_block_measure(probe, mjm, model, size, profile, fixed):
    strength = PROFILES[profile]
    data = implicit_block_inputs(mjm, model, size, strength)
    actual, errors, ratios, reference_errors, wrong = validate(probe, mjm, model, data, strength, IMPLICIT_BLOCK_SEED)
    fields = probe.kernel.writes
    batches = size // 128
    floor, tol = cm.metrics.Tolerances.load().lookup(SEGMENT, 'qvel', 'chip')
    rejected = {}
    for name, velocity in wrong.items():
        result = cm.metrics.check_array('qvel', actual['qvel'], velocity, floor, tol, np.float32)
        assert not result.ok and np.isfinite(result.err), name
        rejected[name] = float(result.err)
    shared = ('qpos', 'qvel', 'act', 'time')
    assert set(probe.view._data.spare) == {(name, batch) for name in shared for batch in range(batches)}
    timing, times = resident_timing(probe, size, fixed)
    assert len(times) == 1000 and min(times) > 0 and np.isfinite(times).all()
    for field, value in probe.view.read(*fields).items():
        np.testing.assert_array_equal(actual[field].view('uint32'), value.view('uint32'), err_msg=field)
    digest = hashlib.sha256(b''.join(getattr(data, name).tobytes() for name in probe.kernel.reads)).hexdigest()
    output = hashlib.sha256(b''.join(actual[name].tobytes() for name in fields)).hexdigest()
    return dict(nenv=size, strength=strength, input_sha256=digest, equation_error=errors,
                reference_error=reference_errors, solve=ratios, output_sha256=output, bitwise_identical=True,
                rejected_qvel_error=rejected, **timing)


def setup_probe():
    from neuron_sim.rigid.integrators.integrate_implicit import kernel as integrate_implicit

    cm.adapters.need_chip()
    mjm = mujoco.MjModel.from_xml_string(XML)
    model = loader.put_model(mjm).cast(np.float32)
    return Probe(integrate_implicit.build(model)), mjm, model, empty_launch()


@pytest.fixture(scope='module')
def hardware():
    return setup_probe()


@pytest.mark.parametrize('size', [1, 7, 129])
def test_partial_batch_order(hardware, size):
    probe, mjm, model, _ = hardware
    seed = IMPLICIT_BLOCK_SEED + size
    strength = PROFILES['strong']
    full = implicit_block_inputs(mjm, model, 129, strength, seed)
    baseline, *_ = validate(probe, mjm, model, full, strength, seed)
    order = np.r_[128, np.random.default_rng(seed).permutation(128)][:size]
    subset = implicit_block_inputs(mjm, model, 129, strength, seed, order)
    reordered, *_ = validate(probe, mjm, model, subset, strength, seed)
    for field, values in baseline.items():
        np.testing.assert_array_equal(values[order].view('uint32'), reordered[field].view('uint32'), err_msg=field)


def build_report():
    probe, mjm, model, fixed = setup_probe()
    runs = {}
    for size in SIZES:
        for profile in PROFILES:
            key = f'{profile}_{size}'
            runs[key] = implicit_block_measure(probe, mjm, model, size, profile, fixed)
    versions = machine.image()['versions']
    return dict(segment=SEGMENT, target='trn2', G=1, seed=IMPLICIT_BLOCK_SEED, xml=XML, kernel=probe.stats, runs=runs,
                reads=probe.kernel.reads, writes=probe.kernel.writes,
                input_names=probe.kernel.input_names, output_names=probe.kernel.output_names,
                versions={name: versions[name] for name in ('nki', 'neuronx-cc', 'nrtpy', 'mujoco', 'numpy')},
                reproduce='tests.chip.rigid.test_integrate_implicit.build_report',
                hashes='C-order float32 bytes concatenated in BINDING.reads / writes order',
                baseline=dict(operation='time <- time', nenv=128, launches=1000, median_us=fixed),
                timing='Blocking execute only; restore resident input buffers before each replay after warmup.',
                resources='Post-coloring BIR; union of allocated non-reserved SB intervals per partition.',
                error='Signed chip rule, maximum relative error; rejected alternatives must fail qvel.')


MUSCLE_IMPLICIT_SEGMENT = BINDING.segment
WRITES = BINDING.writes
STATE = ('qpos', 'qvel', 'act', 'time')
DYNAMICS = ('M', 'qacc', 'act_dot', 'qfrc_actuator', 'qfrc_smooth', 'qfrc_constraint')
MUSCLE_IMPLICIT_MODELS = ('slides', 'actuator')
SPEEDS = (-1.25, -.2, .2, .75)
ACTIVATIONS = (0., .25, .65, 1.)


def initial_frames(source, name):
    frames = []
    for pose in np.linspace(*ref.poses(name)[:2], 8):
        for speed in SPEEDS:
            for activation in ACTIVATIONS:
                point = ref.point(source, pose, speed, activation)
                point.act.fill(activation)
                frames.append(ref.forward(source, point, np.float32, mjref))
    return frames


def stack(frames, names):
    return {name: np.stack([getattr(frame, name) for frame in frames]) for name in names}


def check_pairs(frames, matrices):
    def grid(values):
        return values.reshape(-1, len(SPEEDS), len(ACTIVATIONS), values.shape[-1])

    state = stack(frames, ('qpos', 'qvel', 'ctrl', 'act', 'actuator_velocity'))
    for key in ('qpos', 'ctrl'):
        values = grid(state[key])
        assert np.all(values == values[:, :1, :1])
    act = grid(state['act'])
    assert np.all(act == act[:, :1]) and np.all(np.diff(act, axis=2) > 0)
    for key in ('qvel', 'actuator_velocity'):
        velocity = grid(state[key])
        assert np.all(velocity == velocity[:, :, :1])
        assert np.all(velocity[:, 1] == -velocity[:, 2]) and np.any(velocity[:, 1] != 0)
    strength = grid(matrices.reshape(len(frames), -1))
    assert not strength[:, :, 0].any()
    assert np.all(np.diff(np.linalg.norm(strength[:, 1:3], axis=-1), axis=2) > 0)
    assert np.all(np.any(strength[:, 1, -1] != strength[:, 2, -1], axis=-1))


def muscle_implicit_compare(table, segment, actual, expected, steps=None):
    level = 'kernel' if segment == 'step' else 'chip'
    errors = {}
    for field, want in expected.items():
        floor, limit = table.lookup(segment, field, level, steps=steps)
        got = actual[field]
        result = metrics.check_array(field, got, want, floor, limit, np.float32)
        assert result.ok, (segment, steps, result.line())
        errors[field] = dict(max_abs=float(np.max(abs(got.astype(float) - want))),
                             bound_fraction=result.err / limit, worst_env=int(result.worst[0]))
    return errors


def discrete(source, frames, actual, table, steps):
    matrices = np.stack([ref.muscle_matrix(source, frame) for frame in frames])
    if steps == 1:
        check_pairs(frames, matrices)
    active = np.any(matrices != 0, axis=(1, 2))

    def solve(derivatives):
        rows = [ref.reconstruct(source, frame, matrix, np.float32)
                for frame, matrix in zip(frames, derivatives, strict=True)]
        return {key: np.stack([row[key] for row in rows]) for key in ('qvel', 'qpos')}

    correct = solve(matrices)
    errors = muscle_implicit_compare(table, MUSCLE_IMPLICIT_SEGMENT, actual, correct)
    omitted = solve(np.zeros_like(matrices))['qvel']
    floor, limit = table.lookup(MUSCLE_IMPLICIT_SEGMENT, 'qvel', 'chip')
    wrong = metrics.check_array('qvel', actual['qvel'], omitted, floor, limit, np.float32)
    assert not wrong.ok and np.isfinite(wrong.err)
    rejected = np.asarray(wrong.per_env) > limit
    np.testing.assert_array_equal(rejected, active)
    velocity = stack(frames, ('actuator_velocity',))['actuator_velocity'][:, 0]
    return dict(equation=errors, nonzero=int(active.sum()), zero=int((~active).sum()),
                omitted_fraction=wrong.err / limit, rejected=int(rejected.sum()),
                shortening=int((rejected & (velocity < 0)).sum()), lengthening=int((rejected & (velocity > 0)).sum()))


def trajectory(name, stats):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.integrators.integrate_implicit import kernel as integrate_implicit

    source = ref.model_for(name, np.float32, mjref)
    model = loader.put_model(source).cast(np.float32)
    kernel = integrate_implicit.build(model)
    stats.update(emitted=kernel.instructions, build_sbuf_bytes_per_partition=kernel.sbuf_peak)
    table = metrics.Tolerances.load().for_model(name)
    frames = initial_frames(source, name)
    independent = [copy(frame) for frame in frames]
    history = []
    for steps in (1, 2):
        for frame in independent:
            mj.mj_step(source, frame)
        data = loader.put_data(source, frames, model, np.float32)
        if steps == 1:
            view = _testing.resident_view(model, data)
        else:
            for field in kernel.input_names:
                if field not in WRITES:
                    _device.write(view._data, field, np.arange(len(frames)), getattr(data, field), view._recorder)
        entry = view.read(*kernel.input_names)
        for field, values in entry.items():
            np.testing.assert_array_equal(values, getattr(data, field))
        forward = muscle_implicit_compare(table, 'forward', entry, stack(independent, DYNAMICS))
        replay = stack([ref.c_exit(source, frame) for frame in frames], WRITES)
        expected = numpy_ref.run(model, data)
        result = launcher.run_segment(model, view._data, MUSCLE_IMPLICIT_SEGMENT, device='trn')
        record = launcher.last_run()
        assert result is view._data and record['executed'] == 'chip' and record['uploads'] == 0
        event, = record['launches']
        assert (event['kernel'] == MUSCLE_IMPLICIT_SEGMENT and event['executed'] == 'chip'
                and event['nenv'] == len(frames))
        actual = view.read(*WRITES)
        history.append(dict(steps=steps, executed=event['executed'], launch_us=event['seconds'] * 1e6,
                            step=muscle_implicit_compare(table, 'step', actual, stack(independent, STATE), steps),
                            forward=forward,
                            replay=muscle_implicit_compare(table, MUSCLE_IMPLICIT_SEGMENT, actual, replay),
                            numpy_ref=muscle_implicit_compare(table, MUSCLE_IMPLICIT_SEGMENT, actual,
                                                              {key: getattr(expected, key) for key in WRITES}),
                            **discrete(source, frames, actual, table, steps)))
        if steps == 1:
            for index, frame in enumerate(frames):
                for key in WRITES:
                    if key == 'time':
                        frame.time = float(actual[key][index])
                    else:
                        getattr(frame, key)[:] = actual[key][index]
                mj.mj_forward(source, frame)
                mjref.round_data_f32(frame)
    return dict(model=name, nenv=len(frames), nv=model.nv, nu=model.nu, timestep=source.opt.timestep,
                speeds=SPEEDS, activations=ACTIVATIONS, poses=8, seed=1431,
                resources=stats, history=history)


def muscle_implicit_measure(name):
    from nki.compiler import driver

    stats = {}
    compile_neff = driver._compile_bir_to_neff

    def observe(graph, options, inputs):
        args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        start = perf_counter()
        compiled = compile_neff(graph, replace(options, neuronx_cc_args=args), inputs)
        stats['compile_seconds'] = perf_counter() - start
        stats.update(resources(Path(options.artifacts_dir)))
        return compiled

    with patch.object(driver, '_compile_bir_to_neff', observe):
        run = trajectory(name, stats)
    assert 0 < stats['sbuf_bytes_per_partition'] <= 212984
    return dict(segment=MUSCLE_IMPLICIT_SEGMENT, target='trn2', G=1, dtype='float32', step_level='kernel', **run)


@pytest.fixture(scope='module', params=MUSCLE_IMPLICIT_MODELS)
def muscle_implicit_measured(request):
    return muscle_implicit_measure(request.param)


def test_paired_response(muscle_implicit_measured):
    first, second = muscle_implicit_measured['history']
    assert first['zero'] and first['nonzero'] and second['nonzero']
    assert first['shortening'] and first['lengthening']


@pytest.mark.parametrize('steps', [1, 2])
def test_chip_step(muscle_implicit_measured, steps):
    row = muscle_implicit_measured['history'][steps - 1]
    assert row['steps'] == steps and row['executed'] == 'chip'
    assert row['rejected'] and row['omitted_fraction'] > 1
    assert set(row['replay']) == set(WRITES) and set(row['step']) == set(STATE)


RULES = metrics.Tolerances.load().for_model('*')
MUSCLE_SHARED_DOF_SEGMENT = BINDING.segment
TRANSMITTED = ('actuator_length', 'actuator_moment', 'actuator_velocity')
FORWARD = ('qfrc_actuator', 'act_dot')
ACT = {'a': (.75, 0.), 'b': (0., .625), 'both': (.75, .625), 'change_a': (.25, .625), 'change_b': (.75, .25)}
ORDER = ('ab:both', 'ba:b', 'ab:a', 'ba:both', 'ab:change_a', 'ba:change_b', 'ab:b', 'ba:a', 'ab:both', 'ba:both')
MUSCLE_SHARED_DOF_XML = '''<mujoco>
  <option integrator="implicitfast" timestep=".0078125"/>
  <worldbody><body>
    <joint name="shared" type="slide" axis="1 0 0" damping="1"/>
    <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
    <body><joint name="other" type="slide" axis="0 1 0" damping=".5"/>
      <inertial pos="0 0 0" mass=".75" diaginertia="1 1 1"/>
    </body>
  </body></worldbody>
  <tendon>
    <fixed name="a"><joint joint="shared" coef="1.25"/></fixed>
    <fixed name="b"><joint joint="shared" coef=".75"/><joint joint="other" coef="-1"/></fixed>
  </tendon>
  <actuator>{}</actuator>
</mujoco>'''
MUSCLE = '''<muscle name="{name}" tendon="{name}" lengthrange="-.25 .25" range=".75 1.25"
  force="{force}" vmax="{vmax}" fvmax="1.5" ctrllimited="true" ctrlrange="0 1"/>'''


def muscle_shared_dof_scene(order):
    params = {'a': (48, 1), 'b': (64, 1.25)}
    xml = MUSCLE_SHARED_DOF_XML.format(''.join(MUSCLE.format(name=name, force=params[name][0], vmax=params[name][1])
                                               for name in order))
    source = mjref.round_model_f32(mj.MjModel.from_xml_string(xml))
    assert source.nC == 3 and source.nu == source.na == source.nv == 2
    return source, loader.put_model(source).cast(np.float32), hashlib.sha256(xml.encode()).hexdigest()


def frames(source, case):
    addresses = [source.actuator(name).id for name in 'ab']
    act, ctrl = np.empty(2), np.empty(2)
    act[source.actuator_actadr[addresses]] = ACT[case]
    ctrl[addresses] = (.5, .375)
    for index in range(7):
        pose = np.array([index - 3, 2 - index]) / 64
        speed = np.array([index + 2, 2 * index + 5]) / 32
        point = ref.Point(pose, speed, act, ctrl, .125)
        yield ref.forward(source, point, np.float32, mjref)


def muscle_shared_dof_stack(states, names):
    return {name: np.stack([getattr(state, name) for state in states]) for name in names}


def ratio(segment, field, value, expected, level, *, reject=False):
    floor, limit = RULES.lookup(segment, field, level)
    result = metrics.check_array(field, value, expected, floor, limit, 'float32')
    assert result.n and np.isfinite(result.err), result.line()
    return float((min(result.per_env) if reject else result.err) / limit)


def muscle_shared_dof_check(segment, actual, expected):
    ratios = {name: max(ratio(segment, name, actual[name], target, level) for level in ('float32', 'chip'))
              for name, target in expected.items()}
    assert max(ratios.values()) <= 1, (segment, ratios)
    return ratios


def witness(source, states, expected, case):
    matrices = np.stack([ref.perturbed_matrix(source, state, 2**-12) for state in states])
    parts = {}
    for name in 'ab':
        mask = np.arange(2) == source.actuator_actadr[source.actuator(name).id]
        parts[name] = np.stack([ref.muscle_matrix(source, state, state.act * mask) for state in states])
    np.testing.assert_allclose(matrices, parts['a'] + parts['b'], atol=16 * np.finfo(np.float32).eps, rtol=0)
    cross = matrices[:, 0, 1]
    assert np.all(cross == 0) if case == 'a' else np.all(cross > 0)
    faults = {f'omit_{name}': matrices - part for name, part in parts.items() if np.any(part)}
    if case != 'a':
        faults['diagonal'] = matrices * np.eye(2)
    rejected = {}
    for kind, derivative in {'full': matrices, **faults}.items():
        outputs = [ref.reconstruct(source, state, matrix, np.float32)
                   for state, matrix in zip(states, derivative, strict=True)]
        values = {name: np.stack([row[name] for row in outputs]) for name in ('qvel', 'qpos')}
        if kind == 'full':
            muscle_shared_dof_check(MUSCLE_SHARED_DOF_SEGMENT, values, {name: expected[name] for name in values})
        else:
            margin = min(ratio(MUSCLE_SHARED_DOF_SEGMENT, name, value, expected[name], level, reject=True)
                         for name, value in values.items() for level in ('float32', 'chip'))
            assert margin > 1, (case, kind, margin)
            rejected[kind] = margin
    return dict(min_cross=float(cross.min()), rejected=rejected)


def muscle_shared_dof_run(source, model, case, view):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.actuation.core.actuation import kernel as actuation
    from neuron_sim.rigid.integrators.integrate_implicit import kernel as integrate_implicit
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from neuron_sim.actuation.core.transmission import kernel as transmission
    from neuron_sim.rigid.core.velocity import kernel as velocity

    PATH = (tendon, transmission, velocity)
    states = list(frames(source, case))
    data = loader.put_data(source, states, model, np.float32)
    inputs = integrate_implicit.build(model).input_names
    digest = hashlib.sha256(b''.join(getattr(data, name).tobytes() for name in inputs)).hexdigest()
    if view is None:
        view = _testing.resident_view(model, data)
    else:
        for name in inputs:
            overwrite(view, name, getattr(data, name))
    for name in TRANSMITTED:
        overwrite(view, name, np.full_like(getattr(data, name), -99))
    events = launch(model, view, PATH)
    entry = view.read(*inputs)
    for name in inputs:
        np.testing.assert_array_equal(entry[name], getattr(data, name), err_msg=name)
    events += launch(model, view, (integrate_implicit,))
    actual = view.read(*FIELDS)
    exits = [ref.c_exit(source, state) for state in states]
    expected = muscle_shared_dof_stack(exits, FIELDS)
    ratios = muscle_shared_dof_check(MUSCLE_SHARED_DOF_SEGMENT, actual, expected)
    record = witness(source, states, expected, case)
    events += launch(model, view, (*PATH, actuation))
    for state in exits:
        mj.mj_forward(source, state)
    chained = muscle_shared_dof_check('forward', view.read(*FORWARD), muscle_shared_dof_stack(exits, FORWARD))
    times = [event['seconds'][0] for event in events]
    assert min(times) > 0
    sample = {name: actual[name][0].tolist() for name in ('qpos', 'qvel')}
    return view, actual, dict(input_sha256=digest, ratios=ratios, forward=chained, env0=sample, **record,
                              launch_us=[round(seconds * 1e6, 3) for seconds in times])


def muscle_shared_dof_measure():
    from neuron_sim.actuation.core.actuation import kernel as actuation
    from neuron_sim.rigid.integrators.integrate_implicit import kernel as integrate_implicit
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from neuron_sim.actuation.core.transmission import kernel as transmission
    from neuron_sim.rigid.core.velocity import kernel as velocity

    PATH = (tendon, transmission, velocity)
    scenes = {order: muscle_shared_dof_scene(order) for order in ('ab', 'ba')}
    views, results, records = {}, {}, []
    for label in ORDER:
        order, case = label.split(':')
        source, model, _ = scenes[order]
        views[order], actual, record = muscle_shared_dof_run(source, model, case, views.get(order))
        if label in results:
            for name in FIELDS:
                assert actual[name].tobytes() == results[label][name].tobytes()
        results[label] = actual
        records.append(dict(label=label, **record))
    for case in ('a', 'b', 'both'):
        canonical = dict(results['ab:' + case])
        canonical['act'] = canonical['act'][:, ::-1]
        muscle_shared_dof_check(MUSCLE_SHARED_DOF_SEGMENT, results['ba:' + case], canonical)
    for label, output in results.items():
        order, case = label.split(':')
        if case == 'both':
            continue
        both = results[order + ':both']
        for name in ('qpos', 'qvel'):
            for dof in range(2):
                separation = ratio(MUSCLE_SHARED_DOF_SEGMENT, name, output[name][:, dof], both[name][:, dof], 'chip',
                                   reject=True)
                assert separation > 1, (label, name, dof, separation)
    stages = (*PATH, integrate_implicit, *PATH, actuation)
    kernel = integrate_implicit.build(scenes['ab'][1])
    return dict(target='trn2', device='trn', executed='chip', nenv=7, dtype='float32',
                build_instructions=kernel.instructions, build_sbuf_bytes_per_partition=kernel.sbuf_peak,
                xml_sha256={order: value[2] for order, value in scenes.items()},
                launches=[stage.BINDING.segment for stage in stages], runs=records)


MODES = ('muscle', 'affine', 'both')
STEPS, COUNT = 8, 129


def muscle_affine_scene(runner, mode):
    bias = 0 if mode == 'muscle' else -8
    drive = f'<general joint="second" gear="-1.5" gainprm="0" biastype="affine" biasprm="0 0 {bias}"/>'
    source = mj.MjModel.from_xml_string(ref.SLIDES.replace('</actuator>', drive + '</actuator>'))
    source.opt.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    source = runner.mjref.round_model_f32(source)
    rng = np.random.default_rng(1956)
    frames = []
    for index in range(COUNT):
        frame = mj.MjData(source)
        frame.qpos[:] = rng.uniform(-.06, .06, 2).astype(np.float32)
        frame.qvel[:] = rng.uniform(-.35, .35, 2).astype(np.float32) if index else 0
        frame.act[:] = 0 if mode == 'affine' else index / (COUNT - 1)
        frames.append(frame)
    return source, loader.put_model(source).cast(np.float32), frames


def system(source, data):
    muscle, affine = source.actuator_outadr
    params = source.actuator_gainprm[0]
    limits = source.actuator_lengthrange[muscle]
    scale = np.ptp(limits) * params[6] / (params[1] - params[0])
    speed = data.actuator_velocity[:, muscle] / scale
    slope = 2 * np.maximum(0, np.minimum(1 + speed, 1 - speed / (params[8] - 1))) / scale
    gain = np.array([mj.mju_muscleGain(length, 0., limits, source.actuator_acc0[muscle], params[:9])
                     for length in data.actuator_length[:, muscle]])
    weight = gain * slope * data.act[:, source.actuator_actadr[0]]

    def outer(output):
        moment = data.actuator_moment[:, output].astype(float)
        return moment[:, :, None] * moment[:, None, :]

    parts = dict(muscle=weight[:, None, None] * outer(muscle),
                 affine=source.actuator_biasprm[1, 2] * outer(affine))
    inertia = np.zeros((data.nenv, source.nv, source.nv))
    rows = np.repeat(np.arange(source.nv), source.M_rownnz)
    inertia[:, rows, source.M_colind] = data.M
    inertia[:, source.M_colind, rows] = data.M
    step = source.opt.timestep
    matrix = inertia + step * (np.diag(source.dof_damping) - parts['muscle'] - parts['affine'])
    rhs = (matrix * data.qvel[:, None, :]).sum(axis=2) + step * (
        data.qfrc_smooth.astype(float) + data.qfrc_constraint)
    return parts, matrix, rhs


def muscle_affine_compare(runner, table, source, states, got, segment=SEGMENT):
    spec = runner.seglib.get(segment)
    expected = [runner.snapshot(spec, source, frame, None) for frame in states]
    case = runner.Case(spec, segment, 'slides', 'slides.xml', None, len(states), 1956, 0, 1,
                       source, source, [], expected, {})
    results = runner.compare(case, got, table, 'chip', np.float32)
    assert set(spec.writes) <= {result.field for result in results}
    failures = [result.line() for result in results if not result.ok]
    assert not failures, '\n'.join(failures)
    return {result.field: float(result.err / result.tol) for result in results if result.n and result.tol}


def muscle_affine_launch(model, data, times):
    from tests.support import kernel_contract_checks as _testing

    view = _testing.resident_view(model, data)
    assert launcher.run_segment(model, view._data, SEGMENT, device='trn') is view._data
    record = launcher.last_run()
    assert record['executed'] == 'chip' and record['uploads'] == 0
    assert [event['nenv'] for event in record['launches']] == [128, 1]
    for event in record['launches']:
        assert event['kernel'] == SEGMENT and event['executed'] == 'chip'
        times.append(event['seconds'] * 1e6)
    return view.read(*FIELDS)


def rollout(runner, mode):
    from neuron_sim.rigid.integrators.integrate_implicit import kernel as integrate_implicit

    source, model, frames = muscle_affine_scene(runner, mode)
    independent = [copy(frame) for frame in frames]
    kernel = integrate_implicit.build(model)
    table = runner.metrics.CaseTolerances(runner.metrics.Tolerances.load(), {})
    rules = table.for_model('slides')
    step = source.opt.timestep
    times, peaks, omissions = [], {}, {}
    digest = hashlib.sha256()

    def record(group, errors):
        values = peaks.setdefault(group, {})
        for name, value in errors.items():
            values[name] = max(values.get(name, 0.), value)

    for turn in range(STEPS):
        for index, (frame, other) in enumerate(zip(frames, independent, strict=True)):
            control = 0 if mode == 'affine' else (.25 if (turn + index) % 3 else .875)
            frame.ctrl[0] = other.ctrl[0] = control
            mj.mj_forward(source, frame)
            for name in kernel.input_names:
                value = getattr(frame, name)
                if name != 'time':
                    value[:] = value.astype(np.float32)
            mj.mj_step(source, other)
        data = loader.put_data(source, frames, model, np.float32)
        actual = muscle_affine_launch(model, data, times)
        replay = [ref.c_exit(source, frame) for frame in frames]
        record('replay', muscle_affine_compare(runner, table, source, replay, actual))
        record('trajectory', muscle_affine_compare(runner, table, source, independent, actual))
        parts, matrix, rhs = system(source, data)
        velocity = np.linalg.solve(matrix, rhs[..., None])[..., 0]
        floor, tol = rules.lookup(SEGMENT, 'qvel', 'chip')
        result = runner.metrics.check_array('qvel', actual['qvel'], velocity, floor, tol, np.float32)
        assert result.ok, result.line()
        record('solve', {'qvel': float(result.err / tol)})
        residual = runner.metrics.backward_error(matrix, actual['qvel'], rhs)
        scale, limit = rules.lookup('solve_m', 'solve_m_residual', 'chip')
        check = runner.metrics.check_array('solve_m_residual', residual, np.zeros_like(residual),
                                           scale, limit, np.float64)
        assert check.ok, check.line()
        record('solve', {'residual': float(check.err / limit)})
        for name, part in parts.items():
            assert bool(np.any(part)) == (mode in (name, 'both'))
            if mode == 'both':
                wrong = matrix + step * part
                force = data.qfrc_smooth.astype(float) + data.qfrc_constraint
                bad = data.qvel + step * np.linalg.solve(wrong, force[..., None])[..., 0]
                error = runner.metrics.scaled(bad, actual['qvel'], floor).max() / tol
                rejected = runner.metrics.check_array('qvel', bad.astype(np.float32), velocity, floor, tol, np.float32)
                assert np.isfinite(rejected.err) and not rejected.ok and rejected.err > tol
                omissions[name] = max(omissions.get(name, 0.), float(error))
        for name in FIELDS:
            digest.update(actual[name].tobytes())
        for index, (frame, other) in enumerate(zip(frames, independent, strict=True)):
            for name in FIELDS:
                setattr(frame, name, actual[name][index])
            mj.mj_forward(source, frame)
            mj.mj_forward(source, other)
        forward = loader.get_data(model, loader.put_data(source, frames, model, np.float32))
        record('forward', muscle_affine_compare(runner, table, source, independent, forward, 'forward'))
    return dict(mode=mode, launches=len(times), median_launch_us=median(times), output_sha256=digest.hexdigest(),
                max_bound_fraction=peaks, omitted_qvel_fraction=omissions, emitted=kernel.instructions,
                sbuf_bytes_per_partition=kernel.sbuf_peak)


def measure_mode(runner, mode):
    from nki.compiler import driver

    stats = {}
    compile_neff = driver._compile_bir_to_neff

    def observe(graph, options, inputs):
        args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        compiled = compile_neff(graph, replace(options, neuronx_cc_args=args), inputs)
        stats.update(resources(Path(options.artifacts_dir)))
        return compiled

    with patch.object(driver, '_compile_bir_to_neff', observe):
        run = rollout(runner, mode)
    assert 0 < stats['sbuf_bytes_per_partition'] <= 212984
    stats.pop('neff_bytes')
    return dict(run, compiled=stats)


def muscle_affine_measure():
    with pytest.MonkeyPatch.context():
        from tests.support.mujoco_reference import runner

        return dict(segment=SEGMENT, target='trn2', dtype='float32', seed=1956, steps=STEPS, nenv=COUNT,
                    runs={mode: measure_mode(runner, mode) for mode in MODES})


@pytest.fixture(scope='module')
def muscle_affine_measured(request, tmp_path_factory):
    if not hasattr(request.config, 'workerinput'):
        return muscle_affine_measure()
    folder = tmp_path_factory.getbasetemp().parent
    result = folder / 'muscle_affine-current.json'
    with (folder / 'muscle_affine.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not result.exists():
            result.write_text(json.dumps(muscle_affine_measure(), allow_nan=False))
        return json.loads(result.read_text())


@pytest.mark.parametrize('mode', MODES)
def test_chip_replay(muscle_affine_measured, mode):
    run = muscle_affine_measured['runs'][mode]
    assert run['launches'] == 2 * STEPS
    assert set(run['max_bound_fraction']['replay']) == set(FIELDS)
    assert max(run['max_bound_fraction']['replay'].values()) <= 1
    assert max(run['max_bound_fraction']['solve'].values()) <= 1


@pytest.mark.parametrize('mode', MODES)
def test_independent_trajectory(muscle_affine_measured, mode):
    peaks = muscle_affine_measured['runs'][mode]['max_bound_fraction']
    assert set(peaks['trajectory']) == set(FIELDS)
    assert {'qacc', 'act_dot', 'qfrc_actuator'} <= peaks['forward'].keys()
    assert max(peaks['trajectory'].values()) <= 1 and max(peaks['forward'].values()) <= 1


@pytest.mark.parametrize('omitted', ['muscle', 'affine'])
def test_omission_rejected(muscle_affine_measured, omitted):
    assert muscle_affine_measured['runs']['both']['omitted_qvel_fraction'][omitted] > 1


INTEGRATOR_SWITCH_XML = """<mujoco>
  <option gravity="0 0 0" integrator="{integrator}" timestep="{dt}"/>
  <worldbody><body>
    <joint name="rail" type="slide" axis="1 0 0" damping="2" stiffness="3"/>
    <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
  </body></worldbody>
  <actuator>
    <general joint="rail" gaintype="affine" gainprm="2 0 -36" ctrlrange="0 1"/>
    <general joint="rail" dyntype="filter" dynprm=".0625" actrange="0 1"
             gaintype="affine" gainprm="8 0 -12"/>
  </actuator>
</mujoco>"""
METHODS = {'E': ('Euler', 'integrate_euler', mj.mj_Euler), 'I': ('implicitfast', 'integrate_implicit', mj.mj_implicit)}
INTEGRATOR_SWITCH_STATE = EULER_BINDING.writes
INTEGRATOR_SWITCH_SIZES = (1, 7, 129)
PATHS = ('EEEE', 'IIII', 'EIEI', 'IEIE')
TIMESTEPS = (1 / 128, 1 / 64)
INTEGRATOR_SWITCH_TABLE = metrics.Tolerances.load().for_model('integrator_switch')


def build(method, dt):
    name, module, _ = METHODS[method]
    module = ops.locate(module, 'kernel')
    source = mj.MjModel.from_xml_string(INTEGRATOR_SWITCH_XML.format(integrator=name, dt=dt))
    model = loader.put_model(source).cast(np.float32)
    kernel = module.build(model, G=1)
    step, = [step for step in plan.build_plan(model).steps if step.stage == 'integrate']
    assert step.name == module.BINDING.segment == kernel.segment and kernel.output_names == INTEGRATOR_SWITCH_STATE
    return source, model, kernel


def initial(source, index):
    frame = mj.MjData(source)
    frame.qpos[0] = (index % 11 - 5) / 16
    frame.qvel[0] = (index % 13 - 6) / 8
    frame.act[0] = (index % 9) / 8
    frame.time = index / 256
    frame.qacc_warmstart[0] = 4 - index / 32
    return frame


def drive(frame, index, step):
    frame.ctrl[:] = ((.125, .875, .625, .25)[step] + (index % 5) / 16,
                     (1.5, -.5, .75, .125)[step] - (index % 7) / 16)
    frame.qfrc_applied[0] = (5, -7, 3, -2)[step] + index / 64


def integrator_switch_compare(segment, field, actual, expected, steps=None):
    row, key, level = segment, field, 'chip'
    if steps is not None:
        if field == 'qacc_warmstart':
            row, key = 'forward', 'qacc'
        else:
            row, level = 'step', 'kernel'
    floor, limit = INTEGRATOR_SWITCH_TABLE.lookup(row, key, level, steps=steps)
    result = metrics.check_array(key, actual, expected, floor, limit, np.float32)
    assert np.isfinite(result.err), result.line()
    return result, float(result.err / limit)


def score(segment, actual, frames, steps=None):
    ratios = {}
    for field in INTEGRATOR_SWITCH_STATE:
        expected = np.stack([getattr(frame, field) for frame in frames])
        result, ratios[field] = integrator_switch_compare(segment, field, actual[field], expected, steps)
        if steps is None:
            assert result.ok, (segment, field, result.line())
    return ratios


def snapshot(fields):
    digest = hashlib.sha256()
    sample = {}
    for name, values in fields.items():
        digest.update(name.encode())
        digest.update(values.tobytes())
        sample[name] = values[0].tolist()
    state = {name: fields[name].reshape(-1).tolist() for name in INTEGRATOR_SWITCH_STATE}
    return dict(env0=sample, state=state, all_env_sha256=digest.hexdigest())


def integrator_switch_launch(view, model, kernel):
    from neuron_sim.runtime import conv as _conv, device as _device

    result = launcher.run_segment(model, view._data, kernel.segment, device='trn')
    log = launcher.last_run()
    assert result is view._data and log['executed'] == 'chip' and not log['uploads']
    batches = [min(128, result.nenv - start) for start in range(0, result.nenv, 128)]
    assert [event['nenv'] for event in log['launches']] == batches
    for event in log['launches']:
        assert event['kernel'] == kernel.segment and event['executed'] == 'chip'
    assert 0 < kernel.sbuf_allocated <= _conv.CAPACITY
    for allocation, count in zip(_device.last_allocations(), batches, strict=True):
        assert allocation == dict(kernel=kernel.segment, nenv=count, sbuf_allocated=kernel.sbuf_allocated)
    return view.read(*INTEGRATOR_SWITCH_STATE), [event['seconds'] * 1e6 for event in log['launches']]


def reject_faults(builds, model, kernel, data, old_ctrl, actual, replay):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    rejected = {}
    for fault, field in [('double_activation', 'act'), ('stale_derivative', 'qvel'), ('old_timestep', 'time')]:
        view = _testing.resident_view(model, data)
        target, program = model, kernel
        ids = np.arange(data.nenv)
        if fault == 'double_activation':
            _device.write(view._data, 'act', ids, actual['act'], view._recorder)
        elif fault == 'stale_derivative':
            _device.write(view._data, 'ctrl', ids, old_ctrl, view._recorder)
        else:
            _, target, program = builds['I', 0]
        wrong, _ = integrator_switch_launch(view, target, program)
        expected = np.stack([getattr(frame, field) for frame in replay])
        result, ratio = integrator_switch_compare(kernel.segment, field, wrong[field], expected)
        assert not result.ok and ratio > 1, (fault, result.line())
        rejected[fault] = ratio
    return rejected


def integrator_switch_trajectory(builds, size, path):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    frames = [initial(builds[path[0], 0][0], index) for index in range(size)]
    independent = [copy(frame) for frame in frames]
    history = []
    actual = None
    previous_ctrl = None
    for step, method in enumerate(path):
        config = step // 2
        source, model, kernel = builds[method, config]
        for index, (frame, free) in enumerate(zip(frames, independent, strict=True)):
            drive(free, index, step)
            mj.mj_step(source, free)
            drive(frame, index, step)
            mj.mj_forward(source, frame)
            mjref.round_data_f32(frame)
        data = loader.put_data(source, frames, model, np.float32)
        fields = tuple(dict.fromkeys((*kernel.input_names, *INTEGRATOR_SWITCH_STATE, 'ctrl', 'qfrc_applied')))
        if not step:
            view = _testing.resident_view(model, data)
        else:
            for field in fields:
                if field not in INTEGRATOR_SWITCH_STATE:
                    _device.write(view._data, field, np.arange(size), getattr(data, field), view._recorder)
        entry = view.read(*fields)
        for field, values in entry.items():
            if actual is not None and field in INTEGRATOR_SWITCH_STATE:
                np.testing.assert_array_equal(values, actual[field])
            np.testing.assert_array_equal(values, getattr(data, field))
        replay = [copy(frame) for frame in frames]
        for frame in replay:
            METHODS[method][2](source, frame)
        actual, timings = integrator_switch_launch(view, model, kernel)
        history.append(dict(segment=kernel.segment, dt=source.opt.timestep, executed='chip', launch_us=timings,
                            entry=snapshot(entry), exit=snapshot(actual), replay=score(kernel.segment, actual, replay),
                            independent=score(kernel.segment, actual, independent, step + 1)))
        if method == 'I':
            if config and previous_ctrl is not None and path != 'IIII':
                history[-1]['rejected'] = reject_faults(builds, model, kernel, data, previous_ctrl, actual, replay)
            previous_ctrl = entry['ctrl']
        for index, frame in enumerate(frames):
            for field in INTEGRATOR_SWITCH_STATE:
                if field == 'time':
                    frame.time = float(actual[field][index])
                else:
                    getattr(frame, field)[:] = actual[field][index]
    return history


def integrator_switch_measure(size):
    from neuron_sim.runtime import device as _device

    builds = {(method, config): build(method, dt) for method in METHODS for config, dt in enumerate(TIMESTEPS)}
    stats = {}
    compile_neff = _device._compile_neff

    def observe(kernel, folder):
        compiled = compile_neff(kernel, folder)
        (method, config), = [key for key, (_, _, item) in builds.items() if item is kernel]
        key = method + str(config)
        assert key not in stats
        stats[key] = resources(Path(folder))
        assert stats[key]['sbuf_bytes_per_partition'] == kernel.sbuf_allocated
        stats[key].update(sbuf_peak=kernel.sbuf_peak, sbuf_estimate=kernel.sbuf_estimate,
                          inputs=kernel.input_names, shapes=kernel.shapes, outputs=kernel.output_names,
                          segment=kernel.segment, dt=TIMESTEPS[config])
        return compiled

    with patch.object(_device, '_compile_neff', observe):
        paths = {path: integrator_switch_trajectory(builds, size, path) for path in PATHS}
    assert len(stats) == len(builds)
    return dict(nenv=size, resources=stats, paths=paths)


@pytest.fixture(scope='module', params=INTEGRATOR_SWITCH_SIZES)
def integrator_switch_measured(request):
    return integrator_switch_measure(request.param)


@pytest.mark.parametrize('path', PATHS)
def test_integrator_switch(integrator_switch_measured, path):
    history = integrator_switch_measured['paths'][path]
    for method, record in zip(path, history, strict=True):
        assert record['segment'] == ops.locate(METHODS[method][1], 'kernel').BINDING.segment
        assert set(record['replay']) == set(record['independent']) == set(INTEGRATOR_SWITCH_STATE)
        assert max(record['replay'].values()) <= 1
    if len(set(path)) == 2:
        assert history[0]['exit'] == integrator_switch_measured['paths'][path[0] * len(path)][0]['exit']
        assert history[1]['exit'] != integrator_switch_measured['paths'][path[0] * len(path)][1]['exit']
        assert min(history[path.rindex('I')]['rejected'].values()) > 1
