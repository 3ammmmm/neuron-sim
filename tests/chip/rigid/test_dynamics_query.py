"""pytest writes only to its temporary directory."""

import ast
import fcntl
import json
import sys
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter, perf_counter_ns
from unittest.mock import patch
from xml.etree import ElementTree

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim.rigid.core.dynamics_query.host import dynamics_query
from neuron_sim.sim import Sim
from tests.support.cases import dynamics_query_capability as case
from tests.chip.api.test_sim import Boundary
from tests.support.chip_probe import resources
from tests.rigid.core.test_dynamics_query import check, reference
from tests.support import extension_case_runner as gate
from neuron_sim.runtime import launcher
from neuron_sim.rigid.core.dynamics_query.host import inverse_dynamics
from neuron_sim.rigid.core.dynamics_query.static import DynamicsQuery
from tests.support.cases import dynamics_sequence
from neuron_sim.runtime import flags, loader
from neuron_sim.io.state import step_batch_views as views
from neuron_sim.runtime.accounting import Recorder
from tests.support.cases.batch_views_compare_frames import MJCF, batch_views_compare_frames
from tests.support.segment_chip_measure import mjref, segments

pytestmark = pytest.mark.chip

LEAVES = ['kinematics', 'com_pos', 'dynamics_query']


def observe_query(sim, args):
    from neuron_sim.runtime import device as _device

    launch = _device._resident_launch
    records, transfers = [], []

    def resident_observed(program, view, events, transfer_counts):
        launch(program, view, events, transfer_counts)
        assert not any(transfer_counts.values())
        assert [event['kernel'] for event in events] == LEAVES
        records.extend(event | allocation for event, allocation in zip(events, events.allocations, strict=True))
        for name, tensors in view.tensors.items():
            names[id(tensors[0].tensor_ref)] = name

    names = {}
    with pytest.MonkeyPatch.context() as guard:
        boundary = Boundary(guard)
        guard.setattr(_device, '_resident_launch', resident_observed)
        started = perf_counter()
        actual = dynamics_query(sim, **args)
        elapsed = perf_counter() - started
    launches = 0
    for kind, *payload in boundary.pending:
        if kind == 'execute':
            launches += 1
        elif kind in ('in', 'out'):
            tensor, offset, size = payload
            assert offset == 0 and size > 0
            transfers.append(dict(direction=kind, name=names[id(tensor)], bytes=size))
    assert launches == len(records) and elapsed >= sum(item['seconds'] for item in records)
    return actual, dict(launches=records, transfers=transfers, wall_seconds=elapsed,
                        allocations=sum(kind == 'alloc' for kind, *_ in boundary.pending),
                        outputs={name: gate.digest(value) for name, value in actual._asdict().items()})


def collect():
    from neuron_sim.runtime import device as _device

    model = mujoco.MjModel.from_xml_string(case.XML)
    measure_sample, compile_neff = gate.measure, _device._compile_neff
    compiled, samples = {}, []

    def compile_observed(kernel, folder):
        result = compile_neff(kernel, folder)
        if kernel.segment in LEAVES:
            compiled[kernel.segment] = resources(Path(folder))
        return result

    def measured(sim, nenv, required):
        sample = measure_sample(sim, nenv, required)
        before = sim.read(*case.STATE, 'points', 'body_ids', 'cdof', 'M', 'cvel')
        ids = np.r_[np.arange(nenv)[::-1], 1, 1]
        args = dict(env_ids=ids, body_ids=before['body_ids'][ids], points=before['points'][ids])
        args['points'][-1] += .25
        args['body_ids'][-2] = 3 - args['body_ids'][-1]
        expected = reference(model, sim, **args)
        actual, record = observe_query(sim, args)
        check(actual, *expected, np.float32)
        for name, value in sim.read(*actual._fields).items():
            if name in ('jacp', 'jacr'):
                value = value.swapaxes(1, 2)
            np.testing.assert_array_equal(getattr(actual, name)[:nenv], value[ids[:nenv]])
        for name, value in sim.read(*before).items():
            assert value.tobytes() == before[name].tobytes(), name
        record['selection'] = {name: gate.digest(value) for name, value in args.items()}
        record['reference'] = {name: gate.digest(value) for name, value in expected[0]._asdict().items()}
        sample['public_query'] = record
        samples.append((actual, expected, before))
        return sample

    with patch.object(gate, 'measure', measured), patch.object(_device, '_compile_neff', compile_observed):
        report = gate.run('dynamics_query', case.__name__)
    report['compiled'] = compiled
    return report, samples


@pytest.fixture(scope='module')
def run():
    return collect()


def validate(report):
    assert report['capability'] == 'dynamics_query' and report['levels'] == ['3', '4']
    for name in LEAVES:
        resource = report['compiled'][name]
        assert 0 < resource['sbuf_bytes_per_partition'] <= 212984 and resource['neff_bytes'] > 0
        assert sum(resource['instructions'].values()) > 0
    record = report['project_specific']['coupled_hinges']
    inputs, queries = case.trajectory(record['nenv'], report['seed'])
    assert record['input_sha256'] == {name: gate.digest(value) for name, value in inputs.items()}
    for level in report['levels']:
        frames = record['levels'][level]['frames']
        assert len(frames) == 4
        previous = record['input_sha256']
        for index, sample in enumerate(frames):
            gate.check_step(sample, record['nenv'], ['dynamics_query'])
            for name, digest in previous.items():
                assert sample['entry_sha256'][name] == digest
            for name, value in queries[index].items():
                assert sample['entry_sha256'][name] == gate.digest(value)
            previous = {name: sample['checks'][name]['actual_sha256']
                        for name in (*inputs, *case.DynamicsQuery._fields)}
            kernels = [event['kernel'] for event in sample['plan']['steps'][-1]['launches']]
            assert kernels == LEAVES + ['resident_splice'] * len(case.DynamicsQuery._fields)
            for name in case.STATE:
                assert sample['checks'][name]['mismatches'] == 0
            for name in case.DynamicsQuery._fields:
                assert sample['checks'][name]['max_ratio'] <= 1
            query = sample['public_query']
            assert query['outputs'].keys() == query['reference'].keys() == set(case.DynamicsQuery._fields)
            assert [event['kernel'] for event in query['launches']] == LEAVES * 3
            assert query['wall_seconds'] > 0 and (not index or not query['allocations'])
            for event in query['launches']:
                assert event['executed'] == 'chip' and event['seconds'] > 0
                assert 0 < event['sbuf_allocated'] <= 212984 and 0 < event['sbuf_peak'] <= 212984
            expected = [('in', 'points'), ('in', 'body_ids'), *(('out', name) for name in case.DynamicsQuery._fields)]
            assert [(item['direction'], item['name']) for item in query['transfers']] == expected * 3


def test_live_levels(run):
    validate(run[0])


def test_motion_and_repeated_points(run):
    for actual, _, state in run[1]:
        np.testing.assert_array_equal(state['qvel'][::5], 0)
        np.testing.assert_array_equal(actual.coriolis[:-2][::-1][::5], 0)
        assert np.any(actual.coriolis) and np.any(actual.gravity)
        np.testing.assert_array_equal(actual.jacr[-4], actual.jacr[-1])
        assert not np.array_equal(actual.jacp[-4], actual.jacp[-1])
        assert not np.array_equal(actual.jacr[-2], actual.jacr[-1])


@pytest.mark.parametrize('fault,field', [('stale', 'mass'), ('gravity', 'coriolis'), ('rows', 'jacp')])
def test_reject_wrong_query(run, fault, field):
    previous, current = run[1][:2]
    actual, expected, state = current
    assert all(not np.array_equal(state[key], previous[2][key]) for key in ('qpos', 'qvel', 'points', 'body_ids'))
    if fault == 'stale':
        broken = actual._replace(mass=previous[0].mass)
    elif fault == 'gravity':
        broken = actual._replace(coriolis=actual.gravity + actual.coriolis)
    else:
        broken = actual._replace(jacp=np.roll(actual.jacp, 1, axis=0))
    with pytest.raises(AssertionError, match=field):
        check(broken, *expected, np.float32)


def test_unextended_partial_batches():
    model = mujoco.MjModel.from_xml_string(case.XML)
    sim = Sim(case.XML, 129, 'trn')
    inputs, frames = case.trajectory(129, 962)
    sim.write(**inputs)
    ids = [128, 1, 0, 127, 128, 7, 1]
    args = dict(env_ids=ids, body_ids=frames[0]['body_ids'][:7], points=frames[0]['points'][:7])
    check(dynamics_query(sim, **args), *reference(model, sim, **args), np.float32)
    assert dynamics_query(sim, [], np.empty((0, 3)), env_ids=[]).mass.shape == (0, 2, 2)


REQUIRED = ['kinematics', 'crb', 'rne', 'passive', 'acceleration', 'integrate_euler']
INVERSE = ['kinematics', 'com_pos', 'crb', 'com_vel', 'rne', 'passive', 'qfrc_constraint', 'inverse']
FIELDS = (*dynamics_sequence.STATE, *dynamics_sequence.FORCES, 'qfrc_inverse', 'M')


def digests(values):
    return {name: gate.digest(value) for name, value in values.items()}


def traffic(before, after, events):
    for direction in ('in', 'out'):
        sizes = [item['bytes'] for item in events if item['direction'] == direction]
        assert after['copies'][direction] - before['copies'][direction] == len(sizes)
        field = 'bytes_' + direction
        assert after['totals'][field] - before['totals'][field] == sum(sizes)


def observe_inverse(sim, accel):
    launches = []
    dispatch = launcher.run_segment

    def dispatch_observed(*args, **kwargs):
        result = dispatch(*args, **kwargs)
        record = launcher.last_run()
        assert record['execution'] == 'chip' and not record['uploads'] and not record['bytes_in']
        launches.extend(record['launches'])
        return result

    before = sim.accounting()
    with pytest.MonkeyPatch.context() as guard, patch.object(launcher, 'run_segment', dispatch_observed):
        boundary = Boundary(guard)
        start = perf_counter()
        force = inverse_dynamics(sim, accel)
        elapsed = perf_counter() - start
    after = sim.accounting()
    assert [event['kernel'] for event in after['launches'][before['total_segments']:]] == INVERSE
    events = [event for event in boundary.pending if event[0] != 'alloc']
    assert [event[0] for event in events] == ['in', *['execute'] * len(launches), 'out']
    assert events[0][1] in events[-2][1] and events[-1][1] in events[-2][2]
    transfers = []
    for (direction, _, offset, size), name in zip((events[0], events[-1]), ('qacc', 'qfrc_inverse'), strict=True):
        assert offset == 0 and size == 128 * accel[0].nbytes
        transfers.append(dict(direction=direction, name=name, bytes=size))
    traffic(before, after, transfers)
    return force, dict(launches=launches, transfers=transfers, wall_seconds=elapsed, qacc=gate.digest(accel))


def run_level(sim, model, xml, inputs, frames, level):
    sim.reset()
    sim.write(**inputs)
    independent = dynamics_sequence.states(model, inputs)
    numpy_ref = Sim(xml, dynamics_sequence.NENV, 'reference')
    previous = sim.read(*FIELDS)
    assert digests(sim.read(*inputs)) == digests(inputs)
    samples, faults = [], []
    for accel, args in frames:
        entry = sim.read(*FIELDS)
        assert digests(entry) == digests(previous)
        sample = gate.measure(sim, dynamics_sequence.NENV, REQUIRED)
        current = sim.read(*FIELDS)
        assert np.all(current['time'] > entry['time']) and not np.array_equal(current['qpos'], entry['qpos'])
        sample.update(entry=digests(entry), exit=digests(current),
                      integration=dynamics_sequence.integration_checks(model, entry, current),
                      replay=dynamics_sequence.step_checks(
                          current, dynamics_sequence.advance(model, dynamics_sequence.states(model, entry))),
                      independent=dynamics_sequence.step_checks(
                          current, dynamics_sequence.advance(model, independent), independent=True))
        force, inverse = observe_inverse(sim, accel)
        assert digests(sim.read(*FIELDS)) == sample['exit']
        target, passive = dynamics_sequence.inverse_reference(model, current, accel)
        inverse['check'] = dynamics_sequence.grade('inverse', 'qfrc_inverse', force, target)
        if level == 3:
            numpy_ref.write(**{name: current[name] for name in ('qpos', 'qvel', 'time')})
            numpy_ref.forward()
            replay = launcher.run_segment(numpy_ref._model, numpy_ref._data.replace(qacc=accel), 'inverse',
                                          device='reference')
            inverse['chip'] = dynamics_sequence.grade('inverse', 'qfrc_inverse', force, replay.qfrc_inverse,
                                                      level='chip')
        before = sim.accounting()
        actual, query = observe_query(sim, args)
        traffic(before, sim.accounting(), query['transfers'])
        assert digests(sim.read(*FIELDS)) == sample['exit']
        expected, bias = reference(model, sim, **args)
        query.update(selection=digests(args), reference=digests(expected._asdict()),
                     ratios=dynamics_sequence.query_checks(actual, expected, bias))
        assert actual.coriolis.any() and actual.gravity.any() and passive.any()
        inverse['balance'] = dynamics_sequence.balance(force, expected, accel, passive)
        sample.update(inverse=inverse, query=query)
        samples.append(sample)
        faults.append((force, actual, accel, passive, expected, bias))
        previous = current
    return samples, faults


def dynamics_validate(report, level):
    assert report['level'] == level and report['cases'].keys() == dynamics_sequence.MODELS.keys()
    for name, samples in report['cases'].items():
        model = mujoco.MjModel.from_xml_string(dynamics_sequence.MODELS[name])
        inputs, frames = dynamics_sequence.trajectory(model)
        previous = digests(inputs)
        for sample, (accel, args) in zip(samples, frames, strict=True):
            gate.check_step(sample, dynamics_sequence.NENV, REQUIRED)
            assert previous.items() <= sample['entry'].items()
            previous = sample['exit']
            assert previous.keys() == sample['entry'].keys() == set(FIELDS)
            assert all(previous[key] != sample['entry'][key] for key in ('time', 'qpos', 'qvel'))
            assert sample['replay'].keys() == set((*dynamics_sequence.STATE, *dynamics_sequence.FORCES))
            assert sample['integration'].keys() == set(dynamics_sequence.STATE)
            for field, graded in sample['integration'].items():
                assert graded['segment'] == 'integrate_euler' and graded['field'] == field
                assert graded['actual'] == previous[field] and 0 <= graded['ratio'] <= 1
            for field, graded in sample['replay'].items():
                assert graded['actual'] == previous[field] and 0 <= graded['ratio'] <= 1
                assert graded['segment'] == ('step' if field in dynamics_sequence.STATE[:3] else 'forward')
            inverse, query = sample['inverse'], sample['query']
            assert inverse['qacc'] == gate.digest(accel) and inverse['check']['ratio'] <= 1
            assert inverse['check']['segment'] == 'inverse' and inverse['check']['field'] == 'qfrc_inverse'
            if level == 3:
                assert inverse['chip']['ratio'] <= 1
                assert inverse['chip']['actual'] == inverse['check']['actual']
            assert inverse['balance'] <= 1 and query['selection'] == digests(args)
            assert query['ratios'].keys() == query['outputs'].keys() == query['reference'].keys() == {
                'jacp', 'jacr', 'mass', 'gravity', 'coriolis'}
            assert max(query['ratios'].values()) <= 1
            for record, kernels in ((inverse, INVERSE), (query, LEAVES * 3)):
                assert [item['kernel'] for item in record['launches']] == kernels
                assert record['wall_seconds'] >= sum(item['seconds'] for item in record['launches'])
                for item in record['launches']:
                    assert item['executed'] == 'chip' and item['seconds'] > 0
                    assert 0 < item['sbuf_peak'] <= 212984 and sum(item['instructions'].values()) > 0
            width = model.nv
            sizes = dict(jacp=3 * width, jacr=3 * width, mass=width**2, gravity=width, coriolis=width)
            expected = [('in', 'points', 3), ('in', 'body_ids', 1)]
            expected.extend(('out', field, size) for field, size in sizes.items())
            for record, copies in ((inverse, [('in', 'qacc', width), ('out', 'qfrc_inverse', width)]),
                                   (query, expected * 3)):
                assert record['transfers'] == [dict(direction=direction, name=field, bytes=128 * 4 * size)
                                               for direction, field, size in copies]


def dynamics_collect(directory):
    reports = {level: dict(level=level, cases={}) for level in (3, 4)}
    faults = {}
    for name, xml in dynamics_sequence.MODELS.items():
        model = mujoco.MjModel.from_xml_string(xml)
        inputs, frames = dynamics_sequence.trajectory(model)
        sim, allocations = gate.warm_up(dict(source=xml, nenv=dynamics_sequence.NENV, inputs=inputs))
        for level, report in reports.items():
            samples, faults[level, name] = run_level(sim, model, xml, inputs, frames, level)
            samples[0]['warmup_allocations'] = allocations
            report['cases'][name] = samples
    for level, report in reports.items():
        dynamics_validate(report, level)
        path = directory / f'dynamics_l{level}.json'
        path.write_text(json.dumps(report, allow_nan=False, indent=2) + '\n')
    return faults


@pytest.fixture(scope='module')
def live(request, tmp_path_factory):
    if not hasattr(request.config, 'workerinput'):
        directory = tmp_path_factory.mktemp('dynamics')
        return directory, dynamics_collect(directory)
    directory = tmp_path_factory.getbasetemp().parent
    path = directory / 'dynamics_frames.npz'
    with (directory / 'dynamics.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            faults = dynamics_collect(directory)
            arrays = {}
            for (level, name), frames in faults.items():
                for index, (force, actual, accel, passive, expected, bias) in enumerate(frames):
                    values = (force, accel, passive, bias, *actual, *expected)
                    arrays.update({f'{level}.{name}.{index}.{slot}': value for slot, value in enumerate(values)})
            np.savez(path, **arrays)
            return directory, faults
        faults = {}
        width = len(DynamicsQuery._fields)
        with np.load(path) as arrays:
            for level in (3, 4):
                for name in dynamics_sequence.MODELS:
                    frames = faults[level, name] = []
                    for index in range(dynamics_sequence.STEPS):
                        force, accel, passive, bias, *values = [arrays[f'{level}.{name}.{index}.{slot}']
                                                               for slot in range(4 + 2 * width)]
                        frames.append((force, DynamicsQuery(*values[:width]), accel, passive,
                                       DynamicsQuery(*values[width:]), bias))
        return directory, faults


@pytest.mark.parametrize('level', [3, 4])
def test_reject_previous_state(live, level):
    for name in dynamics_sequence.MODELS:
        previous, current = live[1][level, name][:2]
        _, _, accel, passive, expected, bias = current
        np.testing.assert_array_equal(accel, previous[2])
        with pytest.raises(ValueError, match='force balance'):
            dynamics_sequence.balance(previous[0], expected, accel, passive)
        with pytest.raises(ValueError, match='jacp'):
            dynamics_sequence.query_checks(previous[1], expected, bias)


@pytest.mark.parametrize('level', [3, 4])
def test_reject_swapped_points(live, level):
    for name in dynamics_sequence.MODELS:
        for _, actual, _, _, expected, bias in live[1][level, name]:
            wrong = actual.jacp.copy()
            wrong[[0, 1]] = wrong[[1, 0]]
            with pytest.raises(ValueError, match='jacp'):
                dynamics_sequence.query_checks(actual._replace(jacp=wrong), expected, bias)


ROOT = Path(__file__).resolve().parents[3]
SIZES = (128, 1024, 8192)


def delta(before, after):
    return {key: after[group][name] - before[group][name]
            for direction in ('in', 'out')
            for group, name, key in [('copies', direction, direction),
                                     ('totals', 'bytes_' + direction, 'bytes_' + direction)]}


def observed(sim, operation, *, resets=False):
    from neuron_sim.runtime import device as _device

    before = sim.accounting()
    owners = []
    transfer = _device._transfer_tensor

    def inspect_transfer(recorder, **kwargs):
        caller = sys._getframe(1).f_code
        assert caller in (Sim.write.__code__, Sim.read.__code__, Sim._read.__code__)
        owners.append('in' if caller is Sim.write.__code__ else 'out')
        return transfer(recorder, **kwargs)

    with pytest.MonkeyPatch.context() as patcher:
        trace = Boundary(patcher)
        patcher.setattr(_device, '_transfer_tensor', inspect_transfer)
        result = operation()
    transfers = [event for event in trace.pending if event[0] in ('in', 'out')]
    assert owners == [event[0] for event in transfers]
    counts = {}
    for direction in ('in', 'out'):
        sizes = [event[-1] for event in transfers if event[0] == direction]
        counts[direction] = len(sizes)
        counts['bytes_' + direction] = sum(sizes)
    assert counts == delta(Recorder().report() if resets else before, sim.accounting())
    return result, transfers


def humanoid():
    tree = ElementTree.parse(neuron_sim.asset('humanoid/humanoid.xml'))
    for parent in tree.iter():
        for camera in parent.findall('camera'):
            if camera.get('name') == 'back':
                camera.set('resolution', '16 16')
            else:
                parent.remove(camera)
    source = mujoco.MjModel.from_xml_string(ElementTree.tostring(tree.getroot(), encoding='unicode'))
    source = mjref.with_options(source, segments.SOLVER_POINTS['validation'])
    source.opt.iterations, source.opt.ls_iterations = 1, 3
    return source


def measure(size):
    source = humanoid()
    sim = Sim(source, size, 'trn')
    ctrl = np.zeros((size, source.nu), np.float32)
    operations = dict(step=sim.step, qpos_qvel=lambda: sim.read('qpos', 'qvel'),
                      raster_depth=lambda: sim.read('raster_depth'), ctrl=lambda: sim.write(ctrl=ctrl),
                      flags=sim.flags)
    samples = {}
    for name, operation in operations.items():
        if name == 'raster_depth':
            sim._data = launcher.run_segment(sim._model, sim._data, 'raster', device='trn')
            assert launcher.last_run()['uploads'] == 0
        result, events = observed(sim, operation, resets=name == 'step')
        if name == 'raster_depth':
            assert result[name].shape == (size, 1, 16, 16)
            assert np.isfinite(result[name]).all() and (result[name] > 0).any(axis=(1, 2, 3)).all()
        assert bool(events) == (name != 'step')
        timings = []
        for _ in range(7):
            start = perf_counter_ns()
            operation()
            timings.append((perf_counter_ns() - start) / 1000)
        samples[name] = dict(copies=len(events), bytes=sum(event[-1] for event in events),
                             direction=events[0][0] if events else None, us=timings, median_us=median(timings))
    interval = ceil(100 * samples['flags']['median_us'] / samples['step']['median_us'])
    return dict(nenv=size, operations=samples, flags_interval=interval)


def capture():
    from neuron_sim.runtime import device as _device

    return dict(model='humanoid', target='trn2', dtype='float32', topology=_device.topology(),
                  options='validation, iterations=1, ls_iterations=3, one back camera 16x16',
                  method='One core. First call traced at NRT and checked against Recorder, then seven blocking '
                         'wall times (perf_counter_ns, us) without tracing. Depth reads a resident raster launch '
                         'with positive hits in every frame; excludes rendering. K = ceil(100 * median flags / '
                         'median step) for <=1% overhead.',
                  rows=[measure(size) for size in SIZES])


def violations(path, source):
    tree = ast.parse(source, path)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    errors = []
    for node in parents:
        if isinstance(node, ast.Attribute):
            name = node.attr
        elif isinstance(node, ast.alias):
            name = node.name
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            name = node.id
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'getattr'
              and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant)):
            name = node.args[1].value
        else:
            continue
        if not isinstance(name, str):
            continue
        direct = name in ('from_numpy', 'write_from_numpy', 'numpy') or name.startswith(('tensor_read', 'tensor_write'))
        if name == 'numpy' and not isinstance(node, (ast.Attribute, ast.Call)):
            continue
        if not direct and name != '_transfer_tensor':
            continue
        owner = parents[node]
        while not isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
            owner = parents[owner]
        function = getattr(owner, 'name', None)
        if direct and path == 'runtime/device.py' and function == '_transfer_tensor':
            continue
        if (not direct and path == 'sim.py' and function in ('read', 'write')
                and isinstance(parents[owner], ast.ClassDef) and parents[owner].name == 'Sim'):
            continue
        errors.append((path, node.lineno, name))
    return errors


def test_package_boundary():
    package = ROOT / 'neuron_sim'
    files = {path.relative_to(package).as_posix(): path for path in package.rglob('*.py')}
    required = {'runtime/device.py', 'rigid/core/dynamics_query/host.py', 'io/state/step_batch_views.py'}
    assert required <= files.keys()
    assert not [error for path, file in files.items() for error in violations(path, file.read_text())]


def test_resident_functions_have_no_staging_calls():
    forbidden = {'_input', '_upload_batch', '_stage_inputs', '_transfer_tensor', '_buffers',
                 'upload', 'download', 'read', 'write', 'read_field'}
    for path, names in [('runtime/device.py', {'_launch', '_resident_launch'}),
                        ('runtime/launcher.py', {'_record', '_run_program', '_run_extension'}),
                        ('io/state/step_batch_views.py', {'_execute'}),
                        ('sim.py', {'step', 'forward', 'accounting'})]:
        tree = ast.parse((ROOT / 'neuron_sim' / path).read_text())
        functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in names]
        assert {node.name for node in functions} == names
        for function in functions:
            for node in ast.walk(function):
                if not isinstance(node, ast.Call):
                    continue
                call = getattr(node.func, 'attr', getattr(node.func, 'id', None))
                if function.name == '_launch' and call == '_input':
                    assert ast.unparse(node) == '_input(data, name, index, transfers)'
                else:
                    assert call not in forbidden, (path, function.name, call)


@pytest.mark.parametrize(('path', 'bad'), [
    ('tests/support/kernel_contract_checks.py', 'runtime.NrtpyTensor.from_numpy(batch, name)'),
    ('rigid/core/dynamics_query/host.py', 'tensor.write_from_numpy(data)'),
    ('io/state/step_batch_views.py', 'out = tensor.numpy()'),
    ('runtime/device.py', 'session.tensor_read_to_pybuffer(ref, buf)'),
    ('sim.py', 'session.tensor_write(ref, data)'),
    ('runtime/launcher.py', 'copy = dev._transfer_tensor; copy(recorder, tensor=value)'),
    ('runtime/launcher.py', 'getattr(value, "numpy")()'),
])
def test_reject_bypass(path, bad):
    clean = 'def execute(array):\n    data = np.ascontiguousarray(array).copy()\n'
    assert not violations(path, clean)
    assert violations(path, clean + '    ' + bad)


@pytest.fixture(scope='module')
def slider():
    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(launcher, '_recorder', launcher._recorder)
        patcher.setattr(launcher, '_last_run', launcher._last_run)
        yield Sim(MJCF, 259, 'trn')


def test_standalone_upload_recorder(monkeypatch):
    from neuron_sim.runtime import device as _device

    model = loader.put_model(loader.compile_source(MJCF))
    data = loader.make_data(model, 129, np.float32)
    data = data.replace(qvel=np.broadcast_to(np.float32(0), data.qvel.shape))
    trace = Boundary(monkeypatch)
    state = _device.upload(model, data)
    assert state.tensors['qvel'] == [None, None]
    initial = [event for event in trace.pending if event[0] == 'in']
    assert initial
    tensor = _device._input(state, 'qvel', 1)
    assert _device._input(state, 'qvel', 1) is tensor
    uploads = [event for event in trace.pending if event[0] == 'in']
    assert uploads == initial + [('in', tensor.tensor_ref, 0, 512)]
    assert delta(Recorder().report(), state.recorder.report()) == {
        'in': len(uploads), 'bytes_in': sum(event[-1] for event in uploads), 'out': 0, 'bytes_out': 0}


def test_steps(slider):
    def advance():
        for _ in range(100):
            slider.step()
            assert slider.accounting()['host_copies'] == 0
            assert slider.accounting()['device_segments'] > 0

    start = slider.read('time')['time']
    assert not observed(slider, advance, resets=True)[1]
    np.testing.assert_array_equal(slider.read('time')['time'], start + 100 / 64)


def test_forward(slider):
    assert not observed(slider, slider.forward, resets=True)[1]
    assert slider.accounting()['device_segments'] > 0


def test_reports(slider):
    slider.step()
    report, events = observed(slider, lambda: (slider.accounting(), launcher.last_run()))
    assert not events and report[0]['launches'] and report[1]['steps']


def test_detect_duplicate_accounting(slider, monkeypatch):
    count = slider._recorder.transfer

    def duplicate(direction, size, copies=1):
        count(direction, size, copies * 2)

    monkeypatch.setattr(slider._recorder, 'transfer', duplicate)
    with pytest.raises(AssertionError, match='out'):
        observed(slider, lambda: slider.read('qpos', env_ids=[1]))


@pytest.mark.parametrize(('ids', 'fields'), [
    (None, ('qpos',)), (list(range(128)), ('qvel',)), ([258], ('qpos', 'qvel')),
    ([256, 128, 127, 128, 0], ('qpos', 'qvel')), ([], ('qpos',)),
])
def test_selected_reads(slider, ids, fields):
    rows = np.arange(259, dtype=np.float32)[:, None]
    expected = dict(qpos=rows, qvel=-rows)
    slider.write(**expected)
    result, events = observed(slider, lambda: slider.read(*fields, env_ids=ids))
    indices = list(range(259)) if ids is None else ids
    batches = sorted({row // 128 for row in indices})
    expected_refs = [slider._data.tensors[name][batch].tensor_ref for name in fields for batch in batches]
    assert events == [('out', ref, 0, 512) for ref in expected_refs]
    for name in fields:
        np.testing.assert_array_equal(result[name], expected[name][indices])


def test_partial_write(slider):
    ids = [258, 127, 128, 127]
    expected = slider.read('qpos', 'qvel', 'ctrl', 'time')
    values = np.array([[5], [7], [9], [11]], np.float32)
    expected['qpos'][ids] = values
    _, events = observed(slider, lambda: slider.write(ids, qpos=values))
    assert events == [('in', slider._data.tensors['qpos'][row // 128].tensor_ref, row % 128 * 4, 4) for row in ids]
    for name, actual in slider.read(*expected).items():
        assert actual.tobytes() == expected[name].tobytes()


def test_partial_reset_trajectory(slider):
    control = Sim(MJCF, 259, 'trn')
    slider.reset()
    for sim in (slider, control):
        sim.write(**next(batch_views_compare_frames(259)).values)
        sim.step(2)
    ids = [0, 128, 258]
    _, events = observed(slider, lambda: slider.reset(ids))
    assert events and all(event[0] == 'in' for event in events)
    for value in slider.read('qpos', 'qvel', 'ctrl', 'time', env_ids=ids).values():
        np.testing.assert_array_equal(value, 0)
    other = np.delete(np.arange(259), ids)
    for _ in range(4):
        slider.step()
        control.step()
        state = control.read('qpos', 'qvel', 'time', 'qacc', 'xpos', env_ids=other)
        for name, actual in slider.read(*state, env_ids=other).items():
            assert actual.tobytes() == state[name].tobytes(), name


def test_diagnostics(slider):
    names = ('BAD_STATE', 'CONTACT_OVERFLOW', 'SOLVER_NOT_CONVERGED')
    bits = np.array([1 << flags.bit(name) for name in names], np.int32)
    tensor = slider._data.tensors['flags'][-1]
    Sim._buffers(slider._recorder).write(tensor=tensor, array=bits, offset=0)
    result, events = observed(slider, slider.flags)
    refs = [tensor.tensor_ref for field in ('flags', 'overflow_count') for tensor in slider._data.tensors[field]]
    assert [event[1] for event in events] == refs
    assert sum(event[-1] for event in events) == 3 * 128 * (1 + result['overflow_count'].shape[1]) * 4
    for index, name in enumerate(names):
        np.testing.assert_array_equal(result['decoded'][name][-3:], np.arange(3) == index)


def test_query_first_and_reuse():
    model = mujoco.MjModel.from_xml_string(case.XML)
    sim = Sim(case.XML, 129, 'trn')
    initial, frames = case.trajectory(129, 962)
    sim.write(**initial)
    previous = None
    for frame in frames[:2]:
        args = dict(env_ids=[128, 1, 0, 127, 128, 7, 1], body_ids=frame['body_ids'][:7], points=frame['points'][:7])
        actual, events = observed(sim, lambda params=args: dynamics_query(sim, **params))
        check(actual, *reference(model, sim, **args), np.float32)
        assert [item[0] for item in events] == (['in'] * 2 + ['out'] * 5) * 4
        handles = [id(item[1]) for item in events if item[0] == 'in']
        assert len(set(handles)) == 2
        if previous is not None:
            assert handles == previous
        previous = handles


def test_batch_view():
    sim = Sim(MJCF, 7, 'trn')
    events = batch_views_compare_frames(7)
    sim.write(**next(events).values)
    views.enable(sim)
    snapshot, transfers = observed(sim, lambda: views.snapshot(sim))
    assert not transfers
    event = next(item for item in events if item.kind == 'view')
    actual, transfers = observed(sim, lambda: snapshot.read(env_ids=event.env_ids, joint_ids=event.joint_ids,
                                                         body_ids=event.body_ids, slot_ids=()))
    assert [item[0] for item in transfers] == ['in', 'in', 'out', 'out']
    for name, value in event.expected.items():
        np.testing.assert_array_equal(actual[name], value, strict=True)
