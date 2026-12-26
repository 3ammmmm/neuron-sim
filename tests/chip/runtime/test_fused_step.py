"""Real blocking executions.

Run each LNC in a fresh process, sequentially on the same allocated chip. Single-core substep equivalence
and blocking launch measurements.
"""

import ctypes
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from statistics import median
from threading import Barrier
from time import perf_counter_ns
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import flags, launcher, plan
from tests.support import fixtures as testing
from tests.support import machine as machine_facts      # this file defines its own machine()
from neuron_sim.contact.core.cone_geometry.host import Cone, attach
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.sim import Sim
from tests.support.chip_probe import ENGINES
from tests.runtime.fused.test_fused_collision import FIELDS, XML
from tests.runtime.fused.test_fused_step import contact_rk4, identical, validation
from tests.support.segment_chip_measure import harness_path, metrics, mjref, segments

pytestmark = pytest.mark.chip

MODELS = ('humanoid', 'boxstack', 'pendula')
STATE = ('qpos', 'qvel', 'time')
FIELDS_STEP = STATE + ('qacc_warmstart', 'qacc', 'qacc_smooth', 'qfrc_smooth', 'qfrc_bias', 'qfrc_actuator',
                       'qfrc_passive', 'qfrc_constraint', 'qfrc_spring', 'qfrc_damper')


@pytest.fixture
def enable_fusion():
    with plan.fused():
        yield


class Trace:
    def __init__(self):
        from neuron_sim.runtime import device as _device

        self.compile = _device._compile_neff
        self.counts = {}

    def observe(self, kernel, folder):
        result = self.compile(kernel, folder)
        path, = Path(folder, 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
        graph = json.loads(path.read_text())
        functions = graph.get('nki_functions', {}).get('functions') or graph['functions']
        counts = Counter(op['engine'] for function in functions for block in function['blocks']
                         for op in block['instructions'])
        assert counts['DVE'] and 0 < counts['DMA'] <= kernel.instructions['DMA']
        self.counts[kernel.build_key] = {name: counts[engine] for engine, name in ENGINES.items()}
        return result


def execute(sim, count=1):
    from neuron_sim.runtime import conv as _conv, device as _device
    from neuron_sim.runtime.fused import fused_step

    runtime, session = _device._runtime()
    original = type(session).execute
    calls = []

    def traced(instance, handle, inputs, outputs):
        calls.append(id(handle))
        return original(instance, handle, inputs, outputs)

    with patch.object(type(session), 'execute', traced), \
            patch.object(runtime.NrtpyTensor, 'numpy', side_effect=AssertionError('host read')):
        sim.step(count)
    record = sim.accounting()
    run = launcher.last_run()
    events = record['launches']
    assert len(calls) == len(events) == record['total_segments'] > 0
    assert record['chip_fraction']['segments'] == 1 and run['execution'] == 'chip'
    assert all(event['executed'] == 'chip' for event in events)
    assert [item['kernel'] for item in events] == [item['kernel'] for step in run['steps'] for item in step['launches']]
    allocations = _device.last_allocations()
    last = run['steps'][-1]['launches']
    assert [(row['kernel'], row['nenv']) for row in allocations] == [(row['kernel'], row['nenv']) for row in last]
    assert all(0 < row['sbuf_allocated'] <= _conv.CAPACITY for row in allocations)
    if run['path'] == 'step':
        assert all(row['sbuf_allocated'] == fused_step.build(sim._model).sbuf_allocated for row in allocations)
    return dict(path=run['path'], reason=run['fallback_reason'], launches=len(calls),
                kernels=[item['kernel'] for item in events], valid=[item['nenv'] for item in events],
                chip_fraction=record['chip_fraction'], us=record['totals']['seconds'] * 1e6)


def resources(sim, trace):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.runtime.fused import fused_step

    leaf = fused_step.build(sim._model)
    assert 0 < leaf.sbuf_allocated <= _conv.CAPACITY
    return dict(sbuf_peak=leaf.sbuf_peak, sbuf_estimate=leaf.sbuf_estimate, sbuf_allocated=leaf.sbuf_allocated,
                instructions=trace.counts[leaf.build_key], emitted=leaf.instructions, compiled=True)


@harness_path()
def contact_errors(source, poses, got):
    state = mujoco.MjData(source)
    mujoco.mj_kinematics(source, state)
    position = poses['geom_xpos'][0]
    matrix = poses['geom_xmat'][0].reshape(-1, 9)
    state.geom_xpos[:] = position
    state.geom_xmat[:] = matrix
    mujoco.mj_collision(source, state)
    expected = mjref.contacts(source, state)
    replay = metrics.replay32_source(source, position, matrix, expected)
    rules = metrics.Tolerances.load().for_model('humanoid')
    match = metrics.match_contacts(source, [expected], got, 'contact_assemble', rules, 'chip', np.float32,
                                   params=True, replay=[replay])
    for result in match.results:
        assert result.ok, result.line()
    assert got['ncon'][0] == np.count_nonzero(got['contact_cand'] >= 0)
    assert not got['flags'][0] & (1 << flags.bit('CONTACT_OVERFLOW'))
    assert not got['overflow_count'][0, flags.counter_index('contact_overflow')]
    return {item.field: float(item.err) for item in match.results if item.n}


def original(name):
    from neuron_sim.runtime import device as _device

    source = contact_rk4() if name == 'rk4' else testing.model(XML if name == 'mujoco_humanoid' else name)
    sim = Sim(source, 128, device='trn')
    slots = make_contact_layout(sim._model)
    layout = dict(disableflags=int(source.opt.disableflags), npair=slots.npair, ncand=slots.ncand,
                  ncon_max=slots.ncon_max, families={family.name: family.slots.stop - family.slots.start
                                                    for family in slots.families})
    if name == 'mujoco_humanoid':
        position = sim.read('qpos')['qpos']
        position[:, -6:] = np.tile([1.6364085, -.46544251, -2.51380846], 2)
        sim.write(qpos=position)
    trace = Trace()
    with patch.object(_device, '_compile_neff', trace.observe):
        event = execute(sim)
    assert event['kernels'] == ['fused_step'] and event['valid'] == [128]
    assert np.all(sim.read('time')['time'] == np.float32(source.opt.timestep))
    result = dict(layout=layout, execution=event, **resources(sim, trace))
    if name == 'mujoco_humanoid':
        assert (slots.npair, slots.ncand, slots.ncon_max) == (159, 273, 273)
        poses = sim.read('geom_xpos', 'geom_xmat', env_ids=[0])
        got = sim.read(*FIELDS, env_ids=[0])
        result['contact_errors'] = contact_errors(mjref.round_model_f32(source), poses, got)
        result['flags'] = int(got['flags'][0])
        result['tail'] = [index for index in (271, 272) if index in got['contact_cand']]
        assert result['tail'] == [271, 272]
    if name == 'humanoid':
        assert (slots.npair, slots.ncand, slots.ncon_max) == (4, 8, 8)
    return result


def compare(rules, got, state, *, independent=False):
    ratios = {}
    for name, value in got.items():
        key = 'step' if name in STATE else 'forward'
        if independent and name in STATE:
            key = 'step@free20'
        row = {'qacc_warmstart': 'qacc', 'qfrc_spring': 'qfrc_passive', 'qfrc_damper': 'qfrc_passive'}.get(name, name)
        floor, tol = rules.lookup(key, row, 'chip')
        expected = np.asarray([getattr(state, name)])
        result = metrics.check_array(name, value, expected, floor, tol, np.float32)
        assert result.kind == 'value', result.line()
        if not independent:
            assert result.ok, result.line()
        ratios[name] = float(result.err / tol)
    return ratios


def trajectory(name, source, sim):
    rules = metrics.Tolerances.load().for_model(name)
    reference = mjref.with_options(source, segments.REFERENCE_SOLVER)
    independent = mujoco.MjData(reference)
    sim.reset()
    maxima = dict.fromkeys(FIELDS_STEP, 0.)
    for index in range(20):
        entry = sim.read(*STATE, 'qacc_warmstart', env_ids=[0])
        state = mujoco.MjData(reference)
        for field, value in entry.items():
            setattr(state, field, value[0])
        mujoco.mj_step(reference, state)
        mujoco.mj_step(reference, independent)
        assert execute(sim)['kernels'] == ['fused_step']
        got = sim.read(*FIELDS_STEP, env_ids=[0])
        ratios = compare(rules, got, state)
        if not index:
            first = ratios
        for field in maxima:
            maxima[field] = max(maxima[field], ratios[field])
    free = compare(rules, got, independent, independent=True)
    sim.reset()
    event = execute(sim, 20)
    assert event['kernels'] == ['fused_step'] * 20
    identical(got, sim.read(*FIELDS_STEP, env_ids=[0]), FIELDS_STEP)
    return dict(first=first, replay_max=maxima, independent20=free, launches=event['launches'])


def benchmark(name, size):
    from neuron_sim.runtime import device as _device
    from neuron_sim.runtime.fused import fused_step

    source = validation(name)
    sim = Sim(source, size, device='trn')
    trace = Trace()
    with patch.object(_device, '_compile_neff', trace.observe):
        event = execute(sim)
    batches = size // 128
    assert event['kernels'] == ['fused_step'] * batches and event['valid'] == [128] * batches
    fields = fused_step.build(sim._model).writes
    expected = sim.read(*fields)
    event['median_us'] = median(execute(sim)['us'] for _ in range(3))
    metrics_step = resources(sim, trace)
    sim.reset()
    with patch.object(launcher, '_STEP_LIMIT', 1):
        grouped = execute(sim)
        names = [module.BINDING.segment for module in fused_step.GROUPS
                 if name != 'pendula' or module is not fused_step.collision]
        assert grouped['path'] == 'groups' and grouped['reason']
        assert grouped['kernels'] == [key for key in names for _ in range(batches)]
        assert grouped['valid'] == [128] * (len(names) * batches)
        identical(expected, sim.read(*fields), fields)
        grouped['median_us'] = median(execute(sim)['us'] for _ in range(3))
    result = dict(size=size, fused=event, groups=grouped, bitwise=list(fields), **metrics_step)
    if size == 128 and name != 'pendula':
        result['trajectory'] = trajectory(name, source, sim)
    return result


def segmented():
    source = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body><joint name="slide" type="slide"/>
        <geom size=".1"/></body></worldbody><sensor><jointpos joint="slide"/></sensor></mujoco>''')
    sim = Sim(source, 3, device='trn')
    sim.write(qpos=np.full((3, 1), .1, np.float32))
    event = execute(sim)
    assert event['path'] == 'segments' and event['reason'] and event['launches'] > 4
    assert 'sensor_pos_scalar' in event['kernels'] and 'integrate_euler' in event['kernels']
    got = sim.read('time', 'sensordata', 'qvel')
    assert np.all(got['time'] == np.float32(source.opt.timestep)) and np.all(got['qvel'] < 0)
    assert np.all(got['sensordata'] == np.float32(.1))
    return event


@pytest.mark.usefixtures('enable_fusion')
def test_cone_launches():
    source = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><geom type="plane" size="1 1 .1"/>
        <body pos="0 0 .1875"><joint type="slide"/><geom type="box" size=".375 .375 .25"/></body>
        </worldbody></mujoco>''')
    sim = Sim(source, 1, device='trn')
    sim._model = attach(sim._model, [Cone(1, .375, .5, -3)])
    event = execute(sim)
    assert event['path'] == 'segments' and 'cone' in event['reason']
    collision, = [step for step in launcher.last_run()['steps'] if step['segment'] == 'contact_assemble']
    assert [item['kernel'] for item in collision['launches']] == ['broadphase+narrowphase_cone+contact_compact']
    assert 'check_state' in event['kernels'] and 'integrate_euler' in event['kernels']
    state = sim.read('time', 'ncon', 'contact_dist')
    assert state['time'].item() == np.float32(source.opt.timestep)
    assert state['ncon'].item() == 1 and state['contact_dist'][0, 0] == -.0625


def measure(key):
    if key == 'segments':
        return segmented()
    if '/' in key:
        name, size = key.split('/')
        return benchmark(name, int(size))
    return original(key)


CASES = ('humanoid', 'mujoco_humanoid', 'rk4', 'segments',
         *(f'{name}/{size}' for name in MODELS for size in (128, 1024)))


@pytest.mark.usefixtures('enable_fusion')
@pytest.mark.parametrize('key', CASES)
def test_measure(key):
    """Whole step, the group kernels it falls back to (bitwise against the step), and the per-segment route."""
    if key == 'mujoco_humanoid' and not Path(XML).is_file():
        pytest.skip(f'needs {XML} of the MuJoCo source tree')
    assert measure(key)


@pytest.mark.usefixtures('enable_fusion')
def test_fused_properties():
    with harness_path():
        from tests.support.mujoco_reference import props

        checks = 'momentum,determinism,unbatched,permutation,split,nonan'
        assert props.main(['--device', 'trn', '--only', checks]) == 0
    assert launcher.last_run()['path'] == 'step'


def machine():
    from neuron_sim.runtime import device as _device

    info = _device.topology()
    assert info['visible'] == info['cores_per_chip'], f'need one full Trainium2 chip: {info}'
    total = ctypes.c_uint32()
    assert ctypes.CDLL('libnrt.so').nrt_get_total_vnc_count(ctypes.byref(total)) == 0
    chips, remainder = divmod(total.value, info['cores_per_chip'])
    assert chips and not remainder
    return dict(info, machine=machine_facts.product_name(),
                chips=chips, logical_cores=total.value, allocation=machine_facts.visible_cores())


def exercise_io(sim, size):
    ids = [size - 1, 0, size // 2, 127, 128, size // 2]
    values = np.arange(len(ids), dtype=np.float32)
    sim.write(ids, time=values)
    expected = np.zeros(size, dtype=np.float32)
    expected[ids] = values
    np.testing.assert_array_equal(sim.read('time', env_ids=ids)['time'], expected[ids])
    before = sim.read('qvel')['qvel']
    before[-1] = 0.001
    sim.write([size - 1], qvel=before[-1:])
    np.testing.assert_array_equal(sim.read('qvel')['qvel'], before)
    with pytest.raises(IndexError):
        sim.read('time', env_ids=[size])
    return sim.read('time')['time'].tolist()


def parallel_step(sim, cores):
    from neuron_sim.runtime import device as _device

    runtime, session = _device._runtime()
    execute = type(session).execute
    ready = Barrier(cores, timeout=30)
    calls = []

    def observe(instance, handle, inputs, outputs):
        calls.append(handle.core_id)
        ready.wait()
        return execute(instance, handle, inputs, outputs)

    with patch.object(type(session), 'execute', observe), \
            patch.object(runtime.NrtpyTensor, 'numpy', side_effect=AssertionError('step read HBM')):
        sim.step()
    return sorted(calls)


def resource_trace(kernel, folder):
    return compile_neff(kernel, folder)


def measure_shard(source, size, cores, reference):
    from neuron_sim.runtime import device as _device
    from neuron_sim.runtime.fused import fused_step

    global compile_neff
    compile_neff = _device._compile_neff
    with launcher.shards(cores):
        sim = Sim(source, size, device='trn')
    fields = fused_step.build(sim._model).writes
    row = dict(cores=cores, size=size, fields=len(fields))
    if size != 1024:
        row['times'] = exercise_io(sim, size)
    velocity = sim.read('qvel')['qvel']
    velocity[:, 0] = np.arange(size, dtype=np.float32) / 16384
    sim.write(qvel=velocity)
    if size == 1024 and cores == 1:
        with patch.object(_device, '_compile_neff', resource_trace):
            sim.step()
    else:
        sim.step()
    if size == 1024:
        row['calls'] = parallel_step(sim, cores)
    else:
        sim.step()
    report = sim.accounting()
    assert report['host_copies'] == 0 and report['chip_fraction']['segments'] == 1
    if cores == 1:
        assert 'cores' not in report
    else:
        row['per_core'] = report['cores']
    row['rows'] = [event['nenv'] for event in report['launches']]
    actual = sim.read(*fields)
    if reference is not None:
        identical(reference, actual, fields)
    if size == 1024:
        samples = []
        for _ in range(9):
            start = perf_counter_ns()
            sim.step()
            samples.append((perf_counter_ns() - start) / 1000)
        row.update(samples_us=samples, median_us=median(samples))
    return row, actual


def run():
    info = machine()
    source = validation('humanoid')
    source.opt.iterations, source.opt.ls_iterations = 1, 3
    rows = []
    for size in (1024, 1021):
        reference = None
        for cores in (1, 2, 4, 8):
            if cores > info['visible'] or (size != 1024 and cores not in (1, info['visible'])):
                continue
            with plan.fused():
                row, actual = measure_shard(source, size, cores, reference)
            if reference is None:
                reference = actual
            rows.append(row)
    sys.stdout.write('RESULT ' + json.dumps(dict(info, rows=rows)) + '\n')
    sys.stdout.flush()


def release_cores():
    """Close this process's Neuron runtime so a child process can open the same NeuronCores.

    Earlier tests of this module run on the chip in this process, and the runtime they opened holds every
    visible core until it is closed: a child started at another LNC size is refused with "cores busy". After
    the reset the next chip call here reopens the runtime. Programs loaded before it are invalid, so the
    process-wide build cache is dropped with it; the Sims of earlier tests (their models keep their own
    loaded programs) are not used again.
    """
    import gc
    import warnings

    from neuron_sim.runtime import device as _device, executor

    nrtpy = sys.modules.get('nrtpy')
    if nrtpy is None or _device._runtime.cache_info().currsize == 0:
        return
    gc.collect()        # free the HBM tensors of finished tests while the runtime that owns them is open
    with executor._LOCK:
        executor._COMPILED.clear()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'nrtpy.reset', UserWarning)     # the invalidation it warns of is intended
        nrtpy.reset()
    _device._runtime.cache_clear()


@pytest.fixture(scope='module', params=(1, 2))
def result(request):
    allocation = os.environ.get('NEURON_RT_VISIBLE_CORES', '')
    assert os.environ.get('NEURON_LOGICAL_NC_CONFIG') == '1' and '-' in allocation, \
        'shard_test needs one whole Trainium2 chip (8 visible LNC=1 cores)'
    start, end = map(int, allocation.split('-'))
    assert start % 8 == 0 and end == start + 7, f'need 8 aligned LNC=1 cores, got {allocation}'
    lnc = request.param
    env = dict(os.environ, NEURON_LOGICAL_NC_CONFIG=str(lnc),
               NEURON_RT_VISIBLE_CORES=f'{start // lnc}-{end // lnc}')
    release_cores()
    with subprocess.Popen([sys.executable, '-c', 'from tests.chip.runtime.test_fused_step import run; run()'],
                          env=env, stdout=subprocess.PIPE, text=True) as process:
        report = None
        for line in process.stdout:
            if line.startswith('RESULT '):
                report = json.loads(line.removeprefix('RESULT '))
        assert process.wait() == 0 and report is not None
    assert report['lnc'] == lnc and report['visible'] == 8 // lnc
    return report


def test_bitwise_and_scaling(result):
    rows = [row for row in result['rows'] if row['size'] == 1024]
    assert [row['cores'] for row in rows] == ([1, 2, 4, 8] if result['lnc'] == 1 else [1, 2, 4])
    for row in rows:
        assert row['fields'] > 0 and row['median_us'] > 0
        assert row['rows'] == [128] * 8


def test_parallel_launches(result):
    for row in result['rows']:
        if row['size'] == 1024:
            assert row['calls'] == np.repeat(np.arange(row['cores']), 8 // row['cores']).tolist()


def test_accounting(result):
    for row in result['rows']:
        if row['cores'] == 1:
            assert 'per_core' not in row and len(row['rows']) == 8
            continue
        report = row['per_core']
        assert set(map(int, report)) == set(range(row['cores']))
        assert all(item['launches'] == 8 // row['cores'] and item['seconds'] > 0 for item in report.values())


def test_uneven(result):
    row = result['rows'][-1]
    assert row['size'] == 1021 and row['cores'] == result['visible']
    expected = [128] * 5 + [127] * 3 if row['cores'] == 8 else [128, 128] + [128, 127] * 3
    assert row['rows'] == expected


def test_cross_core_io(result):
    single, multi = result['rows'][-2:]
    assert single['times'] == multi['times']
    assert sum(multi['times']) == 13 and multi['times'][510] == 5


def execute_substeps(sim, count):
    from neuron_sim.runtime import device as _device
    from neuron_sim.runtime.fused import fused_step

    runtime, session = _device._runtime()
    original = type(session).execute
    calls = []

    def traced(instance, handle, inputs, outputs):
        calls.append(id(handle))
        return original(instance, handle, inputs, outputs)

    with patch.object(type(session), 'execute', traced), \
            patch.object(runtime.NrtpyTensor, 'numpy', side_effect=AssertionError('host read')):
        sim.step(count)
    record = sim.accounting()
    run = launcher.last_run()
    events = record['launches']
    assert len(calls) == len(events) == record['total_segments'] > 0
    assert record['chip_fraction']['segments'] == 1 and run['execution'] == 'chip'
    assert all(event['executed'] == 'chip' for event in events)
    assert run['path'] == 'step' and run['fallback_reason'] is None
    kernels = [event['kernel'] for event in events]
    assert kernels == [item['kernel'] for step in run['steps'] for item in step['launches']]
    assert kernels == ['fused_step'] * len(calls)
    width, unroll = plan.SUBSTEPS.get()
    if count % width:
        width, unroll = 1, False
    leaf = fused_step.build(sim._model, K=width, unroll=unroll)
    allocations = _device.last_allocations()
    assert [(row['kernel'], row['nenv']) for row in allocations] == [('fused_step', 128)]
    assert allocations[0]['sbuf_allocated'] == leaf.sbuf_allocated
    return dict(launches=len(calls), us=record['totals']['seconds'] * 1e6)


def measure_substeps(name):
    from neuron_sim.runtime import conv as _conv, device as _device
    from neuron_sim.runtime.fused import fused_step

    source = validation(name)
    source.opt.iterations, source.opt.ls_iterations = 1, 3
    sim = Sim(source, 128, device='trn')
    with plan.fused():
        fields = fused_step.build(sim._model).writes
    trace = Trace()
    rows = []
    for count in (1, 4, 16, 64):
        sim.reset()
        with patch.object(_device, '_compile_neff', trace.observe):
            with plan.fused():
                assert execute_substeps(sim, count)['launches'] == count
            expected = sim.read(*fields)
            sim.reset()
            with plan.fused() if count == 1 else plan.substeps(count):
                assert execute_substeps(sim, count)['launches'] == 1
                identical(expected, sim.read(*fields), fields)
                samples = [execute_substeps(sim, count)['us'] for _ in range(3)]
                assert execute_substeps(sim, 3 * count)['launches'] == 3
                kernel = fused_step.build(sim._model, K=count)
        assert 0 < kernel.sbuf_allocated <= _conv.CAPACITY
        row = dict(K=count, samples_us=samples, us_per_env_step=median(samples) / (128 * count),
                   fields=len(fields), sbuf_peak=kernel.sbuf_peak, sbuf_allocated=kernel.sbuf_allocated,
                   sbuf_estimate=kernel.sbuf_estimate, instructions=trace.counts[kernel.build_key],
                   emitted=kernel.instructions)
        rows.append(row)
    sim.reset()
    with plan.fused():
        assert execute_substeps(sim, 10)['launches'] == 10
    expected = sim.read(*fields)
    sim.reset()
    with plan.substeps(4):
        assert execute_substeps(sim, 10)['launches'] == 4
    identical(expected, sim.read(*fields), fields)
    return rows


@pytest.mark.parametrize('name', ['humanoid', 'boxstack'])
def test_chip_substeps(name):
    measure_substeps(name)
