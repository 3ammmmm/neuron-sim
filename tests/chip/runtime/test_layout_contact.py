import json
from collections import Counter
from pathlib import Path
from statistics import median
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.assets import asset
from neuron_sim.runtime import launcher, loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support import fixtures as testing
from tests.support import segment_chip_measure as chip_measure
from tests.support.chip_probe import ENGINES, SIZES, Probe
from tests.runtime.fused.test_fused_collision import CASES as COLLISION_CASES, FIELDS, XML, compare, frame, scene
from tests.support.cases import hfield_sequence as terrain
from tests.support.frame_scoring import CONTACT, STATE
from tests.support.extension_case_runner import check_step

pytestmark = pytest.mark.chip

SEGMENTS = ('contact_assemble', 'fused_collision')


def measure(name, repeats):
    from neuron_sim.runtime import conv as _conv, device as _device
    from tests.support import kernel_contract_checks as _testing

    source, model = scene(name)
    layout = make_contact_layout(model)
    registry = json.loads(asset('index.json').read_text())['models']
    result = dict(xml=XML if name == 'mujoco_humanoid' else registry[name][0], pairs=layout.npair,
                  candidates=layout.ncand, capacity=layout.ncon_max, runs={}, leaves={})
    compile_neff = _device._compile_neff

    def observe(kernel, folder):
        compiled = compile_neff(kernel, folder)
        path, = (Path(folder) / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
        function, = json.loads(path.read_text())['functions']
        counts = Counter(dict.fromkeys(ENGINES.values(), 0))
        for block in function['blocks']:
            counts.update(ENGINES.get(op['engine'], op['engine']) for op in block['instructions'])
        assert 0 < kernel.sbuf_allocated <= _conv.CAPACITY
        assert 0 < kernel.live_peak <= _conv.CAPACITY
        leaves.append(dict(kernel=kernel.segment, regions=kernel.regions, logical_peak=kernel.live_peak,
                           sbuf_bytes_per_partition=kernel.sbuf_allocated, instructions=dict(counts),
                           neff_bytes=(Path(folder) / 'kernel.neff').stat().st_size))
        return compiled

    for size in SIZES:
        data = frame(name, source, model, size)
        row = result['runs'][str(size)] = dict(batches=size // 128)
        outputs = []
        for segment in SEGMENTS:
            leaves = result['leaves'].setdefault(segment, [])
            known = len(leaves)
            view = _testing.resident_view(model, data)
            with patch.object(_device, '_compile_neff', observe):
                view._data = launcher.run_segment(model, view._data, segment, device='trn')
            # A batch count that compiles again adds its own leaves; otherwise the leaves of the first size run.
            current = leaves[known:] or leaves
            order = [(leaf['kernel'], batch) for leaf in current for batch in range(size // 128)]
            times = []
            for _ in range(repeats):
                view._data = launcher.run_segment(model, view._data, segment, device='trn')
                record = launcher.last_run()
                assert record['execution'] == 'chip' and not record['uploads']
                events = record['launches']
                assert [(event['kernel'], event['batch']) for event in events] == order
                times.append(sum(event['seconds'] for event in events) * 1e6)
            outputs.append(view.read(*FIELDS))
            row[segment] = dict(launches=len(events), leaves_per_batch=len(current), median_us=median(times),
                                samples=repeats)
        row.update(compare(name, source, data, outputs))
        assert row['fused_collision']['launches'] == size // 128
    return result


@pytest.mark.parametrize('name', COLLISION_CASES)
def test_fused_collision_segment(name):
    """fused_collision as its own trainium segment, bitwise against contact_assemble, one launch per 128 rows."""
    result = measure(name, 3)
    assert set(result['runs']) == {str(size) for size in SIZES}
    assert set(result['leaves']) == set(SEGMENTS)


def report(models):
    return dict(target='trn2', G=1, physical_batch=128, models=models,
                order=list(SEGMENTS), simulation_envs=7,
                timing='Median sum of blocking session.execute times per warm step; excludes Sim I/O.',
                resources='Post-coloring BIR counts and allocated SB union; peaks in bytes per partition.',
                split='No fused splits. Original MuJoCo humanoid streams 273 > 256 candidates; sensor and convex '
                      'exceed the original 16384-instruction multi-region build budget. Batches are independent.',
                comparison='Bitwise by output field. kernel_errors: match_contacts against same-frame rounded C '
                           'with replay, in order [contact_assemble, fused_collision].')


MODEL = 'primitives'
NARROW_PRIM_SEGMENTS = tuple('narrowphase_' + family for family in (
    'plane_sphere', 'plane_capsule', 'plane_ellipsoid', 'plane_cylinder',
    'sphere_sphere', 'sphere_capsule', 'capsule_capsule',
))
SOURCES = dict(
    instructions='Static BIR after coloring_allocator_sb, per launch; not hardware busy cycles.',
    sbuf_bytes_per_partition='Union of non-runtime SB address intervals in the same compiler dump.',
    build_sbuf_bytes_per_partition='Declared Context slots plus one 512 B identity for transpose kernels.',
    runs='Warm resident blocking session.execute; fixed_us: median of 1000 time <- time launches.',
    measurement='tests.support.segment_chip_measure.measure, ResidentAdapter; diagnostic only, not signed tolerances.',
)


def compile_probe(segment):
    from tests.support import kernel_contract_checks as _testing

    model = loader.put_model(testing.model(MODEL))
    module = _testing._module(segment)
    assert module.tables(model) is not None
    with patch.dict(ENGINES, Unassigned='Unassigned'):
        return Probe(module.build(model, G=1))


def inputs(size):
    source = testing.model(MODEL)
    states = testing.staged(source, testing.states(source, size, 121), 'mj_kinematics')
    model = loader.put_model(source)
    data = loader.put_data(source, states, model, np.float32)
    data.pair_hit.fill(True)
    data.cand_dist.fill(1e9)
    return model, data


def check_resident(probe, size):
    from tests.support import kernel_contract_checks as _testing

    kernel = probe.kernel
    model, data = inputs(size)

    def once():
        probe.view = _testing.resident_view(model, data)
        assert len(probe.launch()) == size // 128
        return probe.view.read(*kernel.writes)

    first = once()
    second = once()
    for name, values in first.items():
        assert values.shape == getattr(data, name).shape
        assert np.isfinite(values).all(), name
        assert values.tobytes() == second[name].tobytes(), name
    family = kernel.segment.removeprefix('narrowphase_')
    slots = next(entry.slots for entry in make_contact_layout(model).families if entry.name == family)
    changed = np.zeros_like(data.cand_dist, dtype=bool)
    changed[:, slots] = True
    np.testing.assert_array_equal(first['cand_dist'] != data.cand_dist, changed)


def benchmark(probe, size, baseline):
    check_resident(probe, size)
    batches = size // 128
    steps = [probe.launch() for _ in range(1000 // batches)]
    times = [duration for step in steps for duration in step]
    launch = median(times)
    return dict(launches=len(times), launches_per_step=batches, median_launch_us=launch,
                fixed_us=baseline, fixed_fraction=baseline / launch, us_per_env_step=median(map(sum, steps)) / size)


@pytest.fixture(scope='module', params=NARROW_PRIM_SEGMENTS)
def probe(request):
    return compile_probe(request.param)


@pytest.mark.parametrize('size', SIZES)
def test_resident(probe, size):
    check_resident(probe, size)


def test_sphere_tangency_across_batches():
    from tests.support import kernel_contract_checks as _testing

    source = mujoco.MjModel.from_xml_string('''
        <mujoco><worldbody>
          <geom type="sphere" size="0.125"/>
          <body><freejoint/><geom type="sphere" size="0.09375"/></body>
        </worldbody></mujoco>''')
    model = loader.put_model(source)
    gaps = np.resize(np.array([0., -2.**-20, 2.**-20], np.float32), 129)
    states = []
    for gap in gaps:
        state = mujoco.MjData(source)
        state.qpos[0] = 7 / 32 + gap
        mujoco.mj_kinematics(source, state)
        states.append(state)
    data = loader.put_data(source, states, model, np.float32)
    result = launcher.run_segment(model, data, 'narrowphase_sphere_sphere', device='trn')
    assert launcher.last_run()['executed'] == 'chip'
    actual = _testing.resident_view(model, result).read('cand_dist', 'ncon')
    np.testing.assert_array_equal(actual['cand_dist'][:, 0], gaps)
    np.testing.assert_array_equal(actual['ncon'], gaps < 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@chip_measure.harness_path()
def test_contact_set(probe, dtype):
    from tests.support import kernel_contract_checks as _testing

    segment = probe.kernel.segment
    family = chip_measure.segments.get(segment).contact
    source = testing.model(MODEL)
    state = mujoco.MjData(source)
    left, right = family.split('_')

    def place(name, position):
        body = source.geom(name).bodyid[0]
        start = source.jnt_qposadr[source.body_jntadr[body]]
        state.qpos[start:start + 3] = position

    if left == 'plane':
        place(right + '0', (0, 0, .04))
    else:
        place(left + '0', (0, 0, 2))
        place(right + '1', (.03, .075, 2.01))
    mujoco.mj_kinematics(source, state)
    model = loader.put_model(source)
    data = loader.put_data(source, [state], model, dtype)
    data.pair_hit.fill(True)
    data.cand_dist.fill(1e9)
    state.geom_xpos[:] = data.geom_xpos[0]
    state.geom_xmat[:] = data.geom_xmat[0].reshape(-1, 9)
    mujoco.mj_collision(source, state)
    expected = chip_measure.mjref.contacts(source, state)
    assert len(expected['geom']) > 0
    metrics = chip_measure.metrics
    if dtype == np.float32:
        probe.view = _testing.resident_view(model, data)
        probe.launch()
        got = probe.view.read(*probe.kernel.writes)
        replay = [metrics.replay32_source(source, state.geom_xpos, state.geom_xmat, expected)]
        level = 'kernel'
    else:
        got = loader.get_data(model, launcher.run_segment(model, data, segment, device='reference'))
        replay = None
        level = 'float64'
    assert got['ncon'][0] > 0
    key = chip_measure.segments.tolerance_key(chip_measure.segments.get(segment), mjm=source)
    match = metrics.match_contacts(source, [expected], got, key, metrics.Tolerances.load(), level, dtype,
                                   family=family, replay=replay)
    failures = [item.line() for item in match.results if not item.ok]
    assert not failures, '\n'.join(failures)


def test_capsule_arm_blocks():
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    module = _testing._module('narrowphase_capsule_capsule')
    model = loader.put_model(testing.model('arm'))
    single, double = (module.build(model, G=group) for group in (1, 2))
    assert double.sbuf_peak == single.sbuf_peak
    assert double.instructions == {name: 2 * count for name, count in single.instructions.items()}
    assert all(shape[1] == 2 for shape in double.shapes)
    with pytest.raises(_conv.CapacityError, match='G=4:'):
        module.build(model, G=4)


LEVELS = ('3', '4')


def path(folder, level):
    return folder / f'hfield_l{level}.json'


def write_reports(folder, cases):
    for level in LEVELS:
        report = dict(capability='hfield', level=level, device='trn', nenv=terrain.NENV,
                      required_segments=terrain.REQUIRED, cases=cases[level])
        path(folder, level).write_text(json.dumps(report, allow_nan=False, indent=2) + '\n')


def measure_reports(folder):
    cases = {level: {} for level in LEVELS}
    for family in terrain.SHAPES:
        for level, case in terrain.run(family):
            cases[level][family] = case
    write_reports(folder, cases)


def load(folder, level):
    report = json.loads(path(folder, level).read_text())
    assert report['level'] == level and report['device'] == 'trn' and report['capability'] == 'hfield'
    assert report['nenv'] == terrain.NENV and tuple(report['required_segments']) == terrain.REQUIRED
    assert set(report['cases']) == set(terrain.SHAPES), 'missing terrain family'
    return report['cases']


def restore(frame):
    entry = {name: np.array(frame['entry'][name], np.float32) for name in STATE}
    got = {name: np.array(frame['commit'][name], np.float32) for name in STATE}
    for name in CONTACT:
        dtype = np.int32 if name in ('contact_geom', 'contact_dim') else np.float32
        got[name] = np.array(frame['contact'][name], dtype)[:, None]
    for name in ('qacc', 'qfrc_constraint'):
        got[name] = np.array(frame[name], np.float32)
    got['efc_force'] = np.array(frame['efc_force'], np.float32)[:, None]
    got['efc_active'] = got['contact_dist'] < 0
    return entry, got


def verify(family, level, case):
    model, inputs = terrain.scene(family, terrain.NENV)
    layout = make_contact_layout(loader.put_model(model))
    assert case['geom_type'] == model.geom_type.tolist() and case['pair'] == layout.pair_geom.tolist()
    assert case['ncand'] == layout.ncand and case['warmup_allocations']['bytes'] > 0
    np.testing.assert_array_equal(np.ravel(case['elevation']), model.hfield_data)
    frames = case['frames']
    assert [step_frame['index'] for step_frame in frames] == list(range(terrain.FRAMES))
    for step_frame in frames:
        check_step(step_frame['sample'], terrain.NENV, terrain.REQUIRED)
        steps = step_frame['sample']['plan']['steps']
        assert tuple(step['segment'] for step in steps if step['segment'] in terrain.REQUIRED) == terrain.REQUIRED
        collision = next(step for step in steps if step['segment'] == 'contact_assemble')
        regions = [region for event in collision['launches'] for region in event['kernel'].split('+')]
        assert regions == ['broadphase', 'narrowphase_hfield_' + family, 'contact_compact']
        assert len(step_frame['candidate']) == terrain.NENV
        assert all(0 <= slot < layout.ncand for slot in step_frame['candidate'])
        assert set(step_frame['ratios']) == {'contact', 'solve', 'independent', 'replay'}
        for group in ('contact', 'solve', 'replay'):
            assert step_frame['ratios'][group] and all(0 <= ratio <= 1 for ratio in step_frame['ratios'][group].values())
    trajectory = list(map(restore, frames))
    for name, value in inputs.items():
        np.testing.assert_array_equal(trajectory[0][0][name], value)
    for name in ('time', 'qacc_warmstart'):
        np.testing.assert_array_equal(trajectory[0][0][name], 0)
    terrain.score(model, family, level, trajectory)


def test_public_steps(tmp_path):
    measure_reports(tmp_path)
    for level in LEVELS:
        for family, case in load(tmp_path, level).items():
            verify(family, level, case)
