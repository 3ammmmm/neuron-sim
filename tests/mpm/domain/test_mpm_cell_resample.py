"""Independent dense column transport and closed-form cell resampling checks.

The kernel cases exercise the same resident cell transaction in NKI and the trn2 instruction simulator.
"""

import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.domain.mpm_cell_resample.reference import Particles, Result, mpm_cell_resample
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture
def check(dtype):
    peak = 0.0

    def compare(actual, expected):
        nonlocal peak
        assert actual.dtype == dtype
        reference = np.asarray(expected, dtype=float)
        ratio = abs(actual.astype(float) - reference) / (16 * np.finfo(dtype).eps * (1 + abs(reference)))
        assert np.all(ratio <= 1), ratio.max()
        peak = max(peak, ratio.max(initial=0))

    yield compare


def scene(dtype, nenv=1):
    rng = np.random.default_rng(327)

    def real(*axes):
        return rng.uniform(0.1, 0.9, (nenv, 7, *axes)).astype(dtype)

    def batch(value):
        return np.repeat(np.array(value, dtype=np.int32)[None], nenv, axis=0)

    spacing = np.array([2, 0.5, 1.5], dtype=dtype)
    origin = np.array([1, -1, 3], dtype=dtype)
    cell = batch([[-1, 2, 0], [-1, 2, 0]])
    position = origin + spacing * (real(3) + cell[:, :1].astype(dtype))
    position[:, 5, 0] += spacing[0]
    position[:, 6] = np.nan
    phase = batch([0, 1, 0, 1, 0, 0, -1])
    history = real(2)
    history[:, 1:4:2] += 10
    particles = Particles(position, real(3) - dtype(0.5), real(), real(), phase, phase >= 0,
                          real(3, 3), real(3, 3) - dtype(0.5), history)
    slots = batch([[4, 0, 99], [6, 3, 1]])
    targets = rng.uniform(0.1, 0.9, (*slots.shape, 3)).astype(dtype)
    targets = origin + spacing * (targets + cell[:, :, None].astype(dtype))
    targets[:, 0, 2] = np.nan
    candidate = batch([[[4, 0, 2, 4], [2, -1, 4, -1], [99] * 4],
                       [[3, 1, -1, 1], [1, -1, -1, -1], [1, 3, 3, -1]]])
    return particles, dict(cell=cell, material=batch([0, 1]), count=batch([2, 3]), target_slot=slots,
                           target_position=targets, candidate=candidate, origin=origin, spacing=spacing)


def dense(check, particles, args, result, env, request, sources):
    size = args['count'][env, request]
    rows = env, request, slice(size)
    slots = args['target_slot'][rows]
    edges = args['candidate'][rows]
    target = args['target_position'][rows].astype(float)
    old = Particles(*(field[env, sources].astype(float) for field in particles))
    new = Particles(*(field[env, slots] for field in result.particles))
    displacement = target[:, None] - old.particle_position
    distance = np.linalg.norm(displacement / args['spacing'], axis=-1)
    support = np.array([[source in row for source in sources] for row in edges])
    matrix = support / (1 + distance**2)
    matrix /= matrix.sum(axis=0)
    expected = np.zeros_like(edges, dtype=float)
    for row, column in zip(*support.nonzero(), strict=True):
        first = list(edges[row]).index(sources[column])
        expected[row, first] = matrix[row, column]
    check(result.source_weight[rows], expected)
    np.testing.assert_array_equal(result.source_weight[rows][expected == 0], 0)
    np.testing.assert_array_equal(result.source_weight[env, request, size:], 0)
    np.testing.assert_array_equal(new.particle_position, target)
    np.testing.assert_array_equal(new.material, args['material'][env, request])
    assert new.particle_valid.all()
    mass = matrix @ old.particle_mass
    check(new.particle_mass, mass)
    check(new.volume, matrix @ old.volume)
    intensive = matrix * old.particle_mass / mass[:, None]
    for actual, source in zip(new[6:], old[6:], strict=True):
        check(actual, np.tensordot(intensive, source, axes=1))
    evaluated = old.particle_velocity + np.einsum('sij,tsj->tsi', old.affine, displacement)
    velocity = np.einsum('ts,tsi->ti', intensive, evaluated)
    momentum = old.particle_mass @ old.particle_velocity
    check(new.particle_velocity, velocity + (momentum - mass @ velocity) / mass.sum())
    check(new.particle_mass @ new.particle_velocity, momentum)
    check(new.particle_mass.sum(), old.particle_mass.sum())
    check(new.volume.sum(), old.volume.sum())


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_dense_transport(dtype, check, nenv):
    particles, args = scene(dtype, nenv)
    args['candidate'][1::2, 0, 1] = [0, 2, 0, -1]
    args['target_slot'][1::2, 1] = [1, 6, 3]
    for field in (*particles, *args.values()):
        field.flags.writeable = False
    result = mpm_cell_resample(particles, **args)
    assert not result.unhandled.any()
    np.testing.assert_array_equal(result.occupancy, args['count'])
    for env in range(nenv):
        dense(check, particles, args, result, env, 0, [0, 2, 4])
        dense(check, particles, args, result, env, 1, [1, 3])
    for new, old in zip(result.particles, particles, strict=True):
        assert not np.shares_memory(new, old)
        np.testing.assert_array_equal(new[:, 2], 0)
        np.testing.assert_array_equal(new[:, 5], old[:, 5])


@pytest.mark.parametrize('fault', ['capacity', 'duplicate', 'occupied', 'outside', 'unused', 'wrong_phase',
                                   'wrong_cell', 'missing', 'unsupported', 'negative', 'overflow', 'empty', 'zero',
                                   'slot_negative', 'slot_overflow'])
def test_atomic_failure(dtype, check, fault):
    particles, args = scene(dtype, 2)
    slots = args['target_slot'][0, 0]
    edges = args['candidate'][0, 0]
    if fault == 'capacity':
        args['count'][0, 0] = 4
    elif fault == 'zero':
        args['count'][0, 0] = 0
    elif fault == 'duplicate':
        slots[1] = slots[0]
    elif fault == 'occupied':
        slots[1] = 5
    elif fault in ('slot_negative', 'slot_overflow'):
        slots[1] = -1 if fault == 'slot_negative' else 7
    elif fault == 'outside':
        args['target_position'][0, 0, 1, 0] = args['origin'][0]
    elif fault == 'missing':
        edges[0, 1] = 2
    elif fault == 'unsupported':
        edges[1] = -1
    elif fault == 'empty':
        args['material'][0, 0] = 7
    else:
        edges[1, 1] = dict(unused=6, wrong_phase=1, wrong_cell=5, negative=-2, overflow=7)[fault]
    result = mpm_cell_resample(particles, **args)
    np.testing.assert_array_equal(result.unhandled, [[True, False], [False, False]])
    np.testing.assert_array_equal(result.occupancy, [[0 if fault == 'empty' else 3, 3], [2, 3]])
    np.testing.assert_array_equal(result.source_weight[0, 0], 0)
    for actual, original in zip(result.particles, particles, strict=True):
        np.testing.assert_array_equal(actual[0, [0, 2, 4, 5]], original[0, [0, 2, 4, 5]])
    dense(check, particles, args, result, 0, 1, [1, 3])
    dense(check, particles, args, result, 1, 0, [0, 2, 4])


@pytest.mark.parametrize('duplicate_group', [False, True])
def test_conflicting_requests(dtype, duplicate_group):
    particles, args = scene(dtype)
    if duplicate_group:
        for key in ('material', 'target_slot', 'target_position', 'candidate', 'count'):
            args[key][:, 1] = args[key][:, 0]
    else:
        args['target_slot'][0, 0, 1] = 6
    result = mpm_cell_resample(particles, **args)
    assert result.unhandled.all()
    np.testing.assert_array_equal(result.occupancy, [[3, 3 if duplicate_group else 2]])
    np.testing.assert_array_equal(result.source_weight, 0)
    for actual, original in zip(result.particles, particles, strict=True):
        np.testing.assert_array_equal(actual, original)


@pytest.mark.parametrize('capacity', [0, 7])
def test_empty_cell(dtype, capacity):
    particles, args = scene(dtype)
    particles = Particles(*(field[:, :capacity] for field in particles))
    particles.particle_valid.fill(False)
    args['candidate'] = args['candidate'][..., :0]
    result = mpm_cell_resample(particles, **args)
    assert result.unhandled.all()
    np.testing.assert_array_equal(result.occupancy, 0)
    assert result.source_weight.shape == args['candidate'].shape
    for actual, original in zip(result.particles, particles, strict=True):
        np.testing.assert_array_equal(actual, original)


def test_split_to_capacity_then_merge(dtype, check):
    particles, _ = scene(dtype)
    particles.particle_valid[:, 1:] = False
    particles.particle_position[:, 0] = 0.5
    particles = particles._replace(history=particles.history[..., 0])
    cell = np.zeros((1, 1, 3), dtype=int)
    material = np.array([[0]])
    slots = np.arange(7)[None, None, ::-1]
    target = np.full((1, 1, 7, 3), 0.5, dtype=dtype)
    target[..., 0] = np.arange(7) / 8
    split = mpm_cell_resample(particles, cell, material, np.array([[7]]), slots, target,
                              np.zeros((1, 1, 7, 1), dtype=int))
    assert not split.unhandled.any() and split.particles.particle_valid.all()
    np.testing.assert_array_equal(split.occupancy, [[7]])
    score = 1 / (1 + (np.arange(7) / 8 - 0.5)**2)
    check(split.source_weight.ravel(), score / score.sum())
    merged = mpm_cell_resample(split.particles, cell, material, np.array([[1]]), slots[..., :1],
                               particles.particle_position[:, None, :1], slots[:, :, None])
    assert not merged.unhandled.any()
    np.testing.assert_array_equal(merged.occupancy, [[1]])
    np.testing.assert_array_equal(merged.source_weight, 1)
    for new, old in zip(merged.particles, particles, strict=True):
        np.testing.assert_array_equal(new[:, :-1], 0)
        if old.dtype == dtype:
            check(new[:, -1], old[:, 0].astype(float))
        else:
            np.testing.assert_array_equal(new[:, -1], old[:, 0])


@pytest.mark.parametrize('slope', [0, 1])
def test_affine_cross_cells(dtype, check, slope):
    particles, _ = scene(dtype)
    particles = Particles(*(field[:, :2].copy() for field in particles))
    particles.material.fill(0)
    particles.particle_mass.fill(1)
    particles.volume.fill(2)
    particles.history.fill(3)
    particles.deformation_gradient[:] = np.eye(3)
    matrix = np.array([[1, 2, 0], [-1, 0, 1], [2, 0, -1]], dtype=dtype) * slope
    particles.affine[:] = matrix
    particles.particle_position[:] = [[0.25, 0.5, 0.5], [0.75, 0.5, 0.5]]
    particles.particle_velocity[:] = particles.particle_position @ matrix.T + 1
    for step, shift in enumerate([-2, 1, 1, 2]):
        particles.particle_position[..., 0] += shift
        particles.particle_velocity[:] += matrix[:, 0] * shift
        cell = np.floor(particles.particle_position[:, :1]).astype(int)
        target = np.full((1, 1, 2, 3), 0.5, dtype=dtype)
        target[0, 0, :, 1 + step % 2] = [0.125, 0.875]
        target += cell[..., None, :]
        result = mpm_cell_resample(particles, cell, np.array([[0]]), np.array([[2]]), np.array([[[1, 0]]]),
                                   target, np.array([[[[0, 1], [1, 0]]]]))
        assert not result.unhandled.any()
        np.testing.assert_array_equal(result.occupancy, [[2]])
        particles = result.particles
        expected = target[:, 0, ::-1]
        np.testing.assert_array_equal(particles.particle_position, expected)
        check(particles.particle_velocity, expected @ matrix.T + 1)
        check(particles.affine, matrix)
        check(particles.deformation_gradient, np.eye(3))
        check(particles.history, 3)
        check(particles.particle_mass, 1)
        check(particles.volume, 2)


def compare(actual, expected):
    peak = 0.
    for got, want in zip((*actual.particles, *actual[1:]), (*expected.particles, *expected[1:]), strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype
        if want.dtype != np.float32:
            np.testing.assert_array_equal(got, want)
            continue
        finite = np.isfinite(want)
        np.testing.assert_array_equal(got[~finite], want[~finite])
        reference = want[finite].astype(float)
        ratio = abs(got[finite].astype(float) - reference) / (16 * np.finfo(np.float32).eps * (1 + abs(reference)))
        assert np.all(ratio <= 1), ratio.max()
        peak = max(peak, ratio.max(initial=0))
    np.testing.assert_array_equal(actual.particles.particle_position, expected.particles.particle_position)
    np.testing.assert_array_equal(actual.source_weight[expected.source_weight == 0], 0)


@pytest.fixture(scope='module')
def kernel():
    from neuron_sim.mpm.domain.mpm_cell_resample import kernel as device
    from neuron_sim.runtime.conv import CAPACITY

    result = device.build(nparticle=7, nrequest=2, ntarget=3, ncandidate=4, nhistory=2)
    assert 0 < result.sbuf_peak <= CAPACITY
    return result


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    folders = {}

    def launch(program, inputs):
        from nki import _config

        from neuron_sim.runtime.conv import CAPACITY
        from tests.support import compiled as compiled_support

        if program.function not in folders:
            folder = tmp_path_factory.mktemp('resample')
            compile_trn2 = compiled_support.namespace()['compile_trn2']
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, outputs = compile_trn2(program.function, *inputs, artifacts_dir=str(folder),
                                             simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= CAPACITY
            assert report['instructions']['DMA'] == program.instructions['DMA']
            folders[program.function] = folder
            return outputs
        folder = folders[program.function]
        work = folder / 'sg00'
        graph, = work.glob('bir_debug.*after-hbm_usage*.json')
        driver = Path(find_spec('neuronxcc').origin).parent / 'starfish/bin/walrus_driver'
        paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]
        for name, port in zip(program.reads, inputs, strict=True):
            np.save(work / f'{name}.npy', port)
        for path in paths:
            path.unlink()
        subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                        '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={(work / "act_info.json").resolve()}'], cwd=work, check=True)
        return tuple(np.load(path) for path in paths)

    return launch


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def run(request, kernel, compiled, monkeypatch):
    from neuron_sim.mpm.domain.mpm_cell_resample import kernel as device

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    def check(particles, args, program=kernel):
        expected = mpm_cell_resample(particles, **args)
        _, data = device.bind(particles, **args)
        chunks = []
        for inputs in program.batches(data):
            if request.param == 'nki':
                outputs = program.simulate_batch(*inputs)
            else:
                outputs = compiled(program, inputs)
            assert len(outputs) == len(program.writes)
            assert all(field.shape[:2] == (128, 1) for field in outputs)
            chunks.append(outputs)
        assert len(chunks) == (data.nenv + 127) // 128
        values = []
        for name, parts in zip(program.writes, zip(*chunks, strict=True), strict=True):
            host = getattr(data, name)
            raw = np.concatenate(parts)[:data.nenv].reshape(host.shape)
            assert raw.dtype == (np.float32 if host.dtype == np.float32 else np.int32)
            if host.dtype == bool:
                assert np.isin(raw, [0, 1]).all()
            values.append(raw.astype(host.dtype, copy=False))
        actual = Result(Particles(*values[:9]), *values[9:])
        compare(actual, expected)
        return actual

    return check


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_transport(run, nenv):
    particles, args = scene(np.float32, nenv)
    result = run(particles, args)
    assert not result.unhandled.any()
    np.testing.assert_array_equal(result.occupancy, args['count'])
    for field in result.particles:
        np.testing.assert_array_equal(field[:, 2], 0)
    for original, updated in zip(particles, result.particles, strict=True):
        np.testing.assert_array_equal(updated[:, 5], original[:, 5])
    np.testing.assert_array_equal(result.source_weight[:, 0, 0, 3], 0)
    np.testing.assert_array_equal(result.source_weight[:, 0, 0, 1], 1)


@pytest.mark.parametrize('change', ['target', 'material', 'candidate'])
def test_runtime_change(run, change):
    particles, args = scene(np.float32, 7)
    before = run(particles, args)
    if change == 'target':
        args['target_position'][-1, 0, 0, 0] = -.75
    elif change == 'material':
        args['material'][-1, 0] = 8
        particles.material[-1, [0, 2, 4]] = 8
    else:
        args['candidate'][-1, 0, 1, 1] = 0
    after = run(particles, args)
    assert not after.unhandled.any()
    if change == 'material':
        np.testing.assert_array_equal(after.particles.material[-1, [0, 4]], 8)
    else:
        assert not np.array_equal(before.source_weight[-1], after.source_weight[-1])
    for old, new in zip(before.particles, after.particles, strict=True):
        np.testing.assert_array_equal(old[:-1], new[:-1])


def test_cross_phase(run):
    particles, args = scene(np.float32, 129)
    args['candidate'][128, 0, 0, 3] = 1
    result = run(particles, args)
    assert result.unhandled.sum() == 1 and result.unhandled[128, 0]
    np.testing.assert_array_equal(result.source_weight[128, 0], 0)
    assert result.occupancy[128, 0] == 3
    for old, new in zip(particles, result.particles, strict=True):
        np.testing.assert_array_equal(new[128, [0, 2, 4, 5]], old[128, [0, 2, 4, 5]])


def test_rejections(run):
    particles, args = scene(np.float32, 12)
    args['candidate'][0, 0, 0, 1] = -1
    args['candidate'][1, 0, 1] = -1
    args['candidate'][2, 0, 0, 3] = -2
    args['candidate'][3, 0, 0, 3] = 100
    args['target_slot'][4, 0, 0] = 1
    args['target_position'][5, 0, 0, 0] += 2
    args['count'][6:8, 0] = [0, 4]
    particles.volume[8, 0] = 0
    particles.particle_mass[9, 2] = -1
    args['target_slot'][10, 0, 0] = 0
    args['target_slot'][11, 0, 0] = 99
    result = run(particles, args)
    assert result.unhandled[:, 0].all() and not result.unhandled[:, 1].any()
    for old, new in zip(particles, result.particles, strict=True):
        np.testing.assert_array_equal(new[:, [0, 2, 4, 5]], old[:, [0, 2, 4, 5]])


def test_simultaneous_claims(run):
    particles, args = scene(np.float32, 3)
    args['target_slot'][:2, 0, 1] = 6
    args['candidate'][1, 0, 0, 3] = 1
    args['material'][2, 1] = 0
    result = run(particles, args)
    np.testing.assert_array_equal(result.unhandled, [[True, True], [True, False], [True, True]])
    for old, new in zip(particles, result.particles, strict=True):
        np.testing.assert_array_equal(new[[0, 2]], old[[0, 2]])


@pytest.mark.simulator
def test_split_merge(run):
    from neuron_sim.mpm.domain.mpm_cell_resample import kernel as device

    particles, _ = scene(np.float32)
    particles = particles._replace(history=particles.history[..., 0])
    particles.particle_valid[:, 1:] = False
    particles.particle_position[:, 0] = .5
    slots = np.arange(7, dtype=np.int32)[None, None, ::-1]
    target = np.full((1, 1, 7, 3), .5, np.float32)
    target[..., 0] = np.arange(7) / 8
    args = dict(cell=np.zeros((1, 1, 3), np.int32), material=np.array([[0]]), count=np.array([[7]]),
                target_slot=slots, target_position=target, candidate=np.zeros((1, 1, 7, 1), np.int32))
    split = run(particles, args, device.build(nparticle=7, nrequest=1, ntarget=7, ncandidate=1))
    assert split.particles.particle_valid.all()
    np.testing.assert_array_equal(split.particles.history, np.broadcast_to(particles.history[:, :1], (1, 7)))
    args.update(count=np.array([[1]]), target_slot=slots[..., :1], target_position=target[:, :, 4:5],
                candidate=slots[:, :, None])
    merged = run(split.particles, args, device.build(nparticle=7, nrequest=1, ntarget=1, ncandidate=7))
    np.testing.assert_array_equal(merged.source_weight, 1)
    for field in merged.particles:
        np.testing.assert_array_equal(field[:, :-1], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('tail', [(), (2,), (3, 3)])
def test_operator_history_shapes(monkeypatch, tail):
    from neuron_sim import ops
    from neuron_sim.mpm.domain.mpm_cell_resample import kernel as device

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    particles, args = scene(np.float32, 7)
    history = np.random.default_rng(41).uniform(.1, .9, (7, 7, *tail)).astype(np.float32)
    particles = particles._replace(history=history)
    spec, _ = device.bind(particles, **args)
    assert spec.nhistory == max(1, int(np.prod(tail)))
    expected = mpm_cell_resample(particles, **args)
    outputs = ops.run('mpm_cell_resample', particles, device='simulator', **args)
    actual = Result(Particles(*(outputs[name] for name in device.PARTICLE)),
                    *(outputs[name] for name in device.BINDING.writes[9:]))
    assert actual.particles.history.shape == history.shape
    compare(actual, expected)


def test_cross_cells(run):
    particles, args = scene(np.float32)
    matrix = np.array([[1, 2, 0], [-1, 0, 1], [2, 0, -1]], np.float32)
    particles.affine[:] = matrix
    particles.particle_valid[:] = False
    particles.particle_valid[:, :4] = True
    particles.particle_position[:, :4] = [[.25, .5, .5], [.25, .5, .5], [.75, .5, .5], [.75, .5, .5]]
    particles.particle_mass.fill(1)
    particles.particle_velocity[:, :4] = particles.particle_position[:, :4] @ matrix.T + 1
    args.update(origin=(0, 0, 0), spacing=1)
    args['count'][:] = 2
    args['target_slot'][0, :, :2] = [[2, 0], [3, 1]]
    args['candidate'][0, :, :2, :2] = [[[0, 2], [2, 0]], [[1, 3], [3, 1]]]
    args['candidate'][0, :, :2, 2:] = -1
    location = 0
    for step, shift in enumerate([-2, 1, 1, 2]):
        location += shift
        particles.particle_position[:, :4, 0] += shift
        particles.particle_velocity[:, :4] += matrix[:, 0] * shift
        args['cell'][:] = [location, 0, 0]
        args['target_position'][:, :, :2] = [location + .5, .5, .5]
        args['target_position'][:, :, :2, 1 + step % 2] = [.125, .875]
        result = run(particles, args)
        assert not result.unhandled.any()
        particles = result.particles
        expected = particles.particle_position[:, :4] @ matrix.T + 1
        bound = 16 * np.finfo(np.float32).eps * (1 + abs(expected))
        assert np.all(abs(particles.particle_velocity[:, :4] - expected) <= bound)
