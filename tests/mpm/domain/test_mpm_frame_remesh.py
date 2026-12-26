"""Independent world-node quadrature for frame changes and slot reuse.

The kernel cases replay one physical graph across changing frames, slot claims and batch boundaries.
"""

import subprocess
from importlib.util import find_spec
from inspect import signature
from pathlib import Path

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.mpm.domain.mpm_frame_remesh import static as schema
from neuron_sim.mpm.domain.mpm_frame_remesh import reference as remesh
from neuron_sim.mpm.domain.mpm_frame_remesh import reference as numpy_ref
from neuron_sim.mpm.domain.mpm_cell_resample.reference import Particles
from neuron_sim.mpm.domain.mpm_moving_grid.reference import Frame
from tests.support.chip_probe import resources

SHAPE = (5, 6, 4)
NODES = np.array(list(np.ndindex(SHAPE)), float)
CORNERS = np.array(list(np.ndindex(2, 2, 2)), float)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _rotation(quat):
    unit = quat.astype(float)
    unit /= np.linalg.norm(unit)
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, unit)
    return matrix.reshape(3, 3)


def _case(dtype, size=1, mode='spin'):
    rng = np.random.default_rng(87)

    def batch(value, kind=dtype):
        return np.repeat(np.array(value, kind)[None], size, axis=0)

    def frame(old):
        quat = batch([1, 0, 0, 0])
        speed = batch([0, 0, 0])
        omega = speed.copy()
        if mode != 'static':
            speed[:] = rng.uniform(-0.125, 0.125, speed.shape)
        if mode == 'spin':
            sample = rng.normal(size=quat.shape)
            quat[:] = sample / np.linalg.norm(sample, axis=1, keepdims=True)
            omega[:] = rng.uniform(-0.0625, 0.0625, speed.shape)
        origin = batch([0.5, 0.5, 0.5])
        if not old:
            origin -= np.array([_rotation(row) @ [2, 2, 1.5] for row in quat])
        return Frame(origin, quat, speed, omega)

    previous, current = frame(True), frame(False)
    position = batch([[-0.125, 0.0625, 0.125], [0.125, -0.125, 0], [np.nan] * 3])
    mass = batch([0.125, 0.375, 0])
    velocity = rng.uniform(-0.25, 0.25, position.shape).astype(dtype)
    affine = rng.uniform(-0.25, 0.25, (*position.shape, 3)).astype(dtype)
    particles = Particles(position, velocity, mass, batch([1, 2, 0]), batch([4, 4, -1], np.int32), mass > 0,
                          batch([np.eye(3)] * 3), affine, batch([[7, 2], [7, 2], [91, 92]]))
    return dict(particles=particles, particle_id=batch([30, 10, -1], np.int32),
                particle_fraction=batch([0.25, 0.75, 0]), history_valid=mass > 0, frame=previous, current=current,
                cell=batch([[0, 0, 0]], np.int32), material=batch([4], np.int32), survivors=batch([1], np.int32),
                parent_id=batch([10], np.int32), count=batch([2], np.int32), fraction=batch([[0.25, 0.75]]),
                offset=batch([[[0.25, 0, -0.125], [0, 0.125, 0.125]]]), spacing=1, grid_shape=SHAPE)


def _frame(data, name, row):
    origin, quat, speed, omega = (field[row].astype(float) for field in data[name])
    return origin, _rotation(quat), speed, omega


def _sources(data, row):
    origin, rotation, speed, omega = _frame(data, 'frame', row)
    particles = data['particles']
    result = {}
    for slot in (0, 1):
        arm = rotation @ particles.particle_position[row, slot]
        velocity = speed + np.cross(omega, arm) + rotation @ particles.particle_velocity[row, slot]
        slope = rotation @ particles.affine[row, slot] @ rotation.T + np.cross(omega, np.eye(3)).T
        result[slot] = float(particles.particle_mass[row, slot]), origin + arm, velocity, slope
    return result


def _reference(data, row, sources):
    fields = sources.copy()
    if data['survivors'][row, 0] == 1:
        mass = np.zeros(8)
        momentum = np.zeros((8, 3))
        for amount, point, velocity, slope in sources.values():
            weight = amount * np.prod(1 - abs(CORNERS - point), axis=1)
            mass += weight
            momentum += weight[:, None] * (velocity + (CORNERS - point) @ slope.T)
        center = mass @ CORNERS / mass.sum()
        delta = CORNERS - center
        slope = (momentum.T @ delta) / (mass @ delta**2)
        fields = {1: (mass.sum(), center, momentum.sum(axis=0) / mass.sum(), slope)}
    if data['count'][row, 0]:
        amount, point, velocity, slope = fields[1]
        shares = data['fraction'][row, 0].astype(float)
        offsets = data['offset'][row, 0].astype(float)
        for index, slot in enumerate((1, 0 if len(fields) == 1 else 2)):
            arm = offsets[index] - shares @ offsets
            fields[slot] = amount * shares[index], point + arm, velocity + slope @ arm, slope
    return fields


def _verify(data, result, row, check):
    sources = _sources(data, row)
    fields = _reference(data, row, sources)
    origin, rotation, speed, omega = _frame(data, 'current', row)
    nodes = origin + NODES @ rotation.T
    transport = speed + np.cross(omega, nodes - origin)
    mass = np.zeros(len(nodes))
    momentum = np.zeros_like(nodes)
    weights = {}
    valid = np.isin(np.arange(3), list(fields))
    assert_array_equal(result.world.particle_valid[row], valid)
    assert_array_equal(result.transfer.updated[row], valid)
    for slot, (amount, point, velocity, slope) in fields.items():
        where = row, slot
        check(result.world.particle_mass[where], amount)
        check(result.world.particle_position[where], point)
        check(result.world.particle_velocity[where], velocity)
        check(result.world.affine[where], slope)
        local = result.particles
        check(local.particle_position[where], (point - origin) @ rotation)
        check(local.particle_velocity[where], (velocity - speed - np.cross(omega, point - origin)) @ rotation)
        check(local.affine[where], rotation.T @ (slope - np.cross(omega, np.eye(3)).T) @ rotation)
        distance = abs((nodes - point) @ rotation)
        basis = np.where(distance < 0.5, 0.75 - distance**2, 0.5 * np.maximum(1.5 - distance, 0)**2)
        weights[slot] = basis.prod(axis=1)
        mass += amount * weights[slot]
        momentum += amount * weights[slot][:, None] * (velocity + (nodes - point) @ slope.T)
    check(result.transfer.grid_mass[row], mass)
    check(result.transfer.grid_momentum[row], (momentum - mass[:, None] * transport) @ rotation)
    expected = sum(amount * velocity for amount, _, velocity, _ in sources.values())
    check(result.world.particle_mass[row, valid] @ result.world.particle_velocity[row, valid], expected)
    dtype = result.transfer.grid_mass.dtype
    relative = result.transfer.grid_momentum[row].sum(axis=0) @ rotation.T.astype(dtype)
    check(relative + result.transfer.grid_mass[row] @ transport.astype(dtype), expected)
    grid = np.divide(momentum, mass[:, None], out=np.zeros_like(momentum), where=mass[:, None] > 0)
    for slot, weight in weights.items():
        check(result.transfer.particle_velocity_new[row, slot], weight @ grid)
        moment = grid.T @ (weight[:, None] * (nodes - fields[slot][1]))
        check(result.transfer.particle_affine_new[row, slot], 4 * moment)


@pytest.mark.parametrize('mode,size', [('static', 1), ('translation', 7), ('spin', 129)])
def test_reference_world_transfer(dtype, mode, size):
    data = _case(dtype, size, mode)
    data['survivors'][1::2] = 2
    data['count'][2::3] = 0
    result = remesh.run(**data)
    assert_array_equal(result.committed, True)
    ratios = []

    def check(actual, expected):
        assert actual.dtype == dtype
        ratio = abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + abs(expected)))
        ratios.append(np.max(ratio))
        assert ratios[-1] <= 1, (actual, expected, ratios[-1])

    for row in range(size):
        _verify(data, result, row, check)


def test_reuse_and_binding(dtype):
    data = _case(dtype)
    assert remesh.BINDING is schema.BINDING
    assert tuple(signature(remesh.run).parameters) == schema.BINDING.reads
    assert remesh.Result._fields == schema.BINDING.writes
    result = remesh.run(**data)
    assert_array_equal(result.target_slot, [[1, 1, -1]])
    assert_array_equal(result.retired, [[True, False, False]])
    assert_array_equal(result.child_slot, [[[1, 0]]])
    assert_array_equal(result.particle_id, [[31, 10, -1]])
    assert_array_equal(result.particle_fraction, [[0.625, 0.625, 0]])
    assert_array_equal(result.particles.volume, [[2.25, 0.75, 0]])
    assert_array_equal(result.history_valid, [[True, True, False]])
    assert_array_equal(result.particles.history[0, :2], [[7, 2], [7, 2]])
    assert_array_equal(data['particle_id'], [[30, 10, -1]])
    for before, after in zip(data['particles'], result.particles, strict=True):
        assert not np.shares_memory(before, after)


@pytest.mark.parametrize('failure', ['conflict', 'invalid', 'retired', 'capacity', 'fraction', 'overflow'])
def test_atomic_abort(dtype, failure):
    data = _case(dtype, 7)
    if failure == 'conflict':
        data['particles'].history[3, 0] = 9
    elif failure == 'invalid':
        data['history_valid'][3, 0] = False
    elif failure == 'retired':
        data['parent_id'][3] = 30
    elif failure == 'capacity':
        data['survivors'][3] = 2
        data['particles'].particle_valid[3, 2] = True
        data['particles'].particle_position[3, 2] = 0
        data['particles'].particle_mass[3, 2] = 1
        data['particles'].material[3, 2] = 5
        data['particle_id'][3, 2] = 8
    elif failure == 'fraction':
        data['fraction'][3] = 0
    else:
        data['particle_id'][3, 0] = np.iinfo(np.int32).max
    result = remesh.run(**data)
    assert_array_equal(result.committed, np.arange(7) != 3)
    for before, after in zip(data['particles'], result.particles, strict=True):
        assert_array_equal(before[3], after[3])
    for name in ('particle_id', 'particle_fraction', 'history_valid'):
        assert_array_equal(getattr(result, name)[3], data[name][3])
    assert_array_equal(result.target_slot[3], [0, 1, 2 if failure == 'capacity' else -1])
    assert_array_equal(result.retired[3], False)
    assert_array_equal(result.child_slot[3], -1)
    assert_array_equal(result.transfer.updated[3], False)
    assert_array_equal(result.transfer.grid_mass[3], 0)
    assert_array_equal(result.transfer.grid_momentum[3], 0)


def test_invalid_history_inheritance(dtype):
    data = _case(dtype)
    data['survivors'][:] = 2
    data['history_valid'][0, 1] = False
    result = remesh.run(**data)
    assert_array_equal(result.committed, True)
    assert_array_equal(result.history_valid, [[True, False, False]])
    assert_array_equal(result.particles.history[0, 2], [7, 2])
    assert_array_equal(result.particle_fraction[0, 2], 0.75)


def test_unrelated_parent_reuses_retired_slot(dtype):
    data = _case(dtype, mode='static')
    particles = data['particles']
    particles.particle_valid[0, 2] = True
    particles.particle_position[0, 2] = 0
    particles.particle_mass[0, 2] = 1
    particles.volume[0, 2] = 4
    particles.material[0, 2] = 5
    particles.affine[0, 2] = np.eye(3)
    particles.particle_velocity[0, 2] = [1, 2, 3]
    data['particle_id'][0, 2] = 22
    data['parent_id'][:] = 22
    result = remesh.run(**data)
    assert_array_equal(result.target_slot, [[1, 1, 2]])
    assert_array_equal(result.child_slot, [[[2, 0]]])
    assert_array_equal(result.particle_id, [[31, 10, 22]])
    assert_array_equal(result.history_valid, [[False, True, False]])
    assert_array_equal(result.world.history[0, 0], [91, 92])
    assert_array_equal(result.world.material, [[5, 4, 5]])
    assert_array_equal(result.world.particle_velocity[0, 0], [0.9375, 2.03125, 3.0625])
    assert_array_equal(result.world.affine[0, 0], np.eye(3))


def test_no_support_keeps_world(dtype):
    data = _case(dtype, mode='translation')
    data['current'].origin[:] = 20
    data['count'][:] = 0
    result = remesh.run(**data)
    assert_array_equal(result.committed, True)
    assert_array_equal(result.particle_id, [[-1, 10, -1]])
    assert_array_equal(result.history_valid, [[False, True, False]])
    assert_array_equal(result.transfer.updated, False)
    assert_array_equal(result.transfer.grid_mass, 0)
    assert_array_equal(result.transfer.particle_position, result.world.particle_position)
    assert_array_equal(result.transfer.particle_velocity_new, result.world.particle_velocity)
    assert_array_equal(result.transfer.particle_affine_new, result.world.affine)
    assert_array_equal(result.particles.particle_position[0, 1], result.world.particle_position[0, 1] - 20)


def test_empty_requests_and_empty_row(dtype):
    data = _case(dtype, 2, 'static')
    for name in ('cell', 'material', 'survivors', 'parent_id', 'count', 'fraction', 'offset'):
        data[name] = data[name][:, :0]
    data['particles'].particle_valid[1] = False
    data['history_valid'][1] = False
    data['particles'].particle_position[1] = np.nan
    result = remesh.run(**data)
    assert_array_equal(result.committed, True)
    assert_array_equal(result.target_slot, [[0, 1, -1], [-1, -1, -1]])
    assert_array_equal(result.transfer.grid_mass[1], 0)
    assert_array_equal(result.transfer.grid_momentum[1], 0)
    assert_array_equal(result.transfer.grid_mass[0].sum(), 0.5)
    assert_array_equal(result.particles.particle_velocity, data['particles'].particle_velocity)


TOL = 16 * float(np.finfo(np.float32).eps)
PORTS = ('position', 'velocity', 'mass', 'volume', 'phase', 'valid', 'gradient', 'affine', 'history', 'ids',
         'species', 'known', 'frame', 'current', 'cell', 'material', 'survivors', 'parents', 'count', 'fraction',
         'offset')
CASES = ('conflict', 'source_history', 'target_history', 'retired', 'capacity', 'fraction', 'overflow', 'mass',
         'bad_offset', 'empty_cell', 'bad_count', 'inherit', 'different_parent', 'carry', 'outside', 'disabled',
         'swap', 'one_child')


def _compile(program, initial, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from tests.support import compiled as compiled_support

    compiler = compiled_support.namespace()['compile_trn2']
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler(program.function, *initial, artifacts_dir=str(folder), simulate_compiled=True)
    assert Path(neff).stat().st_size and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    assert stats['instructions']['DMA'] == program.instructions['DMA']
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    package = Path(find_spec('neuronxcc').origin).parent
    paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(first))]

    def replay(args):
        for name, tile in zip(PORTS, args, strict=True):
            path = work / f'{name}.npy'
            assert path.exists()
            np.save(path, tile)
        for path in paths:
            path.unlink()
        subprocess.run([package / 'starfish/bin/walrus_driver', '-i', graph, '--pass=bir_sim', '--enable-birsim=true',
                        '--mem-mode=physical', '--enable-check-outputs=false', f'--program-dir={folder}',
                        '--act-root-json', package / 'pwp/pwp_bin_trainium/act_info.json',
                        '--dve-root-json', package / 'dve/dve_bin_gen3/dve_info.json'],
                       cwd=work, check=True, timeout=90)
        return tuple(np.load(path) for path in paths)

    for actual, expected in zip(replay(initial), first, strict=True):
        assert_array_equal(actual, expected, strict=True)
    return replay


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def device(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.mpm.domain.mpm_frame_remesh import kernel

    cache = {}

    def run(data, *, fresh=False):
        spec, packed = kernel.prepare(**data)
        if spec not in cache or fresh:
            program = kernel.build(spec)
            assert program.reads == numpy_ref.BINDING.reads and program.writes == numpy_ref.BINDING.writes
            assert 0 < program.sbuf_peak <= _conv.CAPACITY
            if request.param == 'nki':
                def launch(leaf, args):
                    with _testing.simulator_only():
                        return leaf.simulate_batch(*args)
            else:
                replay = _compile(program, next(program.batches(packed)), tmp_path_factory.mktemp('remesh'))

                def launch(leaf, args):
                    return replay(args)
            if not fresh:
                cache[spec] = program, launch
        else:
            program, launch = cache[spec]
        remaining = packed.nenv
        first = None

        def checked(leaf, args):
            nonlocal remaining, first
            outputs = launch(leaf, args)
            if first is None:
                first = [value[0, 0].copy() for value in outputs]
            if remaining < 128:
                for value, head in zip(outputs, first, strict=True):
                    tail = value[remaining:, 0]
                    assert_array_equal(tail, np.broadcast_to(head, tail.shape), strict=True)
            remaining -= 128
            return outputs

        result = kernel.execute(program, spec, packed, checked)
        assert -128 < remaining <= 0
        return result

    return run


def _grid_bounds(expected, spacing):
    transfer = expected.transfer
    env, particle, neighbor = np.nonzero(transfer.weight > 0)
    target = env, transfer.node_index[env, particle, neighbor]
    position = transfer.local_position[env, particle].astype(float)
    velocity = transfer.relative_velocity[env, particle].astype(float)
    mass = expected.world.particle_mass[env, particle].astype(float)
    scale = TOL * mass * (1 + np.linalg.norm(position / spacing, axis=-1))
    mass_bound = np.zeros_like(transfer.grid_mass, dtype=float)
    momentum_bound = np.zeros_like(transfer.grid_momentum, dtype=float)
    np.add.at(mass_bound, target, scale)
    np.add.at(momentum_bound, target, scale[:, None] * (1 + abs(velocity)))
    supported = transfer.grid_mass > 0
    speed = abs(transfer.grid_velocity[supported].astype(float))
    velocity_bound = np.zeros_like(momentum_bound)
    velocity_bound[supported] = ((momentum_bound[supported] + speed * mass_bound[supported, None])
                                 / transfer.grid_mass[supported, None] + TOL * (1 + speed))
    return {'.transfer.grid_mass': mass_bound, '.transfer.grid_momentum': momentum_bound,
            '.transfer.grid_velocity': velocity_bound}


def _compare(actual, expected, spacing, selection=slice(None)):
    return _fields(actual, expected, '', selection, _grid_bounds(expected, spacing))


def _fields(actual, expected, path, selection, bounds):
    if isinstance(expected, tuple):
        assert actual._fields == expected._fields
        return max(_fields(getattr(actual, key), getattr(expected, key), path + '.' + key, selection, bounds)
                   for key in expected._fields)
    actual, expected = actual[selection], expected[selection]
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, path
    if expected.dtype.kind != 'f':
        assert_array_equal(actual, expected, err_msg=path)
        return 0., path
    assert actual.dtype == np.float32
    finite = np.isfinite(expected)
    assert_array_equal(actual[~finite], expected[~finite], err_msg=path)
    target = expected[finite].astype(float)
    bound = bounds[path][selection][finite] if path in bounds else TOL * (1 + abs(target))
    assert np.all(np.isfinite(bound) & (bound >= 0)), path
    error = abs(actual[finite] - target)
    assert_array_equal(error[bound == 0], 0., err_msg=path)
    ratio = np.divide(error, bound, out=np.zeros_like(error), where=bound > 0)
    worst = ratio.max(initial=0.)
    assert worst <= 1, (path, worst, actual[finite][ratio.argmax()], target[ratio.argmax()])
    return float(worst), path


@pytest.mark.parametrize('mode,size', [('static', 1), ('translation', 7), ('spin', 129)])
def test_kernel_world_transfer(device, mode, size):
    data = _case(np.float32, size, mode)
    data['survivors'][1::2] = 2
    data['count'][2::3] = 0
    actual = device(data)
    expected = numpy_ref.run(**data)
    _compare(actual, expected, data['spacing'])
    ratios = []

    def check(value, reference):
        ratio = abs(value.astype(float) - reference) / (TOL * (1 + abs(reference)))
        ratios.append(float(np.max(ratio)))
        assert ratios[-1] <= 1, (row, value, reference, ratios[-1])

    for row in range(size):
        _verify(data, actual, row, check)
    if mode == 'spin':
        velocity = actual.transfer.particle_velocity_new.copy()
        velocity[0, 0] *= 1.0001
        corrupted = actual._replace(transfer=actual.transfer._replace(particle_velocity_new=velocity))
        with pytest.raises(AssertionError, match='particle_velocity_new'):
            _compare(corrupted, expected, data['spacing'])


@pytest.fixture(scope='module')
def mixed(device):
    data = _case(np.float32, len(CASES))
    particles = data['particles']
    index = CASES.index
    particles.history[index('conflict'), 0] = 9
    data['history_valid'][index('source_history'), 0] = False
    data['history_valid'][index('target_history'), 1] = False
    data['parent_id'][index('retired')] = 30
    for row in (index('capacity'), index('different_parent')):
        particles.particle_valid[row, 2] = True
        particles.particle_position[row, 2] = 0
        particles.particle_mass[row, 2] = 1
        particles.volume[row, 2] = 4
        particles.material[row, 2] = 5
        data['particle_id'][row, 2] = 22
    data['survivors'][index('capacity')] = 2
    data['fraction'][index('fraction')] = 0
    data['particle_id'][index('overflow'), 0] = np.iinfo(np.int32).max
    particles.particle_mass[index('mass'), 0] = 0
    data['offset'][index('bad_offset'), 0, 1] = np.nan
    data['cell'][index('empty_cell')] = 3
    data['count'][index('bad_count')] = -1
    data['survivors'][index('inherit')] = 2
    data['history_valid'][index('inherit'), 1] = False
    data['parent_id'][index('different_parent')] = 22
    data['particle_id'][index('carry'), 0] = 0x1ffffff
    data['current'].origin[index('outside')] = 20
    data['count'][index('disabled')] = 0
    data['offset'][index('disabled')] = np.nan
    data['particle_id'][index('swap')] = [10, 30, -1]
    data['count'][index('one_child')] = 1
    data['fraction'][index('one_child')] = [1, np.nan]
    data['offset'][index('one_child'), 0, 1] = np.nan
    return data, device(data), numpy_ref.run(**data)


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES)
def test_transaction(mixed, case):
    from neuron_sim.mpm.domain.mpm_frame_remesh import kernel

    data, actual, expected = mixed
    row = CASES.index(case)
    _compare(actual, expected, data['spacing'], selection=slice(row, row + 1))
    assert actual.committed[row] == (row >= CASES.index('inherit'))
    if not actual.committed[row]:
        for value, original in zip(actual.particles, data['particles'], strict=True):
            assert_array_equal(value[row].view(np.uint8), original[row].view(np.uint8))
    if case == 'different_parent':
        assert_array_equal(actual.child_slot[row], [[2, 0]])
        assert_array_equal(actual.world.history[row, 0], [91, 92])
        assert_array_equal(actual.history_valid[row], [False, True, False])
    if case == 'carry':
        assert_array_equal(actual.particle_id[row], [0x2000000, 10, -1])
    if case == 'outside' or not actual.committed[row]:
        assert_array_equal(actual.transfer.updated[row], False)
        for name, key in zip(('particle_position', 'particle_velocity_new', 'particle_affine_new'),
                             kernel.KINEMATIC, strict=True):
            assert_array_equal(getattr(actual.transfer, name)[row].view(np.uint32),
                               getattr(actual.world, key)[row].view(np.uint32))


@pytest.mark.simulator
def test_wrong_transport_detected(device, monkeypatch):
    from neuron_sim.mpm.domain.mpm_frame_remesh import kernel

    frame = kernel._frame

    def wrong_spin(graph, packed, size):
        origin, rotation, speed, spin = frame(graph, packed, size)
        graph.cx.issue('neg', spin, spin)
        return origin, rotation, speed, spin

    monkeypatch.setattr(kernel, '_frame', wrong_spin)
    data = _case(np.float32, 7)
    actual = device(data, fresh=True)
    expected = numpy_ref.run(**data)
    with pytest.raises(AssertionError, match='particle_velocity'):
        _fields(actual.world, expected.world, '.world', slice(None), {})
    assert_array_equal(actual.world.history, expected.world.history)


def test_multiple_claims_and_wide_ids(device):
    data = _case(np.float32, 4, 'translation')
    particles = data['particles']
    data['particles'] = type(particles)(*(np.concatenate((field, field[:, 2:]), axis=1) for field in particles))
    for name in ('particle_fraction', 'history_valid'):
        data[name] = np.concatenate((data[name], data[name][:, 2:]), axis=1)
    for name in ('parent_id', 'count', 'fraction', 'offset'):
        data[name] = np.repeat(data[name], 2, axis=1)
    data['survivors'][:] = 2
    highest = (1 << 56) - 1
    data['particle_id'] = np.tile(np.array([highest, highest - 1, -1, -1], np.int64), (4, 1))
    data['parent_id'] = data['particle_id'][:, 1::-1].copy()
    data['parent_id'][1, 0] = highest
    data['particle_id'][2, 0] = data['parent_id'][2, 1] = np.iinfo(np.int64).max - 1
    data['count'][3, 0] = 0
    actual = device(data)
    _compare(actual, numpy_ref.run(**data), data['spacing'])
    assert_array_equal(actual.committed, [True, False, False, True])
    assert_array_equal(actual.child_slot[0], [[1, 2], [0, 3]])
    assert_array_equal(actual.particle_id[0, 2:], [highest + 1, highest + 2])
    assert_array_equal(actual.child_slot[3], [[-1, -1], [0, 2]])


def test_empty_requests(device):
    data = _case(np.float32, 2, 'static')
    for name in ('cell', 'material', 'survivors', 'parent_id', 'count', 'fraction', 'offset'):
        data[name] = data[name][:, :0]
    data['particles'].particle_valid[1] = False
    data['history_valid'][1] = False
    data['particles'].particle_position[1] = np.nan
    actual = device(data)
    _compare(actual, numpy_ref.run(**data), data['spacing'])
    assert_array_equal(actual.target_slot, [[0, 1, -1], [-1, -1, -1]])
    assert_array_equal(actual.transfer.grid_mass[1], 0.)
