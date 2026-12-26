"""Independent cell ledger and eight-corner APIC checks for coarsening.

The kernel cases compare complete fixed-slot snapshots on both NKI execution paths.
"""

from itertools import product
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.domain.mpm_material_coarsen import reference as coarsen
from neuron_sim.mpm.domain.mpm_cell_resample.reference import Particles
from neuron_sim.mpm.domain.mpm_material_coarsen.reference import mpm_material_coarsen

ORIGIN = np.array([0.25, -0.5, 1.0])
SPACING = np.array([0.5, 2.0, 1.0])
CORNERS = np.array(list(product((0, 1), repeat=3)))
MAX_RATIO = {}


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.fixture(scope='module', autouse=True)
def report():
    yield


def check(actual, expected, precision=None):
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    error = np.abs(actual.astype(np.float64) - expected)
    precision = precision or actual.dtype
    ratio = error / (16 * np.finfo(precision).eps * (1 + np.abs(expected)))
    peak = float(ratio.max(initial=0))
    assert peak <= 1, (actual, expected, peak)
    name = precision.name
    MAX_RATIO[name] = max(MAX_RATIO.get(name, 0), peak)


def batch(dtype, nenv=1):
    rng = np.random.default_rng(730)
    shape = (nenv, 16)
    cells = np.tile([[-1, 0, 1], [-1, 0, 1], [0, 0, 1]], (nenv, 1, 1))
    phases = np.tile([0, 7, 0], (nenv, 1))
    group = np.tile(np.arange(16) % 3, (nenv, 1))
    env = np.arange(nenv)[:, None]
    coord = cells[env, group] + rng.uniform(.25, .75, (*shape, 3))
    position = (ORIGIN + SPACING * coord).astype(dtype)
    valid = np.ones(shape, bool)
    valid[:, -1] = False
    position[:, -1] = np.nan
    identity = np.argsort(rng.random(shape), axis=1) * 13 + 2**35
    identity[:, -1] = -1
    gradient = (np.eye(3) * (1 + group[..., None, None])).astype(dtype)
    history = np.stack([group, group + env, group**2, -group], axis=-1).astype(dtype).reshape(*shape, 2, 2)

    def random(*axes):
        return rng.random((*shape, *axes)).astype(dtype)

    particles = Particles(position, random(3) - .5, random() + .25, random() + .1, phases[env, group],
                          valid, gradient, random(3, 3) - .5, history)
    counts = rng.integers(1, 6, size=phases.shape)
    return particles, identity, random(2), cells, phases, counts


def run(data):
    return coarsen.mpm_material_coarsen(*data, origin=ORIGIN, spacing=SPACING)


def ledger(particles, fraction, env, phase):
    selected = particles.particle_valid[env] & (particles.material[env] == phase)
    mass = particles.particle_mass[env, selected].astype(float)
    velocity = particles.particle_velocity[env, selected].astype(float)
    species = fraction[env, selected].astype(float).reshape(len(mass), -1)
    return np.r_[mass.sum(), particles.volume[env, selected].sum(dtype=float), mass @ velocity, mass @ species]


def reference(fields, fraction, cell):
    position, velocity, mass, volume, _, _, _, affine, _ = fields
    center = np.average(position, axis=0, weights=mass)
    speed = np.average(velocity, axis=0, weights=mass)
    nodes = ORIGIN + (cell + CORNERS) * SPACING
    relative = nodes - position[:, None, :]
    weights = (1 - np.abs(relative / SPACING)).prod(axis=-1)
    nodal = velocity[:, None, :] + relative @ affine.swapaxes(-1, -2)
    impulse = ((mass[:, None] * weights)[..., None] * (nodal - speed)).sum(axis=0)
    support = (1 - np.abs((nodes - center) / SPACING)).prod(axis=-1)
    moment = mass.sum() * (support @ ((nodes - center)**2))
    slope = np.divide(impulse.T @ (nodes - center), moment, out=np.average(affine, axis=0, weights=mass),
                      where=moment > 0)
    return center, speed, mass.sum(), volume.sum(), slope, np.average(fraction, axis=0, weights=mass)


def verify(data, result):
    particles, ids, fraction, cells, phases, counts = data
    before = (*particles, ids, fraction)
    after = (*result.particles, result.particle_id, result.particle_fraction)
    for original, output in zip(before, after, strict=True):
        assert original.shape == output.shape and original.dtype == output.dtype
        assert not np.shares_memory(original, output)
    assert result.retired.dtype == bool and result.target_slot.dtype.kind == 'i'
    np.testing.assert_array_equal(result.reason, np.zeros_like(counts))
    for env, valid in enumerate(particles.particle_valid):
        buckets = {}
        mapping = np.full(len(valid), -1)
        for slot in np.flatnonzero(valid):
            point = particles.particle_position[env, slot].astype(float)
            key = (*np.floor((point - ORIGIN) / SPACING), particles.material[env, slot])
            buckets.setdefault(key, []).append(slot)
            mapping[slot] = slot
        changed = np.zeros_like(valid)
        for cell, phase, count in zip(cells[env], phases[env], counts[env], strict=True):
            members = sorted(buckets[(*cell, phase)], key=ids[env].__getitem__)
            for rank, target in enumerate(members[:count]):
                sources = members[rank::count]
                mapping[sources] = target
                if len(sources) == 1:
                    continue
                changed[sources] = True
                fields = [field[env, sources].astype(float) for field in particles]
                expected = reference(fields, fraction[env, sources].astype(float), cell)
                for index, value in zip((0, 1, 2, 3, 7, 10), expected, strict=True):
                    check(after[index][env, target], value)
                for index in (4, 5, 6, 8, 9):
                    np.testing.assert_array_equal(after[index][env, target], before[index][env, target])
        retired = valid & (mapping != np.arange(len(valid)))
        np.testing.assert_array_equal(result.target_slot[env], mapping)
        np.testing.assert_array_equal(result.retired[env], retired)
        for original, output in zip(before, after, strict=True):
            np.testing.assert_array_equal(output[env, ~changed], original[env, ~changed])
            np.testing.assert_array_equal(output[env, retired], -1 if original is ids else 0)
        for phase in np.unique(particles.material[env, valid]):
            actual = ledger(result.particles, result.particle_fraction, env, phase)
            expected = ledger(particles, fraction, env, phase)
            check(actual, expected, fraction.dtype)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_material_ledger(dtype, nenv):
    data = batch(dtype, nenv)
    original = [field.copy() for field in (*data[0], *data[1:])]
    result = run(data)
    for field, saved in zip((*data[0], *data[1:]), original, strict=True):
        np.testing.assert_array_equal(field, saved)
    verify(data, result)


@pytest.mark.parametrize('count', [1, 2, 3, 4, 5])
def test_survivors(dtype, count):
    data = batch(dtype)
    data[-1][:] = count
    verify(data, run(data))


def test_reorder(dtype):
    particles, ids, fraction, cells, phases, counts = batch(dtype, 7)
    counts[:] = [1, 2, 3]
    original = run((particles, ids, fraction, cells, phases, counts))
    order = np.random.default_rng(73).permutation(ids.shape[1])
    shuffled = Particles(*(field[:, order] for field in particles))
    result = run((shuffled, ids[:, order], fraction[:, order], cells[:, ::-1], phases[:, ::-1], counts[:, ::-1]))
    for left, right in zip((*original.particles, *original[1:3], original.retired),
                           (*result.particles, *result[1:3], result.retired), strict=True):
        np.testing.assert_array_equal(left[:, order], right)
    np.testing.assert_array_equal(original.target_slot[:, order], np.r_[order, -1][result.target_slot])


@pytest.mark.parametrize('case, reason', [('history', 5), ('gradient', 5), ('mass', 4), ('species', 4),
                                          ('empty', 1), ('zero', 2), ('expansion', 2), ('duplicate', 3)])
def test_atomic_refusal(dtype, case, reason):
    data = batch(dtype)
    particles, _, fraction, cells, phases, counts = data
    counts[:] = 1
    if case == 'history':
        particles.history[0, 6, 1, 0] = np.finfo(dtype).eps
    elif case == 'gradient':
        particles.deformation_gradient[0, 9, 2, 1] = .25
    elif case == 'mass':
        particles.particle_mass[0, 3] = 0
    elif case == 'species':
        fraction[0, 12, 1] = 2
    elif case == 'empty':
        cells[0, 0, 2] += 1
    elif case == 'duplicate':
        phases[0, 1] = 0
    else:
        counts[0, 0] = 0 if case == 'zero' else 6
    result = run(data)
    expected = [[reason, reason if case == 'duplicate' else 0, 0]]
    np.testing.assert_array_equal(result.reason, expected)
    unchanged = np.arange(15) % 3 < (2 if case == 'duplicate' else 1)
    slots = np.flatnonzero(unchanged)
    np.testing.assert_array_equal(result.target_slot[0, slots], slots)
    assert not result.retired[0, slots].any()
    assert result.retired.sum() == (4 if case == 'duplicate' else 8)
    for before, after in zip((*particles, *data[1:3]), (*result.particles, *result[1:3]), strict=True):
        np.testing.assert_array_equal(before[0, slots], after[0, slots])


def test_inactive(dtype):
    data = batch(dtype, 129)
    data[0].particle_valid[:] = False
    data[0].particle_mass[:] = np.nan
    result = run(data)
    np.testing.assert_array_equal(result.reason, coarsen.EMPTY)
    np.testing.assert_array_equal(result.target_slot, -1)
    assert not result.retired.any()
    for before, after in zip((*data[0], *data[1:3]), (*result.particles, *result[1:3]), strict=True):
        np.testing.assert_array_equal(before, after)


def test_plane_and_scalar_history(dtype):
    particles, ids, fraction, cells, phases, counts = batch(dtype)
    particles.particle_position[..., 1] = ORIGIN[1]
    particles = particles._replace(history=particles.history[..., 0, 0])
    counts[:] = [2, 1, 4]
    data = particles, ids, fraction[..., 0], cells, phases, counts
    verify(data, run(data))


def test_duplicate_id(dtype):
    data = batch(dtype)
    data[1][0, 1] = data[1][0, 0]
    with pytest.raises(ValueError, match='unique'):
        run(data)


def test_history_per_destination(dtype):
    data = batch(dtype, 2)
    particles, ids, _, _, _, counts = data
    counts[:] = [2, 5, 5]
    for env in range(2):
        members = sorted(range(0, 15, 3), key=ids[env].__getitem__)
        particles.history[env, members[1::2]] = 9
    particles.history[1, members[-1]] = 4
    result = run(data)
    np.testing.assert_array_equal(result.reason, [[0, 0, 0], [coarsen.HISTORY_CONFLICT, 0, 0]])
    np.testing.assert_array_equal(result.retired.sum(axis=1), [3, 0])
    for source in range(0, 15, 3):
        target = result.target_slot[0, source]
        np.testing.assert_array_equal(result.particles.history[0, target], particles.history[0, source])
    for before, after in zip(particles, result.particles, strict=True):
        np.testing.assert_array_equal(before[1], after[1])


def test_reuse_after_retirement(dtype):
    data = batch(dtype, 7)
    data[-1][:] = [2, 4, 3]
    first = run(data)
    next_data = (*first[:3], *data[3:5], np.ones_like(data[-1]))
    second = run(next_data)
    verify(next_data, second)
    assert not (first.retired & second.retired).any()
    np.testing.assert_array_equal(second.particles.particle_valid.sum(axis=1), 3)


CASES = [('joint', 1), ('reorder', 129), ('conflict', 7), ('invalid', 7), ('empty', 1), ('requests', 7),
         ('degenerate', 7), ('repeat', 7), ('wide', 7)]
KERNEL_ORIGIN = np.array([.25, -.5, 1.], np.float32)
KERNEL_SPACING = np.array([.5, 2., 1.], np.float32)


def scene(case, nenv):
    rng = np.random.default_rng(173)
    size = 16 if case == 'wide' else 8
    shape = nenv, size

    def batch(values):
        return np.tile(np.asarray(values, np.int32)[None], (nenv, *([1] * np.ndim(values))))

    def random(*tail):
        return rng.random((*shape, *tail), dtype=np.float32)

    cell = batch([[-1, 0, 1], [-1, 0, 1], [0, 0, 1]])
    material = batch([2**25, 2**25 + 1, 2**25])
    count = batch([2, 1, 1])
    group = np.resize([0, 1, 0, 2, 0, 1, 0, 2], size)
    phase = material[:, group].copy()
    position = KERNEL_ORIGIN + KERNEL_SPACING * (cell[:, group].astype(np.float32) + .15 + .7 * random(3))
    valid = np.ones(shape, bool)
    gradient = np.broadcast_to(np.eye(3, dtype=np.float32), (*shape, 3, 3)).copy()
    history = np.broadcast_to(group[None, :, None, None], (*shape, 2, 2)).astype(np.float32)
    identity = np.argsort(random(), axis=1) + 2**35
    identity[:, 0] = 2**62 + 5
    fraction = random(2)
    velocity, affine = random(3) - .5, random(3, 3) - .5
    mass, volume = .25 + random(), .1 + random()
    if case == 'joint':
        identity[:, [0, 2, 4, 6]] = [2**62 + 5, 2**36, 2**62, 2**36 + 1]
        history[:, [0, 6]] = 9
        gradient[:, [2, 4], 1, 1] = 2
    elif case == 'reorder':
        count[:, 0] = rng.integers(1, 5, nenv)
        valid[::3, 2] = False
        phase[1::3, 2] += 1
        history[1::3, 2] = 1
        position[~valid] = np.nan
        identity[-1] = identity[-1, ::-1].copy()
    elif case == 'conflict':
        history[::2, 0, 0, 1] += 1
        gradient[1::2, 2, 0, 2] = .25
        history[0, 1] = 0
    elif case == 'invalid':
        mass[0, 0] = -1
        history[0, 0] += 2
        fraction[1, 2, 0] = 1.25
        volume[2, 3] = 0
        velocity[3, 5, 1] = np.inf
        affine[4, 4, 1, 2] = np.nan
        gradient[5, 0, 1, 1] = np.nan
        history[6, 7] = np.inf
    elif case == 'empty':
        valid[:] = False
        position[:] = np.nan
        mass[:] = np.nan
        identity[:] = -1
    elif case == 'requests':
        count[0] = [0, -1, 3]
        material[1, 1] = material[1, 0]
        count[1, 0] = -1
        material[2, 2] = -1
        cell[3, 1] += 3
        count[4] = [4, 2, 2]
        mass[4, 0] = 0
        count[5, 0] = 3
    elif case == 'degenerate':
        position[:, :, 1] = KERNEL_ORIGIN[1]
        fraction = fraction[..., 0]
    elif case == 'wide':
        count[:, 0] = np.arange(1, 8)
        identity[:, 1] = 2**31 - 1
        identity[:, 2] = 2**32 + 1
    particles = Particles(position, velocity, mass, volume, phase, valid, gradient, affine, history)
    return particles, identity, fraction, cell, material, count, KERNEL_ORIGIN, KERNEL_SPACING


def compiled(program, data, path):
    from tests.support import compiled as compiled_support

    tools = compiled_support.namespace()
    batches = []
    for number, args in enumerate(program.batches(data)):
        folder = path / str(number)
        folder.mkdir(parents=True)
        neff, outputs = tools['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    return tuple(np.concatenate(parts).reshape(-1, *getattr(data, name).shape[1:])[:data.nenv]
                 for name, parts in zip(program.writes, zip(*batches, strict=True), strict=True))


def compare(actual, expected):
    from neuron_sim.mpm.domain.mpm_material_coarsen import kernel as device

    peak = 0.
    merged = np.zeros_like(expected.retired)
    env, slot = np.nonzero(expected.retired)
    merged[env, expected.target_slot[env, slot]] = True
    for name, result, reference in zip(device.BINDING.writes, (*actual.particles, *actual[1:]),
                                       (*expected.particles, *expected[1:]), strict=True):
        assert result.shape == reference.shape
        if reference.dtype.kind != 'f':
            np.testing.assert_array_equal(result, reference, err_msg=name)
            continue
        assert result.dtype == reference.dtype == np.float32
        fixed = ~merged if name not in ('history', 'deformation_gradient') else np.ones_like(merged)
        np.testing.assert_array_equal(result[fixed].view(np.uint32), reference[fixed].view(np.uint32), err_msg=name)
        finite = np.isfinite(reference)
        np.testing.assert_array_equal(result[~finite], reference[~finite], err_msg=name)
        value = reference[finite].astype(np.float64)
        ratio = abs(result[finite] - value) / (16 * np.finfo(np.float32).eps * (1 + abs(value)))
        error = ratio.max(initial=0.)
        assert error <= 1., (name, error)
        peak = max(peak, error)


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv', CASES)
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def test_coarsen(case, nenv, level, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.domain.mpm_material_coarsen import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    inputs = scene(case, nenv)
    spec, data = device.prepare(*inputs)
    program = device.build(spec)
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    for frame in range(2 if case == 'repeat' else 1):
        expected = mpm_material_coarsen(*inputs)
        if level == 'nki':
            with simulator_only():
                result = program.simulate(data)
            outputs = tuple(getattr(result, name) for name in program.writes)
        else:
            outputs = compiled(program, data, tmp_path / str(frame))
        actual = device.unpack(inputs[0], outputs)
        compare(actual, expected)
        if case == 'repeat' and frame == 0:
            state = actual.particles._replace(particle_valid=actual.particles.particle_valid.astype(bool))
            retired = actual.retired.astype(bool)
            state.particle_valid[0, actual.target_slot[0, 3]] = False
            state.material[:] = 17
            state.particle_position[retired] = np.nan
            state.particle_mass[retired] = np.inf
            state.history[:] = 0
            state.history[retired] = np.nan
            inputs[4][:, 0] = 17
            inputs[5][:, 0] = 1
            inputs = (state, actual.particle_id, actual.particle_fraction, *inputs[3:])
            next_spec, data = device.prepare(*inputs)
            assert next_spec == spec
