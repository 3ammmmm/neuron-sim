"""Exercise the same joint kernel and flat reference binding on both CPU execution paths."""

from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.mpm.domain.mpm_joint_resample import static as ports
from neuron_sim.mpm.domain.mpm_joint_resample import reference as joint
from neuron_sim.mpm.domain.mpm_cell_resample.reference import Particles
from neuron_sim.mpm.domain.mpm_joint_resample import reference
from tests.mpm.domain.test_mpm_cell_resample import compiled as compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def state(dtype, batch=1):
    def rows(values, kind=dtype):
        return np.repeat(np.asarray(values, kind)[None], batch, axis=0)

    position = rows([[.25, .5, .5], [.75, .5, .5], [1.5, 1, 1], [.5, .5, .5], [1, 1, 1], [1.5, 1.5, 1]])
    velocity = rows([[1, 2, 3], [3, -2, 1], [2, 1, 4], [1, 0, 3], [-1, 2, 1], [3, 2, 2]])
    mass = rows([2, 2, 4, 4, 8, 4])
    material = rows([0, 0, 1, 0, 1, 1], int)
    gradient = np.tile(np.eye(3, dtype=dtype), (batch, 6, 1, 1))
    affine = np.broadcast_to(np.arange(9, dtype=dtype).reshape(3, 3) / 4, gradient.shape).copy()
    affine[:, 1] += 1
    history = rows([[2, 3], [2, 3], [5, 6], [2, 3], [7, 8], [9, 10]])
    particles = Particles(position, velocity, mass, mass / 4, material, mass > 0, gradient, affine, history)
    ids = rows([40, 10, 12, 15, 18, 23], np.int64)
    species = rows([[.25, .75], [.5, .5], [.75, .25], [.25, .75], [1, 0], [0, 1]])
    return particles, ids, species, np.arange(batch, dtype=np.int64) + 100


def requests(dtype, batch=1, merges=((0, 1),), splits=((2, 2),)):
    slots = np.full((batch, len(merges), 3), -1)
    for index, group in enumerate(merges):
        slots[:, index, :len(group)] = group
    parents = np.empty((batch, len(splits)), int)
    count = np.empty_like(parents)
    fraction = np.full((*count.shape, 3), np.nan, dtype)
    offset = np.full((*fraction.shape, 3), np.nan, dtype)
    for index, (parent, size) in enumerate(splits):
        parents[:, index], count[:, index] = parent, size
        fraction[:, index, :size] = ((), (1,), (.25, .75), (.25, .5, .25))[size]
        offset[:, index, :size] = np.array([[1, 2, 3], [1.5, 2, 2.5], [1, 2.5, 3]])[:size]
    return slots, parents, count, fraction, offset


def step(old, plan):
    return joint.mpm_joint_resample(*old, *plan, grid_shape=(3, 3, 3))


def ledger(old, result, env, merges, splits):
    particles, ids, _, counter = old
    live = {slot: ids[env, slot] for slot in np.flatnonzero(particles.particle_valid[env])}
    serial = int(counter[env])
    consumed = set()
    for request, members in enumerate(merges):
        if not members:
            assert result.merge_target[env, request] == -1
            continue
        target = min(members, key=live.get)
        assert target == result.merge_target[env, request]
        for slot in members:
            del live[slot]
            consumed.add(slot)
        live[target] = serial
        serial += 1
    for request, (parent, size) in enumerate(splits):
        free = sorted(set(range(ids.shape[1])) - live.keys())
        slots = []
        if size and len(free) >= size - 1:
            assert parent not in consumed and parent in live
            consumed.add(parent)
            slots = [parent, *free[:size - 1]]
            for slot in slots:
                live[slot] = serial
                serial += 1
        equal(result.child_slot[env, request], slots + [-1] * (3 - len(slots)))
    for slot in range(ids.shape[1]):
        assert result.retired[env, slot] == (slot in consumed)
        assert result.particles.particle_valid[env, slot] == (slot in live)
        assert result.particle_id[env, slot] == live.get(slot, -1)
    assert result.next_id[env] == serial


def check(actual, expected):
    error = abs(actual.astype(float) - expected)
    ratio = np.max(error / (16 * np.finfo(actual.dtype).eps * (1 + abs(expected))), initial=0)
    assert ratio <= 1
    return ratio


def balance(particles, species, phase, dtype):
    mask = particles.particle_valid & (particles.material == phase)
    mass = np.where(mask, particles.particle_mass, 0).astype(dtype)
    volume = np.where(mask, particles.volume, 0).astype(dtype)
    quantities = np.concatenate((particles.particle_position, particles.particle_velocity, species), axis=-1)
    return np.column_stack((mass.sum(1), volume.sum(1), (mass[..., None] * quantities.astype(dtype)).sum(1)))


def grid_reference(result):
    particles = result.particles
    mass = np.zeros_like(result.grid_mass, dtype=float)
    momentum = np.zeros_like(result.grid_momentum, dtype=float)
    for node in np.ndindex(3, 3, 3):
        distance = abs(particles.particle_position.astype(float) - node)
        weight = np.maximum(1 - distance, 0).prod(-1)
        amounts = np.where(particles.particle_valid, particles.particle_mass * weight, 0)
        mass[:, *node] = amounts.sum(1)
        momentum[:, *node] = (amounts[..., None] * particles.particle_velocity).sum(1)
    return max(check(result.grid_mass, mass), check(result.grid_momentum, momentum))


def slope_reference(particles, env):
    center = np.average(particles.particle_position[env, :2].astype(float), axis=0,
                        weights=particles.particle_mass[env, :2])
    moment = np.zeros((3, 3))
    variance = np.zeros(3)
    for slot, node in product(range(2), product(range(2), repeat=3)):
        delta = node - particles.particle_position[env, slot].astype(float)
        weight = np.prod(1 - abs(delta)) * particles.particle_mass[env, slot]
        speed = particles.particle_velocity[env, slot] + particles.affine[env, slot] @ delta
        moment += weight * np.outer(speed, node - center)
        variance += weight * (node - center) ** 2
    return moment / variance


@pytest.mark.parametrize('batch', [1, 7, 129])
def test_full_reuse(dtype, batch):
    old = state(dtype, batch)
    particles, ids, species, counter = old
    plan = requests(dtype, batch)
    random = np.random.default_rng(80)
    particles.particle_velocity[:] = random.uniform(.25, 2, particles.particle_velocity.shape)
    particles.particle_mass[:, :2] = random.uniform(1, 3, (batch, 2))
    plan[3][:, 0, 0] = random.uniform(.2, .7, batch)
    plan[3][:, 0, 1] = 1 - plan[3][:, 0, 0]
    ids[1::2, :2] = [10, 40]
    for field in (*particles, ids, species, counter, *plan):
        field.flags.writeable = False
    result = step(old, plan)
    equal(result.merge_reason, 0)
    equal(result.split_reason, 0)
    for before, after in zip((*particles, *old[1:]), (*result.particles, *result[1:4]), strict=True):
        assert not np.shares_memory(before, after) and before.dtype == after.dtype
    ratios = [grid_reference(result)]
    for phase in (0, 1):
        ratios.append(check(balance(result.particles, result.particle_fraction, phase, dtype),
                            balance(particles, species, phase, float)))
    for env in range(batch):
        ledger(old, result, env, [(0, 1)], [(2, 2)])
        target = result.merge_target[env, 0]
        weights = particles.particle_mass[env, :2].astype(float)
        ratios.append(check(result.particles.affine[env, target], slope_reference(particles, env)))
        for after, before in ((result.particles.particle_position, particles.particle_position),
                              (result.particles.particle_velocity, particles.particle_velocity),
                              (result.particle_fraction, species)):
            ratios.append(check(after[env, target], np.average(before[env, :2], axis=0, weights=weights)))
        for child, slot in enumerate(result.child_slot[env, 0, :2]):
            other = 1 - child
            delta = (plan[4][env, 0, child] - plan[4][env, 0, other]).astype(float) * plan[3][env, 0, other]
            point = particles.particle_position[env, 2] + delta
            ratios.append(check(result.particles.particle_position[env, slot], point))
            for after, before in zip(result.particles[2:4], particles[2:4], strict=True):
                ratios.append(check(after[env, slot], float(before[env, 2]) * plan[3][env, 0, child]))
            speed = particles.particle_velocity[env, 2] + particles.affine[env, 2] @ delta
            ratios.append(check(result.particles.particle_velocity[env, slot], speed))
            for after, before in zip((*result.particles[4:], result.particle_fraction),
                                     (*particles[4:], species), strict=True):
                equal(after[env, slot], before[env, 2])


@pytest.mark.parametrize(('merges', 'splits', 'merge_code', 'split_code'), [
    ([(0, 1)], [(1, 2)], [3], [3]),
    ([(0, 1), (3, 1)], [], [3, 3], []),
    ([(1, 1)], [], [3], []),
    ([], [(2, 1), (2, 2)], [], [3, 3]),
    ([(0, 2)], [], [4], []),
    ([(), (1,)], [(99, 0)], [1, 2], [1]),
    ([(0, 6)], [(-1, 2)], [2], [2]),
    ([], [(2, 2)], [], [5]),
    ([], [], [], []),
])
def test_no_commit(dtype, merges, splits, merge_code, split_code):
    old = state(dtype)
    result = step(old, requests(dtype, merges=merges, splits=splits))
    equal(result.merge_reason, [merge_code])
    equal(result.split_reason, [split_code])
    equal(result.retired, False)
    equal(result.merge_target, -1)
    equal(result.child_slot, -1)
    for after, before in zip((*result.particles, *result[1:4]), (*old[0], *old[1:]), strict=True):
        equal(after, before)
    assert grid_reference(result) == 0


@pytest.mark.parametrize('field', ['material', 'history', 'deformation_gradient', 'particle_position'])
def test_incompatible(dtype, field):
    old = state(dtype)
    getattr(old[0], field)[0, 1] += 1
    result = step(old, requests(dtype))
    equal(result.merge_reason, 4)
    equal(result.split_reason, 5)
    ledger(old, result, 0, [()], [(2, 2)])
    for after, before in zip(result.particles, old[0], strict=True):
        equal(after, before)


def test_skip_oversized_then_fit(dtype):
    old = state(dtype)
    splits = [(2, 3), (4, 2), (5, 2)]
    result = step(old, requests(dtype, splits=splits))
    equal(result.split_reason, [[5, 0, 5]])
    ledger(old, result, 0, [(0, 1)], splits)
    for after, before in zip(result.particles, old[0], strict=True):
        equal(after[:, [2, 5]], before[:, [2, 5]])


def test_two_frames(dtype):
    old = state(dtype)
    first = step(old, requests(dtype, merges=[(3, 1, 0)], splits=[]))
    ledger(old, first, 0, [(3, 1, 0)], [])
    for field in (*first.particles, first.particle_fraction):
        equal(field[:, [0, 3]], 0)
    second = step(first[:4], requests(dtype, merges=[], splits=[(0, 1), (4, 2), (2, 2)]))
    equal(second.split_reason, [[2, 0, 0]])
    ledger(first[:4], second, 0, [], [(0, 0), (4, 2), (2, 2)])
    equal(second.child_slot, [[[-1, -1, -1], [4, 0, -1], [2, 3, -1]]])
    assert not set(second.particle_id.ravel()) & {40, 10, 15, 18, 12}
    grid_reference(second)


def test_mixed_tail(dtype):
    old = state(dtype, 129)
    plan = requests(dtype, 129)
    plan[3][::3, 0, 0] = 0
    plan[4][1::3, 0, 1] = np.nan
    plan[1][-1] = 0
    result = step(old, plan)
    equal(result.merge_reason[:-1], 0)
    equal(result.split_reason[-1], 3)
    equal(result.merge_reason[-1], 3)
    for env in range(128):
        size = 2 if env % 3 == 2 else 0
        assert result.split_reason[env, 0] == (0 if size else 2)
        ledger(old, result, env, [(0, 1)], [(2, size)])
    ledger(old, result, 128, [()], [(2, 0)])


def test_multiple_releases_and_old_hole(dtype):
    old = state(dtype)
    particles, ids, species, _ = old
    particles.particle_valid[0, 0] = False
    ids[0, 0] = -1
    particles.history[0, 5] = particles.history[0, 4]
    particles.particle_position[0, 0] = np.nan
    species[0, 0] = np.nan
    merges = [(5, 4), (3, 1)]
    splits = [(2, 3)]
    plan = requests(dtype, merges=merges, splits=splits)
    plan[0][0, 1] = [-1, 3, 1]
    result = step(old, plan)
    ledger(old, result, 0, merges, splits)
    equal(result.child_slot, [[[2, 0, 3]]])
    equal(result.particle_id, [[103, 101, 102, 104, 100, -1]])
    for after, before in zip((*result.particles[4:], result.particle_fraction), (*particles[4:], species), strict=True):
        equal(after[0, 5], 0)
        equal(after[0, 0], before[0, 2])
    equal(result.particles.history[0, [4, 1]], particles.history[0, [4, 1]])
    for phase in (0, 1):
        mask = particles.particle_valid & (particles.material == phase)
        equal(result.particles.particle_mass[result.particles.material == phase].sum(),
              particles.particle_mass[mask].sum())
    grid_reference(result)


def test_zero_width(dtype):
    old = state(dtype)
    plan = requests(dtype, merges=[()], splits=[(0, 0), (1, 1)])
    result = step(old, (plan[0][:, :, :0], *plan[1:3], plan[3][:, :, :0], plan[4][:, :, :0]))
    equal(result.merge_reason, 1)
    equal(result.split_reason, [[1, 2]])
    equal(result.particle_id, old[1])
    assert result.child_slot.shape == (1, 2, 0)


def test_binding(dtype):
    old = state(dtype)
    plan = requests(dtype)
    fields = (*old[0], *old[1:], *plan)
    assert joint.BINDING is ports.BINDING and ports.STAGES == ()
    assert len(ports.BINDING.reads) == len(fields)
    values = joint.run(*fields, grid_shape=(3, 3, 3))
    data = dict(zip(ports.BINDING.writes, values, strict=True))
    equal(data['particle_id'], [[102, 100, 101, 15, 18, 23]])
    equal(data['grid_mass'].sum(1), [24])
    assert data['grid_momentum'].shape == (1, 27, 3)


def test_identity_guard(dtype):
    old = state(dtype)
    plan = requests(dtype)
    old[3][:] = np.iinfo(np.int64).max - 2
    with pytest.raises(OverflowError):
        step(old, plan)
    old[1][0, 1] = old[1][0, 0]
    with pytest.raises(ValueError):
        step(old, plan)


CASES = [('reuse', 1), ('full', 7), ('skip', 3), ('conflict', 9), ('isolation', 5), ('invalid', 7),
         ('mixed', 129), ('repeat', 4), ('empty', 1), ('multiple', 3), ('two_splits', 5), ('wide', 7), ('zero', 1)]
GRID = dict(grid_shape=(3, 3, 3), origin=(-.25, .5, 1.), spacing=(.5, 1., 2.))


def scene(case, batch):
    rng = np.random.default_rng(180 + batch)

    def batch_of(values, dtype=np.float32):
        return np.repeat(np.asarray(values, dtype)[None], batch, axis=0)

    shape = (batch, 6)
    position = rng.uniform(.15, .85, (*shape, 3)).astype(np.float32)
    position[:, 3:] += 1
    position *= np.array(GRID['spacing'], np.float32)
    position += np.array(GRID['origin'], np.float32)
    velocity = rng.normal(size=position.shape).astype(np.float32)
    mass = rng.uniform(.3, 2., shape).astype(np.float32)
    phase = batch_of([0, 0, 0, 2**28 + 3, 2**28 + 3, 2**28 + 3], np.int32)
    valid = np.ones(shape, bool)
    gradient = np.tile(np.eye(3, dtype=np.float32), (*shape, 1, 1))
    affine = rng.uniform(-.5, .5, gradient.shape).astype(np.float32)
    history = batch_of([[1, 2]] * 3 + [[3, 4]] * 3)
    ids = batch_of([2**40 + 5, 2**32 + 5, 2**32 + 6, 70, 42, 41], np.int64)
    serial = 2**48 - 2 + np.arange(batch, dtype=np.int64)
    species = rng.uniform(0., 1., (*shape, 2)).astype(np.float32)
    members = batch_of([[0, -1, 1], [-1, -1, -1]], np.int32)
    parents = batch_of([3, 2], np.int32)
    count = batch_of([2, 0], np.int32)
    if case == 'full':
        members[:] = -1
        count[:, 1] = 1
    elif case == 'skip':
        count[:] = [3, 2]
    elif case == 'conflict':
        members[::3, 1] = [1, 2, 99]
        members[1::3, 0] = [0, 0, 1]
        parents[2::3, 0] = 1
        parents[::3, 1] = 3
        count[::3, 1] = 1
    elif case == 'isolation':
        phase[0, 0] = 1
        position[1, 0] = position[1, 3]
        gradient[2, 0, 0, 0] = 2
        history[3, 0, 0] = 4
        members[4, 1] = [4, 5, -1]
        phase[4, 5] += 1
    elif case == 'invalid':
        members[0, 0, 1] = 6
        valid[1, 0] = False
        mass[2, 1] = 0
        species[3, 0, 0] = np.inf
        history[4, 0, 0] = np.nan
        count[5, 0] = 4
        parents[6, 0] = -1
    elif case == 'mixed':
        ids[::2, :2] = ids[::2, 1::-1]
        valid[1::3, 4] = False
        position[1::3, 4] = np.nan
        count[1::3, 0] = 3
        parents[2::3, 0] = 1
        members[-1, 0] = [2, 1, 0]
        count[-1] = [3, 0]
    elif case == 'empty':
        members = members[:, :0]
        count, parents = count[:, :0], parents[:, :0]
        species = species[:, :, 0]
    elif case == 'multiple':
        members[:, 1] = [5, 4, -1]
        valid[:, 2] = False
        count[:, 0] = 3
        position[:, :2, 1] = GRID['origin'][1]
    elif case == 'two_splits':
        valid[:, 4:] = False
        count[:] = [2, 3]
        mass[:, 4:] = np.nan
        position[:, 4:] = np.nan
    fraction = np.full((*count.shape, 3), np.nan, np.float32)
    offset = np.full((*fraction.shape, 3), np.nan, np.float32)
    for width, values in enumerate(((), (1.,), (.25, .75), (.2, .3, .5))):
        active = count == width
        fraction[active, :width] = values
        offset[active, :width] = rng.uniform(-.1, .1, (active.sum(), width, 3))
    if case == 'invalid':
        fraction[0, 0, 1] = .5
        offset[1, 0, 0, 2] = np.nan
        fraction[2, 0, 0] = -1
    if case == 'zero':
        members, fraction, offset = members[:, :, :0], fraction[:, :, :0], offset[:, :, :0]
    state = (position, velocity, mass, mass / 3, phase, valid, gradient, affine, history, ids, species)
    if case == 'wide':
        state = tuple(np.take(value, np.arange(16) % 6, axis=1) for value in state)
        state[9][:, 6:] = 100 + np.arange(10)
        members[:, 0] = [15, 10, 11]
        parents[:, 0] = 14
    return (*state, serial, members, parents, count, fraction, offset)


def replay(program, data, launch):
    batches = [launch(program, args) for args in program.batches(data)]
    assert len(batches) == (data.nenv + 127) // 128
    return tuple(np.concatenate(parts).reshape(-1, *getattr(data, name).shape[1:])[:data.nenv]
                 for name, parts in zip(program.writes, zip(*batches, strict=True), strict=True))


def compare(actual, expected):
    from neuron_sim.mpm.domain.mpm_joint_resample import kernel as device

    changed = expected[16].copy()
    env, group, child = np.nonzero(expected[13] >= 0)
    changed[env, expected[13][env, group, child]] = True
    peak = 0.
    for index, (name, result, target) in enumerate(zip(device.BINDING.writes, actual, expected, strict=True)):
        assert result.shape == target.shape
        if target.dtype.kind != 'f':
            np.testing.assert_array_equal(result, target, err_msg=name)
            continue
        assert result.dtype == target.dtype == np.float32
        if index < 11:
            fixed = ~changed | ~expected[5]
            np.testing.assert_array_equal(result[fixed].view(np.uint32), target[fixed].view(np.uint32), err_msg=name)
        finite = np.isfinite(target)
        np.testing.assert_array_equal(result[~finite], target[~finite], err_msg=name)
        values = target[finite].astype(np.float64)
        error = abs(result[finite] - values) / (16 * np.finfo(np.float32).eps * (1 + abs(values)))
        ratio = error.max(initial=0.)
        assert ratio <= 1., (name, ratio)
        peak = max(peak, ratio)


@pytest.fixture(scope='module')
def programs():
    return {}


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,batch', CASES)
def test_joint(level, case, batch, programs, request):
    from neuron_sim.mpm.domain.mpm_joint_resample import kernel as device
    from neuron_sim.runtime import conv as _conv
    from tests.support.kernel_contract_checks import simulator_only

    fields = scene(case, batch)
    spec, data = device.prepare(*fields, **GRID)
    if spec not in programs:
        programs[spec] = device.build(spec)
    program = programs[spec]
    assert device.BINDING is reference.BINDING
    assert 0 < program.sbuf_peak <= _conv.CAPACITY
    for frame in range(2 if case == 'repeat' else 1):
        expected = reference.run(*fields, **GRID)
        if level == 'nki':
            with simulator_only():
                result = program.simulate(data)
            outputs = tuple(getattr(result, name) for name in program.writes)
        else:
            outputs = replay(program, data, request.getfixturevalue('compiled'))
        actual = device.unpack(fields, outputs)
        compare(actual, expected)
        if case == 'repeat' and frame == 0:
            fields = (*actual[:12], *fields[12:])
            fields[12][:, 0] = [4, 5, -1]
            fields[13][:, 0] = 1
            fields[16][:, 0, :2] *= -1
            fields = (*fields[:5], fields[5].astype(bool), *fields[6:])
            next_spec, data = device.prepare(*fields, **GRID)
            assert next_spec == spec
