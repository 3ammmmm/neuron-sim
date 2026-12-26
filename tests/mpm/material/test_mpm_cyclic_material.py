"""Closed-form paths and independent force sums for directional MPM fatigue.

The kernel cases run independent feedback loops for the cyclic material at the two NKI execution levels.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.mpm.material.mpm_cyclic_material.reference import mpm_cyclic_material


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def inputs(dtype, environments=1, particles=1, slots=0):
    shape = (environments, particles)
    return dict(deformation_gradient=np.tile(np.eye(3, dtype=dtype), (*shape, 1, 1)),
                reference_direction=[1, 0, 0], reference_volume=2, modulus=8, rate=0.25, residual=0.25,
                node_index=np.zeros((*shape, slots), dtype=int),
                weight_gradient=np.zeros((*shape, slots, 3), dtype=dtype),
                particle_valid=np.ones(shape, bool), neighbor_valid=np.ones((*shape, slots), bool), nnode=3)


@pytest.mark.parametrize('axis', range(3))
@pytest.mark.parametrize(('stretch', 'directions', 'events'), [
    ([8, 9, 10, 10, 10, 11, 12, 12], '0+++++++', {}),
    ([8, 10, 10, 8, 6, 6, 8, 10, 8, 6, 8], '0++---++--+', {3: 10, 6: 6, 8: 10, 10: 6}),
    ([6, 5, 7, 8, 11, 10, 10, 9, 10, 12, 8], '--+++---++-', {2: 5, 5: 11, 8: 9, 10: 12}),
    ([12, 11, 10, 9, 8, 7, 6, 5, 5], '+--------', {1: 12}),
])
def test_event_ledger(dtype, axis, stretch, directions, events):
    args = inputs(dtype)
    args['reference_direction'] = -2 * np.eye(3)[axis]
    peaks = [8]
    ranges = []
    max_ratio = 0
    for step, numerator in enumerate(stretch):
        args['deformation_gradient'][..., axis, axis] = numerator / 8
        result = mpm_cyclic_material(**args)
        if step in events:
            peaks.append(events[step])
            ranges.append(abs(peaks[-1] ** 2 - peaks[-2] ** 2) / 128)
        load = (numerator ** 2 - 64) / 128
        total = sum(value ** 2 for value in ranges)
        last = ranges[-1] if ranges else 0
        damage = total / 4
        stiffness = 8 - 6 * damage
        assert result.valid.item() and result.turning.item() == (step in events)
        assert result.amplitude.item() == (last if step in events else 0)
        assert result.load.item() == load and result.stiffness.item() == stiffness
        expected = (load, {'0': 0, '+': 1, '-': -1}[directions[step]], (peaks[-1] ** 2 - 64) / 128,
                    last, total, damage)
        for field, value in zip(result.history, expected, strict=True):
            assert field.shape == (1, 1) and field.item() == value
        assert result.history.direction.dtype == np.int8
        for field in (*result.history, result.load, result.amplitude, result.stiffness, result.piola,
                      result.tau, result.slot_force, result.grid_force):
            if field is not result.history.direction:
                assert field.dtype == dtype
        first = np.zeros((3, 3))
        first[axis, axis] = stiffness * load * numerator / 8
        for actual, reference in ((result.piola, first), (result.tau, first * numerator / 8)):
            if dtype == np.float32:
                ratio = np.abs(actual[0, 0] - reference) / (16 * np.finfo(np.float32).eps * (abs(reference) + 1))
                assert ratio.max() <= 1
                max_ratio = max(max_ratio, ratio.max())
            else:
                np.testing.assert_array_equal(actual[0, 0], reference)
        args['history'] = result.history


@pytest.mark.parametrize(('rate', 'residual', 'damage', 'stiffness'), [(0, 0, 0, 8), (8, 0, 1, 0), (8, 0.25, 1, 2)])
def test_saturation_and_zero_strain(dtype, rate, residual, damage, stiffness):
    args = inputs(dtype, slots=1)
    args.update(rate=rate, residual=residual)
    args['weight_gradient'][...] = [1, -1, 0]
    for stretch in [1.5, 1, 1, 0.5, 1, 1.5]:
        args['deformation_gradient'][..., 0, 0] = stretch
        result = mpm_cyclic_material(**args)
        if 'history' in args:
            assert result.history.damage.item() == damage
            assert result.stiffness.item() == stiffness
            expected = -2 * stiffness * (stretch ** 2 - 1) / 2 * stretch ** 2
            np.testing.assert_array_equal(result.grid_force[0, 0], [expected, 0, 0])
        args['history'] = result.history
    assert result.history.sum_squared.item() == 0.625 ** 2 + 1


@pytest.mark.parametrize('environments', [1, 7, 129])
def test_shared_grid(dtype, environments):
    args = inputs(dtype, environments, 3, 4)
    args['reference_direction'] = [[1, 1, 0], [0, 0, 2], [1, 0, 0]]
    args['deformation_gradient'][:, 0, 0, 1] = 0.5
    args['deformation_gradient'][:, 1, 2, 2] = 0.5
    args['deformation_gradient'][:, 2, 0, 0] = 1.25
    args['modulus'] = (1 + np.arange(environments)[:, None] % 13) * np.array([1, 2, 4])
    args['reference_volume'] = np.array([0.7, 1.2, 0.3], dtype=dtype)
    args['node_index'][...] = [0, 1, 0, 2]
    args['weight_gradient'][...] = [[1, 0, 1], [0, 2, -1], [1, 1, 0], [-2, -3, 0]]
    result = mpm_cyclic_material(**args)
    grid = np.zeros((environments, 3, 3))
    magnitude = np.zeros_like(grid)
    slots = np.zeros(result.slot_force.shape)
    for env, moduli in enumerate(args['modulus']):
        for particle, (load, vector, divisor) in enumerate([(5/16, [1.5, 1, 0], 2), (-3/8, [0, 0, 1], 4),
                                                            (9/32, [1.25, 0, 0], 1)]):
            assert result.load[env, particle] == load
            stress = moduli[particle] * load * np.outer(vector, vector) / divisor
            np.testing.assert_array_equal(result.tau[env, particle], stress)
            for slot, node in enumerate([0, 1, 0, 2]):
                gradient = args['weight_gradient'][env, particle, slot].astype(float)
                force = -float(args['reference_volume'][particle]) * stress.dot(gradient)
                slots[env, particle, slot] = force
                grid[env, node] += force
                magnitude[env, node] += abs(force)
    for actual, reference, scale in [(result.slot_force, slots, abs(slots)), (result.grid_force, grid, magnitude)]:
        assert actual.dtype == dtype and actual.shape == reference.shape
        if dtype == np.float32:
            ratio = abs(actual - reference) / (16 * np.finfo(np.float32).eps * (scale + 1))
            assert ratio.max() <= 1
        else:
            np.testing.assert_array_equal(actual, reference)


def test_staggered_reversals(dtype):
    args = inputs(dtype, 129, 3, 1)
    args['weight_gradient'][...] = [1, 0, 0]
    args['deformation_gradient'][..., 0, 0] = [1.5, 0.5, 1.25]
    initial = mpm_cyclic_material(**args).history
    args['history'] = initial
    active = (np.arange(129)[:, None] + np.arange(3)) % 4 != 0
    args['particle_valid'] = active
    args['deformation_gradient'][..., 0, 0] = [1.25, 0.75, 1.25]
    args['node_index'][~active] = -1
    result = mpm_cyclic_material(**args)
    turning = active & [True, True, False]
    expected_damage = turning * np.array([25 / 256, 9 / 256, 0])
    np.testing.assert_array_equal(result.valid, active)
    np.testing.assert_array_equal(result.turning, turning)
    np.testing.assert_array_equal(result.history.damage, expected_damage)
    np.testing.assert_array_equal(result.history.direction, np.where(turning, [-1, 1, 1], [1, -1, 1]))
    np.testing.assert_array_equal(result.history.previous,
                                  np.where(active, [9 / 32, -7 / 32, 9 / 32], [5 / 8, -3 / 8, 9 / 32]))
    np.testing.assert_array_equal(initial.damage, 0)
    stress = (8 - 6 * expected_damage) * [225 / 512, -63 / 512, 225 / 512]
    np.testing.assert_array_equal(result.grid_force[:, 0, 0], (-2 * active * stress).sum(axis=1))
    held = mpm_cyclic_material(**(args | {'history': result.history}))
    np.testing.assert_array_equal(held.history, result.history)
    np.testing.assert_array_equal(held.grid_force, result.grid_force)
    assert not held.turning.any() and not held.amplitude.any()


def test_rotation_and_axis_scale(dtype):
    args = inputs(dtype, slots=1)
    rotation = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], dtype=dtype)
    args['deformation_gradient'][...] = rotation
    args['reference_direction'] = [1, 1, 0]
    pure = mpm_cyclic_material(**args)
    assert pure.valid.item() and not pure.load.any() and not pure.piola.any()
    assert not pure.history.direction.any()
    args['deformation_gradient'][...] = [[1, 0.5, 0], [0, 1, 0], [0, 0, 1]]
    args['weight_gradient'][...] = [1, 2, 3]
    original = mpm_cyclic_material(**args)
    args.update(history=original.history, reference_direction=[-4, -4, 0])
    args['deformation_gradient'] = rotation @ args['deformation_gradient']
    args['weight_gradient'] = args['weight_gradient'] @ rotation.T
    rotated = mpm_cyclic_material(**args)
    np.testing.assert_array_equal(rotated.history, original.history)
    np.testing.assert_array_equal(rotated.piola, rotation @ original.piola)
    np.testing.assert_array_equal(rotated.tau, rotation @ original.tau @ rotation.T)
    np.testing.assert_array_equal(rotated.grid_force, original.grid_force @ rotation.T)


def test_freeze_and_resume(dtype):
    args = inputs(dtype, particles=7, slots=1)
    for stretch in [1.5, 0.75]:
        args['deformation_gradient'][..., 0, 0] = stretch
        args['history'] = mpm_cyclic_material(**args).history
    saved = tuple(field.copy() for field in args['history'])
    args['deformation_gradient'][0, :, 0, 0] = [1, -1, 0, np.nan, 1, 1, 1]
    args['particle_valid'][0, 0] = False
    args['reference_direction'] = [[1, 0, 0]] * 4 + [[0, 0, 0]] + [[1, 0, 0]] * 2
    args['rate'] = [1, 1, 1, 1, 1, -1, 1]
    args['weight_gradient'][...] = 1
    args['weight_gradient'][0, -1] = np.inf
    args['node_index'][...] = -1
    frozen = mpm_cyclic_material(**args)
    assert not frozen.valid.any()
    for field in frozen:
        if field is not frozen.history:
            assert not field.any()
    np.testing.assert_array_equal(frozen.history, saved)
    resumed = mpm_cyclic_material(**inputs(dtype, particles=7), history=frozen.history)
    assert resumed.turning.all()
    np.testing.assert_array_equal(resumed.amplitude, 27 / 32)
    np.testing.assert_array_equal(args['history'], saved)


@pytest.mark.parametrize('bad_node', [-1, 3])
def test_only_active_indices(dtype, bad_node):
    args = inputs(dtype, slots=2)
    args['node_index'][...] = bad_node
    args['neighbor_valid'][..., 0] = False
    args['weight_gradient'][..., 0, :] = np.nan
    args['deformation_gradient'][..., 0, 0] = 0.5
    result = mpm_cyclic_material(**args)
    assert result.valid.item() and result.history.direction.item() == -1
    assert not result.grid_force.any()
    args['weight_gradient'][..., 1, :] = 1
    with pytest.raises(IndexError):
        mpm_cyclic_material(**args)


CASES = {
    'monotone': (1, [1., 1.125, 1.25]),
    'cycle': (7, [1.25, .875, .75, 1.125, .875]),
    'hold': (7, [.875, .875, 1.25, 1.25, 1.]),
    'inactive': (7, [1.25, .875, 1.125, .75]),
    'saturation': (1, [1.5, .5, 1.25]),
    'tail': (129, [1.125, .875, 1.25]),
    'invalid': (7, [1.125, 1.25, .75]),
    'mixed': (7, [1.125, .875, 1.25]),
}


def _frame(case, nenv, step, stretch):
    def batch(values, dtype=np.float32):
        return np.repeat(np.array([values], dtype), nenv, axis=0)

    matrix = batch([np.eye(3)] * 3)
    matrix[:, 0, 0, 0] = stretch
    matrix[:, 1, 1, 1] = 2 - stretch
    matrix[:, 2, 2, 2] = stretch
    matrix[:, 2, 0, 2] = .125
    axis = batch([[2, 0, 0], [0, -1, 0], [0, 0, .5]])
    volume = batch([.25, .5, .125])
    modulus = batch([2, 1, 3])
    rate = batch([.5, 1, .25])
    nodes = batch([[1, 2], [2, 1], [1, 1]], np.int32)
    gradient = batch([[[1, .25, -.5], [-1, -.25, .5]], [[1, -1, .5], [.5, 1, 0]], [[0, .5, 1], [.5, 0, -.25]]])
    particles = np.ones((nenv, 3), bool)
    neighbors = np.ones(nodes.shape, bool)
    if case == 'inactive' and step in (1, 2):
        particles[::2, 0] = False
        matrix[::2, 0] = np.nan
        neighbors[:, 1] = False
        gradient[:, 1] = np.nan
        nodes[:, 1] = -1
        gradient[:, 2, 1] = 0
        nodes[:, 2, 1] = 99
    if case == 'invalid' and step == 1:
        volume[0, 0] = 0
        modulus[1, 0] = np.inf
        rate[2, 0] = -1
        axis[3, 0] = 0
        matrix[4, 0, 1, 1] = -1
        gradient[5, 0, 1] = np.nan
        matrix[6, 0, 0, 0] = 1e12
    if case == 'tail':
        env = np.arange(nenv)
        matrix[:, 0, 0, 0] += env / 1024
        matrix[1::2, 1, 1, 1] = stretch
        nodes[:, 0, 0] = (env + step) % 4
        modulus[:, 2] += env / 256
        neighbors[::3, 1, 0] = False
    if case == 'mixed':
        rng = np.random.default_rng(151 + step)
        matrix += rng.uniform(-.08, .08, matrix.shape)
        axis += rng.uniform(-.25, .25, axis.shape)
        gradient[:] = rng.uniform(-1, 1, gradient.shape)
        nodes[:] = rng.integers(4, size=nodes.shape)
        rate[:] = rng.uniform(.2, .8, rate.shape)
    if case == 'saturation':
        rate[:] = 10
    return dict(deformation_gradient=matrix, reference_direction=axis, reference_volume=volume, modulus=modulus,
                rate=rate, node_index=nodes, weight_gradient=gradient, particle_valid=particles,
                neighbor_valid=neighbors, nnode=4, residual=.125)


def _compiled(kernel, data, folder):
    from tests.support.compiled import compile_trn2, instruction_counts

    chunks = []
    for batch, inputs in enumerate(kernel.batches(data)):
        path = folder / str(batch)
        path.mkdir(parents=True)
        neff, values = compile_trn2(kernel.function, *inputs, artifacts_dir=str(path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0 and instruction_counts(path)
        chunks.append(values)
    outputs = {}
    for name, parts in zip(kernel.writes, zip(*chunks, strict=True), strict=True):
        host = getattr(data, name)
        values = np.concatenate(parts).reshape(-1, *host.shape[1:])[:data.nenv]
        assert values.dtype == (np.float32 if host.dtype == np.float32 else np.int32)
        if host.dtype == bool:
            assert np.isin(values, [0, 1]).all()
        outputs[name] = values.astype(host.dtype)
    return data.replace(**outputs)


def _check(actual, expected, args):
    from neuron_sim.mpm.material.mpm_cyclic_material import kernel as cyclic

    invalid = ~expected.valid
    inactive = invalid[..., None] | ~args['neighbor_valid'] | ~np.any(args['weight_gradient'] != 0, axis=-1)
    terms = np.zeros_like(expected.grid_force, dtype=np.float64)
    env, particle, slot = np.nonzero(~inactive)
    node = args['node_index'][env, particle, slot]
    np.add.at(terms, (env, node), abs(expected.slot_force[~inactive].astype(np.float64)))
    worst = (0., '', 0)
    for name in cyclic.BINDING.writes:
        got, ref = (getattr(item.history if name in cyclic.HISTORY else item, name) for item in (actual, expected))
        assert got.shape == ref.shape and got.dtype == ref.dtype, name
        if ref.dtype != np.float32 or not ref.size:
            np.testing.assert_array_equal(got, ref, err_msg=name)
            continue
        mask = invalid
        if name == 'grid_force':
            mask = terms == 0
        elif name == 'slot_force':
            mask = inactive
        elif name == 'amplitude':
            mask = ~expected.turning
        np.testing.assert_array_equal(got[mask].view(np.uint32), ref[mask].view(np.uint32), err_msg=name)
        scale = terms if name == 'grid_force' else abs(ref.astype(np.float64))
        ratio = abs(got.astype(np.float64) - ref) / (16 * np.finfo(np.float32).eps * (1 + scale))
        where = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, where, got[where], ref[where], ratio.max())
        worst = max(worst, (float(ratio.max()), name, int(where[0])))


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', CASES)
def test_frames(case, level, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.mpm.material.mpm_cyclic_material import kernel as cyclic
    from tests.support.kernel_contract_checks import simulator_only

    nenv, stretches = CASES[case]
    kernel = history = reference = None
    for step, stretch in enumerate(stretches):
        args = _frame(case, nenv, step, stretch)
        expected = mpm_cyclic_material(**args, history=reference)
        model, data = cyclic.prepare(**args, history=history)
        if kernel is None:
            kernel = cyclic.build(model)
            assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        if level == 'nki':
            with simulator_only():
                output = kernel.simulate(data)
        else:
            output = _compiled(kernel, data, tmp_path / str(step))
        actual = cyclic.result(output, model.nneighbor)
        _check(actual, expected, args)
        history, reference = actual.history, expected.history


@pytest.mark.simulator
def test_nki_stale_history():
    from neuron_sim.mpm.material.mpm_cyclic_material import kernel as cyclic
    from tests.support.kernel_contract_checks import simulator_only

    args = _frame('cycle', 1, 0, 1.25)
    with simulator_only():
        previous = cyclic.run(**args).history
    args = _frame('cycle', 1, 1, .875)
    expected = mpm_cyclic_material(**args, history=previous)
    with simulator_only():
        wrong = cyclic.run(**args, history=previous._replace(direction=np.zeros_like(previous.direction)))
    with pytest.raises(AssertionError, match='turning'):
        _check(wrong, expected, args)


@pytest.mark.simulator
def test_nki_active_index():
    from neuron_sim.mpm.material.mpm_cyclic_material import kernel as cyclic

    args = _frame('cycle', 1, 0, 1.25)
    args['node_index'][0, 0, 0] = -1
    with pytest.raises(IndexError, match='outside grid'):
        cyclic.run(**args)


@pytest.mark.simulator
def test_nki_empty_stencil_and_invalid_history():
    from neuron_sim.mpm.material.mpm_cyclic_material import kernel as cyclic
    from tests.support.kernel_contract_checks import simulator_only

    args = _frame('cycle', 1, 0, 1.25)
    for name in ('node_index', 'weight_gradient', 'neighbor_valid'):
        args[name] = args[name][:, :, :0]
    args.update(reference_direction=[1, 0, 0], modulus=2, rate=.5)
    with simulator_only():
        first = cyclic.run(**args)
    assert first.load[0, 0] == 9 / 32 and first.slot_force.shape == (1, 3, 0, 3)
    history = first.history
    history.direction[0, 1] = 2
    history.damage[0, 2] = 1.25
    args['deformation_gradient'][0, :, 0, 0] = .875
    expected = mpm_cyclic_material(**args, history=history)
    with simulator_only():
        actual = cyclic.run(**args, history=history)
    _check(actual, expected, args)
    assert actual.turning[0, 0] and not actual.valid[0, 1:].any()
