"""Compare both NKI execution levels to the float32 interface ledger.

Two-reservoir solutions and independent per-environment energy ledgers.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.coupling.deformable.sph_mpm_heat_exchange.reference import sph_mpm_heat_exchange


def _inputs(case, count):
    from neuron_sim.coupling.deformable.sph_mpm_heat_exchange.kernel import BINDING

    def repeat(values, dtype=np.float32):
        return np.repeat(np.array(values, dtype)[None], count, axis=0)

    env = np.arange(count, dtype=np.int32)
    data = SimpleNamespace(
        nenv=count, particle_temperature=repeat([12, 80, 39]), grid_temperature=repeat([60, 9, 35, 41]),
        particle_capacity=repeat([2, 5, 3.5]), grid_capacity=repeat([7, 4.5, 8, 1.5]),
        node_index=repeat([[0, 1, 0], [2, 0, 3], [1, 3, 1]], np.int32),
        conductance=repeat([[1.5, 2, 4], [.25, 3, 1], [1.25, 2.75, .5]]),
        dt=np.where(env % 2, .0625, 2.).astype(np.float32), particle_valid=np.ones((count, 3), bool),
        grid_valid=np.ones((count, 4), bool), neighbor_valid=np.ones((count, 3, 3), bool))
    data.node_index[:, 1, 2] = (env + 3) % 4
    data.particle_temperature[:, 0] += env * .125
    data.conductance[:, 2, 0] += env % 3
    if case == 'pair':
        for name in BINDING.reads:
            value = getattr(data, name)
            if value.ndim == 3:
                setattr(data, name, value[:, :1, :1])
            elif value.ndim == 2:
                setattr(data, name, value[:, :1])
        data.dt[:] = 20
    elif case == 'equilibrium':
        data.particle_temperature[:] = data.grid_temperature[:] = 37
    elif case == 'insulated':
        data.conductance[:] = 0
        data.conductance[1] = -1
        data.conductance[2] = 3
        data.dt[2] = 0
    elif case == 'invalid':
        data.particle_temperature[1, 1] = np.nan
        data.grid_temperature[1, 0] = -np.inf
        data.particle_capacity[2] = [0, np.inf, -2]
        data.grid_capacity[3] = [np.nan, -1, 0, 2]
        data.conductance[4, 1] = [np.nan, np.inf, -1]
        data.particle_valid[5, 1] = False
        data.grid_valid[5, 0] = False
        data.neighbor_valid[5, 2, 0] = False
        data.node_index[5, 2, 0] = -99
        data.particle_temperature[5, 1] = -0.
    return data


def _valid(data):
    valid = np.zeros_like(data.neighbor_valid)
    for env, particle, slot in np.argwhere(data.neighbor_valid):
        node = data.node_index[env, particle, slot]
        coeff = data.conductance[env, particle, slot]
        cap = data.particle_capacity[env, particle]
        grid_cap = data.grid_capacity[env, node]
        valid[env, particle, slot] = (
            data.particle_valid[env, particle] and data.grid_valid[env, node]
            and 0 < coeff < np.inf and 0 < cap < np.inf and 0 < grid_cap < np.inf
            and np.isfinite(data.particle_temperature[env, particle])
            and np.isfinite(data.grid_temperature[env, node]))
    return valid


def _run(kernel, data, level, folder):
    batches = []
    for batch, args in enumerate(kernel.batches(data)):
        if level == 'nki':
            result = kernel.simulate_batch(*args)
        else:
            from tests.support.compiled import compile_trn2

            directory = folder / str(batch)
            directory.mkdir(parents=True)
            neff, result = compile_trn2(kernel.function, *args, artifacts_dir=str(directory), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
        batches.append(result)
    assert len(batches) == (data.nenv + 127) // 128
    outputs = []
    for name, chunks in zip(kernel.writes, zip(*batches, strict=True), strict=True):
        values = np.concatenate(chunks)[:, 0]
        assert values.dtype == (np.int32 if name == 'edge_valid' else np.float32)
        padding = values[data.nenv:]
        np.testing.assert_array_equal(padding, np.broadcast_to(values[0], padding.shape))
        outputs.append(values[:data.nenv] if name in ('heat_flow', 'heat', 'edge_valid')
                       else values[:data.nenv, :, 0])
    return outputs


def _check(data, expected, actual, step):
    valid = _valid(data)
    np.testing.assert_array_equal(actual[-1], valid.astype(np.int32), strict=True)
    magnitude = np.abs(expected.heat.astype(np.float64))
    grid_terms = np.zeros_like(expected.grid_heat, dtype=np.float64)
    env, particle, slot = np.nonzero(valid)
    np.add.at(grid_terms, (env, data.node_index[env, particle, slot]), magnitude[env, particle, slot])
    sums = {'particle_heat': magnitude.sum(axis=2), 'grid_heat': grid_terms}
    for name, got, ref in zip(expected._fields, actual[:-1], expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        finite = np.isfinite(ref)
        np.testing.assert_array_equal(got[~finite], ref[~finite])
        scale = sums.get(name, np.abs(ref.astype(np.float64)))
        bound = 16 * np.finfo(np.float32).eps * (scale + 1) * (step if name in sums else 1)
        ratio = np.zeros_like(scale)
        ratio[finite] = np.abs(got[finite].astype(np.float64) - ref[finite]) / bound[finite]
        assert ratio.max() <= 1, name
        if name in ('heat_flow', 'heat'):
            fixed = ~valid
        elif name.endswith('_temperature'):
            fixed = getattr(expected, name.replace('temperature', 'heat')) == 0
        else:
            fixed = scale == 0
        np.testing.assert_array_equal(got[fixed].view(np.uint32), ref[fixed].view(np.uint32))


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count', [('pair', 1), ('shared', 7), ('equilibrium', 1), ('insulated', 3),
                                       ('invalid', 7), ('consecutive', 5), ('tail', 129)])
def test_exchange(level, case, count, monkeypatch, tmp_path):
    from neuron_sim.coupling.deformable.sph_mpm_heat_exchange.kernel import BINDING, build
    from neuron_sim.runtime.conv import CAPACITY

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    data = _inputs(case, count)
    kernel = build(nparticle=data.node_index.shape[1], nnode=data.grid_temperature.shape[1],
                   nneighbor=data.node_index.shape[2])
    assert 0 < kernel.sbuf_peak <= CAPACITY
    reference = _inputs(case, count)
    for step in range(1, 3 if case == 'consecutive' else 2):
        expected = sph_mpm_heat_exchange(*(getattr(reference, name) for name in BINDING.reads))
        actual = _run(kernel, data, level, tmp_path / str(step))
        _check(reference, expected, actual, step)
        if case == 'pair':
            equilibrium = (2 * 12 + 7 * 60) / 9
            assert actual[0][0, 0, 0] == 72
            for temperature in actual[4:6]:
                assert abs(float(temperature[0, 0]) - equilibrium) <= 16 * np.finfo(np.float32).eps * (equilibrium + 1)
        if case == 'consecutive':
            data.particle_temperature, data.grid_temperature = actual[4:6]
            reference.particle_temperature, reference.grid_temperature = expected[4:6]
            for state in (data, reference):
                state.node_index[:, 0, 1] = 3
                state.conductance[:, 1, 2] *= 2
                state.neighbor_valid[:, 2, 1] = False


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def case(dtype, particles, nodes, cp, cg, indices, conductance, dt):
    index = np.array([indices], np.int32)
    return dict(particle_temperature=np.array([particles], dtype), grid_temperature=np.array([nodes], dtype),
                particle_capacity=np.array([cp], dtype), grid_capacity=np.array([cg], dtype),
                node_index=index, conductance=np.asarray(conductance, dtype), dt=dt,
                particle_valid=np.ones(index.shape[:2], bool), grid_valid=np.ones((1, len(nodes)), bool),
                neighbor_valid=index >= 0)


def reference(particle_temperature, grid_temperature, particle_capacity, grid_capacity,
              node_index, conductance, dt, particle_valid, grid_valid, neighbor_valid):
    particles, grid = particle_temperature.astype(float), grid_temperature.astype(float)
    cp, cg = particle_capacity.astype(float), grid_capacity.astype(float)
    flow = np.zeros(node_index.shape)
    energy = np.zeros_like(flow)
    gain, received = np.zeros_like(particles), np.zeros_like(grid)
    magnitude, incoming = np.zeros_like(gain), np.zeros_like(received)
    coeff = np.broadcast_to(conductance, flow.shape).astype(float)
    for env, step in enumerate(np.broadcast_to(dt, (len(grid),)).astype(float)):
        links = []
        for particle, slots in enumerate(node_index[env]):
            for slot, node in enumerate(slots):
                key = env, particle, slot
                if not (particle_valid[env, particle] and neighbor_valid[key] and coeff[key] > 0):
                    continue
                if grid_valid[env, node]:
                    links.append((particle, node, key, coeff[key]))
        for particle, node, key, value in links:
            left, right = (env, particle), (env, node)
            total_left = sum(link[3] for link in links if link[0] == particle)
            total_right = sum(link[3] for link in links if link[1] == node)
            budget = cp[left] * cg[right] / (total_left * cg[right] + total_right * cp[left])
            delta = grid[right] - particles[left]
            flow[key] = value * delta
            amount = min(step * value, budget * value) * delta
            energy[key] = amount
            gain[left] += amount
            received[right] -= amount
            magnitude[left] += abs(amount)
            incoming[right] += abs(amount)
    return (flow, energy, gain, received, particles + gain / cp, grid + received / cg), magnitude, incoming


def check(args):
    expected, magnitude, incoming = reference(**args)
    with np.errstate(all='raise'):
        result = sph_mpm_heat_exchange(**args)
    dtype = args['particle_temperature'].dtype
    peak = 0.

    def compare(actual, target, scale):
        nonlocal peak
        if dtype == np.float64:
            np.testing.assert_array_equal(actual, target)
        else:
            ratio = abs(actual.astype(float) - target) / (16 * np.finfo(np.float32).eps * (scale + 1))
            peak = max(peak, ratio.max(initial=0.))
            assert np.all(ratio <= 1), ratio.max()

    scales = abs(expected[0]), abs(expected[1]), magnitude, incoming, abs(expected[4]), abs(expected[5])
    for actual, target, scale in zip(result, expected, scales, strict=True):
        assert actual.dtype == dtype and actual.shape == target.shape
        compare(actual, target, scale)
        np.testing.assert_array_equal(actual[scale == 0], target[scale == 0])
    before = np.zeros(len(magnitude))
    after = np.zeros_like(before)
    terms = np.zeros_like(before)
    for side, new, target, changes in zip(('particle', 'grid'), result[-2:], expected[-2:],
                                          (magnitude, incoming), strict=True):
        old = args[side + '_temperature']
        fixed = changes == 0
        assert old[fixed].tobytes() == new[fixed].tobytes()
        capacity = args[side + '_capacity'].astype(float)
        before += (capacity * old).sum(axis=1)
        after += (capacity * new).sum(axis=1)
        terms += (capacity * (abs(old.astype(float)) + abs(target))).sum(axis=1)
    compare(after - before, np.zeros_like(before), terms)
    balance = result.particle_heat.astype(float).sum(axis=1) + result.grid_heat.astype(float).sum(axis=1)
    reference_balance = expected[2].sum(axis=1) + expected[3].sum(axis=1)
    compare(balance, reference_balance, abs(expected[2]).sum(axis=1) + abs(expected[3]).sum(axis=1))
    return result


@pytest.mark.parametrize('left,right,coeff,dt', [
    (12, 4, 2, .125), (4, 12, 2, .125), (12, 4, 8, 10), (4, 12, 8, 10),
    (8, 8, 10, 1), (8, 4, 0, 1), (8, 4, 1, 0), (12, 4, 3, .5),
])
def test_pair(dtype, left, right, coeff, dt):
    result = check(case(dtype, [left], [right], [2], [6], [[0]], coeff, dt))
    equilibrium = (2 * left + 6 * right) / 8
    fraction = min(1., coeff * dt * (1 / 2 + 1 / 6))
    np.testing.assert_array_equal(result.particle_temperature, [[dtype(left + fraction * (equilibrium - left))]])
    np.testing.assert_array_equal(result.grid_temperature, [[dtype(right + fraction * (equilibrium - right))]])


@pytest.mark.parametrize('reverse', [False, True])
def test_shared_limit(dtype, reverse):
    if reverse:
        args = case(dtype, [16], [0, 0, 0], [1], [1, 1, 1], [[0, 1, 2]], 1, 100)
    else:
        args = case(dtype, [0, 0, 0], [16], [1, 1, 1], [1], [[0], [0], [0]], 1, 100)
    result = check(args)
    for temperature in result[-2:]:
        np.testing.assert_array_equal(temperature, 4)


def test_mixed_limits(dtype):
    args = case(dtype, [0, 16], [8, 32], [1, 4], [1, 4], [[0, 1], [0, 1]], [[3, 1], [1, 3]], .25)
    result = check(args)
    np.testing.assert_array_equal(result.heat, [[[3, dtype(6.4)], [dtype(-1.6), 12]]])


def test_shared_two_steps(dtype):
    args = case(dtype, [4, 20], [12, 28], [2, 4], [4, 2], [[0, 1, 0], [0, 1, -1]],
                [[1, 2, 1], [2, 1, 0]], .125)
    expected = args.copy()
    for _ in range(2):
        target = reference(**expected)[0]
        for value in args.values():
            np.asarray(value).setflags(write=False)
        result = check(args)
        for actual, wanted in zip(result, target, strict=True):
            np.testing.assert_array_equal(actual, wanted)
        expected.update(particle_temperature=target[4], grid_temperature=target[5])
        args.update(particle_temperature=result.particle_temperature, grid_temperature=result.grid_temperature)


def test_local_disable(dtype):
    args = case(dtype, [12, 20, -0.], [4, 0, -0.], [1, 1, 1], [1, 1, 1],
                [[0, 1, 2], [0, 99, 1], [-5, 8, 0]], 1, 10)
    args['particle_valid'][0, 2] = args['grid_valid'][0, 2] = False
    args['neighbor_valid'][0, 1, 1] = False
    args['conductance'] = np.array([[1, 0, 4], [0, 4, 1], [1, 1, 1]], dtype)
    result = check(args)
    np.testing.assert_array_equal(result.grid_temperature, [[8, 10, 0]])


def test_bad_endpoints(dtype):
    args = case(dtype, [12, np.nan, 9, 8], [4, np.inf, 6, 7], [1, 1, 0, np.nan], [1, 1, -1, np.inf],
                [[0, 1, 2, 3], [0]*4, [0]*4, [0]*4], 1, 2)
    with np.errstate(all='raise'):
        result = sph_mpm_heat_exchange(**args)
    np.testing.assert_array_equal(result.particle_temperature, [[8, np.nan, 9, 8]])
    np.testing.assert_array_equal(result.grid_temperature, [[8, np.inf, 6, 7]])
    expected = np.zeros((1, 4, 4))
    expected[0, 0, 0] = -4
    np.testing.assert_array_equal(result.heat, expected)


def test_empty(dtype):
    check(case(dtype, [4, 8], [], [2, 4], [], [[], []], 1, 1))


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_environments(dtype, nenv):
    rng = np.random.default_rng(122 + nenv)
    shape = nenv, 5, 3
    args = dict(node_index=rng.integers(0, 4, shape, dtype=np.int32), neighbor_valid=rng.random(shape) > .2,
                conductance=rng.integers(0, 5, shape).astype(dtype), dt=rng.integers(0, 4, nenv).astype(dtype) / 256)
    for side, count in [('particle', 5), ('grid', 4)]:
        size = nenv, count
        args[side + '_temperature'] = rng.integers(1, 100, size).astype(dtype)
        args[side + '_capacity'] = (2 ** rng.integers(0, 4, size)).astype(dtype)
        args[side + '_valid'] = rng.random(size) > .2
    check(args)


def test_fractional_limits_float32():
    rng = np.random.default_rng(22)
    args = case(np.float32, [3.7, 8.1, 1.4], [4.2, 2.7], [2.1, 1.7, 8.3], [1.2, 3.4],
                [[0, 1], [1, 0], [0, 1]], rng.uniform(.1, 5, (3, 2)), 3.)
    check(args)


@pytest.mark.parametrize('node', [-1, 1])
def test_bad_index(dtype, node):
    args = case(dtype, [1], [2], [1], [1], [[node]], 1, 1)
    args['neighbor_valid'][:] = True
    with pytest.raises(IndexError):
        sph_mpm_heat_exchange(**args)
