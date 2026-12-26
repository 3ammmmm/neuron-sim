"""Compare every exchange field and feed each implementation its own committed state.

Independent pair sums and sequential distance solves for the coupled step.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.coupling.deformable.sph_pbd_exchange.reference import advance
from tests.support import compiled as compile_support

STATE = ('pos', 'vel', 'position', 'velocity')
BOUND = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[pytest.param('level1', marks=pytest.mark.simulator),
                        pytest.param('level2', marks=pytest.mark.compiled)])
def run(request, tmp_path, monkeypatch):
    from neuron_sim.coupling.deformable.sph_pbd_exchange import kernel
    from tests.support import kernel_contract_checks as _testing

    if request.param == 'level1':
        def simulate(data):
            with _testing.simulator_only():
                return kernel.advance(**data)
        return simulate

    def compiled(leaf, args):
        directory = tmp_path / f'batch{len(list(tmp_path.iterdir()))}'
        directory.mkdir()
        neff, results = compile_support.compile_trn2(leaf.function, *args, artifacts_dir=str(directory),
                                                     simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return results

    return lambda data: kernel.advance(**data, launch=compiled)


def _check(actual, expected, data):
    assert actual.keys() == expected.keys()
    for name, ref in expected.items():
        value = actual[name]
        assert value.shape == ref.shape and value.dtype == ref.dtype, name
        if name == 'bad_mass':
            np.testing.assert_array_equal(value, ref)
            continue
        finite = np.isfinite(ref)
        np.testing.assert_array_equal(value[~finite], ref[~finite])
        diff = np.abs(value[finite].astype(np.float64) - ref[finite])
        ratio = diff / (BOUND * (1 + np.abs(ref[finite].astype(np.float64))))
        assert ratio.max(initial=0) <= 1, name
    frozen = ~data['node_valid'] | (data['inv_mass'] == 0)
    inactive = ~data['valid'] | expected['bad_mass']
    for name, mask in [('predicted_position', frozen), ('position', frozen), ('velocity', frozen),
                       ('pos', inactive), ('vel', inactive), ('multiplier', ~data['constraint_valid'])]:
        np.testing.assert_array_equal(actual[name][mask].view(np.uint32), expected[name][mask].view(np.uint32))
    for name in ('increment', 'pressure_force', 'viscous_force', 'reaction', 'node_force', 'boundary_vel'):
        zero = np.all(expected[name] == 0, axis=-1) if expected[name].ndim == 3 else expected[name] == 0
        np.testing.assert_array_equal(actual[name][zero], expected[name][zero])


@pytest.mark.parametrize('case', ['single', 'shared', 'repeated', 'empty', 'outside', 'disabled', 'fixed',
                                  'missing', 'bad_mass', 'pressure_only', 'drag_only', 'no_projection',
                                  'collapsed', 'two_frames'])
def test_exchange(run, case):
    count = {'single': 1, 'shared': 129, 'two_frames': 129}.get(case, 7)
    data = scene(np.float32, count)
    if case == 'single':
        data['pair_valid'][:, 1:] = False
    elif case in ('shared', 'two_frames'):
        data['pair_valid'][1::3, 2] = False
        data['constraint_valid'][2::4, 0] = False
        data['pair'][::2, 1] = [0, 1]
        data['weights'][1::2, 0] = [.25, .25, .5]
    elif case == 'repeated':
        data['weights'][:, 0] = [0, 1, 0]
        data['pos'][:, 0] = data['position'][:, 1]
        data['pair'][:] = [0, 0]
    elif case == 'empty':
        for field in ('pair', 'pair_valid', 'endpoints', 'rest_length', 'compliance', 'constraint_valid'):
            data[field] = data[field][:0] if field == 'endpoints' else data[field][:, :0]
    elif case == 'outside':
        data['pos'][:, :, 2] = 3
    elif case == 'disabled':
        data['pair'][:] = [-9, 100]
        data['pair_valid'][:] = False
    elif case == 'fixed':
        data['inv_mass'][:] = 0
    elif case == 'missing':
        data['node_valid'][:, 0] = False
        data['weights'][:, 0] = np.nan
        data['boundary_valid'][::2, 1] = False
        data['valid'][1::2, 0] = False
    elif case == 'bad_mass':
        data['mass'][::2] = [0, np.nan]
        data['mass'][1::2] = [np.inf, -1]
    elif case == 'pressure_only':
        data['viscosity'] = 0.
    elif case == 'drag_only':
        data['pressure_coefficient'] = 0.
    elif case == 'no_projection':
        data['iterations'] = 0
    elif case == 'collapsed':
        data['pair_valid'][:] = False
        data['position'][:] = 0
        data['velocity'][:] = 0
    expected_data = data.copy()
    previous = None
    for frame in range(2 if case == 'two_frames' else 1):
        expected = advance(**expected_data)
        actual = run(data)
        _check(actual, expected, expected_data)
        if case == 'single':
            net = actual['pressure_force'] + actual['viscous_force']
            assert np.any(net) and np.any(actual['vel'] != data['vel'])
            np.testing.assert_array_equal(actual['reaction'][:, 0], -net[:, 0])
        if case == 'two_frames':
            assert np.any(actual['position'] != actual['predicted_position'])
            if frame:
                assert np.any(actual['boundary_vel'] != previous)
            previous = actual['boundary_vel']
            for field in STATE:
                expected_data[field] = expected[field]
                data[field] = actual[field]


def scene(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array([values], dtype=kind), count, axis=0)

    data = dict(
        pos=batch([[.25, .25, .125], [.625, .5, -.25]]), vel=batch([[0, .5, 0], [.25, 0, -.5]]),
        mass=batch([1, 2]), valid=batch([1, 1], bool), fluid_density=batch([2, 4]),
        position=batch([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, .25]]),
        velocity=batch([[7, 3, 1], [.25, -.5, .125], [0, .5, .25], [-.25, 0, 1]]),
        inv_mass=batch([0, .5, 1, 2]), node_valid=batch([1, 1, 1, 1], bool),
        bindings=np.array([[0, 1, 2], [2, 3, 1]]), weights=batch([[.5, .25, .25], [.25, .5, .25]]),
        boundary_mass=batch([.75, 1.25]), boundary_valid=batch([1, 1], bool),
        pair=batch([[0, 0], [1, 0], [1, 1], [0, 1]], int), pair_valid=batch([1, 1, 1, 1], bool),
        smoothing_length=1.25, reference_density=3.5, pressure_coefficient=2, viscosity=.75, timestep=.125,
        endpoints=np.array([[0, 1], [1, 2], [2, 3]]), rest_length=batch([.875, 1.5, 1]),
        compliance=batch([.01, .025, 0]), constraint_valid=batch([1, 1, 1], bool), iterations=3,
    )
    data['pos'][:, 0, 0] += np.arange(count, dtype=dtype) / 256
    data['velocity'][:, 2, 1] -= np.arange(count, dtype=dtype) / 128
    return data


def reference(data):
    state = SimpleNamespace(**data)
    real = state.pos.dtype.type
    step = real(state.timestep)
    radius = real(state.smoothing_length)
    scale = real(315 / (64 * math.pi)) / (radius * radius * radius)
    good = state.valid & (state.mass > 0) & np.isfinite(state.mass)
    result = dict(pos=state.pos.copy(), vel=state.vel.copy(), bad_mass=state.valid & ~good)
    for fields, template in [
        (('boundary_pos', 'boundary_vel', 'reaction'), state.weights),
        (('increment', 'density', 'pressure'), state.mass),
        (('pressure_force', 'viscous_force'), state.pos),
        (('node_force', 'predicted_position', 'position', 'velocity'), state.position),
        (('multiplier',), state.rest_length),
    ]:
        for name in fields:
            result[name] = np.zeros_like(template)
    for env in range(len(state.pos)):
        out = SimpleNamespace(**{name: value[env] for name, value in result.items()})
        mobility = state.inv_mass[env]
        enabled = set()
        for sample, triangle in enumerate(state.bindings):
            if not state.boundary_valid[env, sample] or not all(state.node_valid[env, triangle]):
                continue
            enabled.add(sample)
            for corner, node in enumerate(triangle):
                weight = state.weights[env, sample, corner]
                out.boundary_pos[sample] += weight * state.position[env, node]
                if mobility[node] > 0:
                    out.boundary_vel[sample] += weight * state.velocity[env, node]
        interactions = []
        for slot in np.flatnonzero(state.pair_valid[env]):
            particle, sample = state.pair[env, slot]
            if sample not in enabled or not good[env, particle]:
                continue
            offset = state.pos[env, particle] - out.boundary_pos[sample]
            squared = sum(coord * coord for coord in offset)
            if squared < radius * radius:
                factor = 1 - squared / (radius * radius)
                kernel = scale * (factor * factor * factor)
                out.increment[particle] += kernel * state.boundary_mass[env, sample]
                interactions.append((particle, sample, offset, squared, factor))
        for particle in np.flatnonzero(good[env]):
            out.density[particle] = state.fluid_density[env, particle] + out.increment[particle]
            out.pressure[particle] = (out.density[particle] - state.reference_density) * state.pressure_coefficient
        for particle, sample, offset, squared, factor in interactions:
            rho = out.density[particle]
            mass = state.mass[env, particle]
            effective = state.boundary_mass[env, sample]
            gradient = -6 * scale / (radius * radius) * factor * factor * offset
            normal = -mass * effective * (2 * out.pressure[particle] / (rho * rho)) * gradient
            laplace = real(45 / math.pi) / radius**6 * (radius - np.sqrt(squared))
            drag = state.viscosity * ((mass / rho) * (effective / rho)) * laplace
            viscous = drag * (out.boundary_vel[sample] - state.vel[env, particle])
            out.pressure_force[particle] += normal
            out.viscous_force[particle] += viscous
            out.reaction[sample] -= normal + viscous
        for node in np.flatnonzero(state.node_valid[env]):
            for sample, triangle in enumerate(state.bindings):
                if sample in enabled and node in triangle:
                    weight = state.weights[env, sample, list(triangle).index(node)]
                    out.node_force[node] += weight * out.reaction[sample]
            out.predicted_position[node] = state.position[env, node]
            if mobility[node] > 0:
                speed = state.velocity[env, node] + step * (mobility[node] * out.node_force[node])
                out.predicted_position[node] += step * speed
        out.position[:] = out.predicted_position
        for _ in range(state.iterations):
            for edge, (left, right) in enumerate(state.endpoints):
                if not state.constraint_valid[env, edge] or not all(state.node_valid[env, [left, right]]):
                    continue
                diff = out.position[left] - out.position[right]
                length = np.hypot(np.hypot(diff[0], diff[1]), diff[2])
                total = mobility[left] + mobility[right]
                if length == 0 or total == 0:
                    continue
                alpha = state.compliance[env, edge] / (step * step)
                residual = length - state.rest_length[env, edge] + alpha * out.multiplier[edge]
                change = -residual / (total + alpha)
                out.multiplier[edge] += change
                for axis in range(3):
                    shift = change * (diff[axis] / length)
                    out.position[left, axis] += mobility[left] * shift
                    out.position[right, axis] -= mobility[right] * shift
        for node in np.flatnonzero(state.node_valid[env] & (mobility > 0)):
            out.velocity[node] = (out.position[node] - state.position[env, node]) / step
        for particle in np.flatnonzero(good[env]):
            force = out.pressure_force[particle] + out.viscous_force[particle]
            out.vel[particle] += step * (force / state.mass[env, particle])
            out.pos[particle] += step * out.vel[particle]
    return result


def check(data):
    expected = reference(data)
    actual = advance(**data)
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        np.testing.assert_array_equal(actual[name], value, strict=True, err_msg=name)
    return actual


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_samples_and_nodes(dtype, count):
    data = scene(dtype, count)
    data['pair_valid'][1::3, 2] = False
    data['constraint_valid'][2::4, 0] = False
    result = check(data)
    assert np.any(result['node_force'][:, 0])
    np.testing.assert_array_equal(result['position'][:, 0], data['position'][:, 0])
    np.testing.assert_array_equal(result['velocity'][:, 0], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('slot', range(4))
def test_single_pair(dtype, slot):
    data = scene(dtype)
    data['pair_valid'][:] = False
    data['pair_valid'][0, slot] = True
    result = check(data)
    particle, sample = data['pair'][0, slot]
    force = result['pressure_force'][0, particle] + result['viscous_force'][0, particle]
    np.testing.assert_array_equal(result['reaction'][0, sample], -force)
    assert np.any(force)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_two_frames(dtype):
    data = scene(dtype)
    first = check(data)
    assert np.any(first['position'] != first['predicted_position'])
    for name in ('pos', 'vel', 'position', 'velocity'):
        data[name] = first[name]
    second = check(data)
    assert np.any(second['boundary_vel'] != first['boundary_vel'])
    assert np.any(second['boundary_pos'] != first['boundary_pos'])
    assert np.any(second['viscous_force'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mode', ['empty', 'disabled', 'outside', 'support'])
def test_no_exchange(dtype, mode):
    data = scene(dtype)
    if mode == 'empty':
        for key in ('pair', 'pair_valid'):
            data[key] = data[key][:, :0]
    elif mode == 'disabled':
        data['pair_valid'][:] = False
        data['pair'][:] = [-9, 100]
    else:
        data['pair'][:] = [0, 0]
        data['pos'][:] = [.25, .25, 1.25 if mode == 'support' else 3]
    result = check(data)
    for name in ('increment', 'pressure_force', 'viscous_force', 'reaction', 'node_force'):
        np.testing.assert_array_equal(result[name], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('field', ['viscosity', 'pressure_coefficient', 'iterations'])
def test_isolated_terms(dtype, field):
    data = scene(dtype)
    data[field] = 0
    check(data)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_comoving(dtype):
    data = scene(dtype)
    data['inv_mass'][:] = 1
    data['velocity'][:] = data['vel'][:] = [.25, -.5, 1]
    result = check(data)
    np.testing.assert_array_equal(result['viscous_force'], 0)
    assert np.any(result['pressure_force'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_fixed_surface(dtype):
    data = scene(dtype)
    data['inv_mass'][:] = 0
    result = check(data)
    np.testing.assert_array_equal(result['boundary_vel'], 0)
    np.testing.assert_array_equal(result['position'], data['position'])
    assert np.any(result['reaction'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_repeated_coincident_pair(dtype):
    data = scene(dtype)
    data['weights'][0, 0] = [0, 1, 0]
    data['pos'][0, 0] = data['position'][0, 1]
    data['pair'][:] = [0, 0]
    result = check(data)
    np.testing.assert_array_equal(result['pressure_force'], 0)
    np.testing.assert_array_equal(result['node_force'][:, 1], -result['viscous_force'][:, 0])
    assert np.any(result['viscous_force'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mask', ['valid', 'node_valid', 'boundary_valid', 'constraint_valid'])
def test_padding(dtype, mask):
    data = scene(dtype)
    data[mask][0, 0] = False
    if mask in ('node_valid', 'boundary_valid'):
        data['weights'][0, 0] = np.nan
    check(data)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_bad_mass(dtype):
    data = scene(dtype)
    data['mass'][:] = [0, np.nan]
    result = check(data)
    assert result['bad_mass'].all()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('field', 'value'), [
    ('bindings', [0, 0, 1]), ('bindings', [1, 2, 4]), ('weights', [-1, 1, 1]),
    ('weights', [.25, .25, .25]), ('pair', [-1, 1]), ('pair', [1, 2]), ('inv_mass', np.inf),
])
def test_invalid_inputs(dtype, field, value):
    data = scene(dtype)
    data[field][...] = value
    with pytest.raises(ValueError):
        advance(**data)
