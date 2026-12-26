"""Closed-form surface load and dense link assembly for the joint substep.

Exercise the complete surface-to-seam dependency at both simulation levels.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.coupling.deformable.cloth_cable_coupling.reference import cloth_cable_coupling
from neuron_sim.coupling.deformable.sph_cloth_cable_step.reference import sph_cloth_cable_step
from neuron_sim.coupling.deformable.sph_cloth_coupling.reference import sph_cloth_coupling
from neuron_sim.coupling.deformable.sph_cloth_cable_step.reference import sph_cloth_cable_step as numpy_ref
from tests.support import compiled

STATES = ('pos', 'vel', 'node_pos', 'node_vel', 'cable_pos', 'cable_vel')


def scene(dtype, count=1):
    def batch(values, kind=dtype):
        return np.repeat(np.array([values], kind), count, axis=0)

    surface = dict(
        pos=batch([[.375, .25, .25]]), vel=batch([[.5, -.25, 0]]), mass=batch([.75]),
        fluid_density=batch([2]), valid=batch([True], bool),
        node_pos=batch([[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
        node_vel=batch([[0, .25, 0], [.125, 0, 0], [0, 0, -.25]]),
        node_mass=batch([1, 2, .5]), fixed=batch([False] * 3, bool),
        triangles=np.array([[0, 1, 2]]), sample_face=np.array([0]),
        barycentric=np.array([[.5, .375, .125]], dtype), surface_density=.75,
        smoothing_length=1., reference_density=1.5, pressure_coefficient=.5,
        viscosity=.25, dt=np.linspace(.03125, .0625, count, dtype=dtype),
    )
    links = dict(
        cable_pos=batch([[0, 0, .125], [1, .25, 0]]),
        cable_vel=batch([[.125, 0, .25], [0, -.125, 0]]), cable_mass=batch([.5, 2]),
        cable_fixed=batch([False, False], bool), bindings=np.array([[0, 1, 2, 0, 1], [2, 0, 1, 1, 0]]),
        weights=np.array([[.25, .5, .25], [.5, .125, .375]], dtype),
        coordinate=np.array([.25, .5], dtype), stiffness=np.array([2, .5], dtype),
        damping=np.array([3, 1.5], dtype), active=batch([True, True], bool),
    )
    return surface, links


def check(actual, expected):
    maximum = 0.
    for key, target in expected.items():
        value = actual[key]
        assert value.shape == target.shape, key
        assert value.dtype == actual['pos'].dtype, key
        bound = 16 * np.finfo(value.dtype).eps * (1 + abs(target))
        ratio = abs(value.astype(float) - target) / bound
        assert np.all(ratio <= 1), (key, ratio.max())
        maximum = max(maximum, ratio.max(initial=0))


def closed_form(surface, links):
    data = {key: value.astype(float) if isinstance(value, np.ndarray) and value.dtype.kind == 'f' else value
            for key, value in (surface | links).items()}
    step = data['dt'][:, None, None]
    nodes = data['node_pos']
    speeds = np.where(data['fixed'][..., None], 0, data['node_vel'])
    first, second = nodes[:, 1] - nodes[:, 0], nodes[:, 2] - nodes[:, 0]
    area = .5 * np.sqrt((first**2).sum(1) * (second**2).sum(1) - (first * second).sum(1)**2)
    sample = np.array([[.5, .375, .125]])
    offset = data['pos'] - sample @ nodes
    radius = np.linalg.norm(offset, axis=2, keepdims=True)
    assert np.all(radius < 1)
    wall_mass = .75 * area[:, None, None]
    poly = 315 / (64 * np.pi)
    increment = wall_mass * poly * (1 - radius**2)**3
    density = data['fluid_density'][..., None] + increment
    pressure = data['pressure_coefficient'] * (density - 1.5)
    volume = data['mass'][..., None] * wall_mass / density**2
    normal = 12 * volume * pressure * poly * (1 - radius**2)**2 * offset
    drag = data['viscosity'] * volume * 45 / np.pi * (1 - radius) * (sample @ speeds - data['vel'])
    force = normal + drag
    face = -sample.T @ force
    free = ~data['fixed'][..., None]
    mobile = ~data['cable_fixed'][..., None]
    predicted = speeds + step * np.where(free, face / data['node_mass'][..., None], 0)
    cloth_basis = np.array([[.25, .5, .25], [.125, .375, .5]])
    cable_basis = np.array([[.75, .25], [.5, .5]])
    gap = cable_basis @ data['cable_pos'] - cloth_basis @ nodes
    relative = cable_basis @ data['cable_vel'] - cloth_basis @ predicted
    load = data['stiffness'][:, None] * gap + data['damping'][:, None] * relative
    load *= data['active'][..., None]
    seam, cable = cloth_basis.T @ load, -cable_basis.T @ load
    reaction = np.where(free, 0, -face - seam)
    support = np.where(mobile, 0, -cable)
    fluid_vel = data['vel'] + step * force / data['mass'][..., None]
    node_vel = speeds + step * (face + seam + reaction) / data['node_mass'][..., None]
    cable_vel = data['cable_vel'] + step * (cable + support) / data['cable_mass'][..., None]
    return dict(
        sample_area=area[:, None], sample_pos=sample @ nodes, sample_vel=sample @ speeds,
        density_increment=increment[..., 0], density=density[..., 0], pressure=pressure[..., 0],
        pressure_force=normal, viscosity_force=drag, force=force, sample_reaction=-force,
        face_force=face, predicted_vel=predicted, seam_force=seam, seam_impulse=step * load,
        cloth_point_vel=(cloth_basis @ predicted) * data['active'][..., None],
        cable_point_vel=(cable_basis @ data['cable_vel']) * data['active'][..., None],
        node_force=face + seam, cable_force=cable, fixed_reaction=reaction, cable_reaction=support,
        vel=fluid_vel, pos=data['pos'] + step * fluid_vel, node_vel=node_vel,
        node_pos=nodes + step * node_vel, cable_vel=cable_vel,
        cable_pos=data['cable_pos'] + step * mobile * cable_vel,
        support_impulse=step[:, 0] * (reaction.sum(1) + support.sum(1)),
    )


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('case', ['free', 'pinned', 'pressure', 'viscous', 'dashpot', 'spring'])
def test_asymmetric_exchange(dtype, case):
    surface, links = scene(dtype, 7)
    if case == 'pinned':
        surface['fixed'][::2, 0] = True
        links['cable_fixed'][:, 1] = True
    elif case in ('pressure', 'viscous'):
        surface['viscosity' if case == 'pressure' else 'pressure_coefficient'] = 0.
    elif case in ('dashpot', 'spring'):
        links['stiffness' if case == 'dashpot' else 'damping'][:] = 0
    result = sph_cloth_cable_step(**surface, **links)
    assert result['pos'].dtype == dtype
    check(result, closed_form(surface, links))
    changes = []
    for prefix in ('', 'node_', 'cable_'):
        inputs = links if prefix == 'cable_' else surface
        before = inputs[prefix + 'vel'].astype(float)
        if prefix == 'node_':
            before[surface['fixed']] = 0
        delta = result[prefix + 'vel'] - before
        changes.append((inputs[prefix + 'mass'][..., None] * delta).sum(1))
    check(result, dict(momentum_change=np.stack(changes, axis=1), support_impulse=sum(changes)))
    if case != 'pinned':
        np.testing.assert_array_equal(result['support_impulse'], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 129])
def test_two_steps(dtype, count):
    surface, links = scene(dtype, count)
    surface['pos'][:, 0, 0] += np.linspace(0, .2, count, dtype=dtype)
    links['active'][1::3, 0] = False
    for _ in range(2):
        expected = closed_form(surface, links)
        result = sph_cloth_cable_step(**surface, **links)
        check(result, expected)
        for key in STATES:
            inputs = links if key.startswith('cable') else surface
            inputs[key] = result[key]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_same_step_transfer_from_rest(dtype):
    surface, links = scene(dtype)
    surface['node_vel'][:] = 0
    links['cable_vel'][:] = 0
    links['stiffness'][:] = 0
    result = sph_cloth_cable_step(**surface, **links)
    expected = closed_form(surface, links)
    assert np.all(expected['cable_vel'][..., 2] < 0)
    check(result, expected)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_no_fluid(dtype):
    surface, links = scene(dtype)
    for key in ('pos', 'vel', 'valid', 'mass', 'fluid_density'):
        surface[key] = surface[key][:, :0]
    result = sph_cloth_cable_step(**surface, **links)
    cloth, cable = cloth_cable_coupling(
        surface['node_pos'], surface['node_vel'], links['cable_pos'], links['cable_vel'],
        links['bindings'], links['weights'], links['coordinate'], links['stiffness'], links['damping'],
        surface['node_mass'], links['cable_mass'], surface['dt'][:, None],
    )
    for prefix, side in [('node_', cloth), ('cable_', cable)]:
        for name, target in [('vel', side.velocity), ('pos', side.position), ('force', side.node_force)]:
            np.testing.assert_array_equal(result[prefix + name], target, strict=True)
    np.testing.assert_array_equal(result['face_force'], 0)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('empty', [True, False])
def test_no_seam(dtype, empty):
    surface, links = scene(dtype)
    surface['fixed'][0, 1] = True
    surface['sample_face'] = np.array([0, 0])
    surface['barycentric'] = np.array([[.5, .375, .125], [.25, .25, .5]], dtype)
    if empty:
        for key in ('bindings', 'weights', 'coordinate', 'stiffness', 'damping'):
            links[key] = links[key][:0]
        links['active'] = True
    else:
        links['active'] = False
        links['bindings'][:] = -1
    result = sph_cloth_cable_step(**surface, **links)
    for key, target in sph_cloth_coupling(**surface).items():
        np.testing.assert_array_equal(result[key], target, strict=True)
    np.testing.assert_array_equal(result['cable_force'], 0)
    np.testing.assert_array_equal(result['cable_vel'], links['cable_vel'])
    np.testing.assert_array_equal(result['cable_pos'], links['cable_pos'] + surface['dt'][0] * links['cable_vel'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_fixed_cable(dtype):
    surface, links = scene(dtype)
    links.update(cable_fixed=True, cable_mass=0.)
    result = sph_cloth_cable_step(**surface, **links)
    for key in ('cable_pos', 'cable_vel'):
        np.testing.assert_array_equal(result[key], links[key], strict=True)
    assert np.any(result['cable_force'])
    np.testing.assert_array_equal(result['cable_reaction'], -result['cable_force'])
    np.testing.assert_array_equal(result['momentum_change'][:, 2], 0)
    check(result, dict(support_impulse=result['seam_impulse'].astype(float).sum(1)))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_common_translation(dtype):
    surface, links = scene(dtype)
    surface['pressure_coefficient'] = 0.
    links['stiffness'][:] = 0
    for inputs, key in [(surface, 'vel'), (surface, 'node_vel'), (links, 'cable_vel')]:
        inputs[key][:] = [.25, -.5, .125]
    result = sph_cloth_cable_step(**surface, **links)
    for key in ('force', 'node_force', 'cable_force', 'seam_impulse', 'momentum_change'):
        np.testing.assert_array_equal(result[key], 0)
    for prefix in ('', 'node_', 'cable_'):
        inputs = links if prefix == 'cable_' else surface
        expected = inputs[prefix + 'pos'] + surface['dt'][0] * inputs[prefix + 'vel']
        np.testing.assert_array_equal(result[prefix + 'pos'], expected)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_masked_particles_and_zero_step(dtype):
    surface, links = scene(dtype, 3)
    surface['mass'][0] = np.nan
    surface['valid'][1] = False
    surface['dt'][2] = 0
    result = sph_cloth_cable_step(**surface, **links)
    np.testing.assert_array_equal(result['bad_mass'], [[True], [False], [False]])
    np.testing.assert_array_equal(result['face_force'][:2], 0)
    np.testing.assert_array_equal(result['momentum_change'][2], 0)
    for key in STATES:
        inputs = links if key.startswith('cable') else surface
        np.testing.assert_array_equal(result[key][2], inputs[key][2])
    for key in ('pos', 'vel'):
        np.testing.assert_array_equal(result[key], surface[key])


CASES = ('transfer', 'shared', 'adjacent', 'disabled', 'switch', 'supports', 'empty', 'perturb',
         'masked', 'coincident', 'collapsed', 'pressure', 'viscosity', 'no_links', 'two_steps', 'tail')


def _inputs(case):
    count = 129 if case == 'tail' else 1 if case == 'transfer' else 7
    surface, links = scene(np.float32, count)
    if case == 'transfer':
        surface['node_vel'].fill(0)
        links['cable_vel'].fill(0)
        links['stiffness'].fill(0)
        surface['dt'].fill(.0625)
    elif case == 'shared':
        surface.update(sample_face=np.array([0, 0]),
                       barycentric=np.array([[.5, .375, .125], [.25, .25, .5]], np.float32))
        for name in ('pos', 'vel', 'mass', 'fluid_density', 'valid'):
            surface[name] = np.repeat(surface[name], 2, axis=1)
        surface['pos'][:, 1] += [.1, .2, -.4]
        surface['vel'][:, 1] *= -1
    elif case == 'adjacent':
        for name in ('node_pos', 'node_vel', 'node_mass', 'fixed'):
            surface[name] = np.concatenate((surface[name], surface[name][:, :1]), axis=1)
        surface['node_pos'][:, 3] = [1, 1, .25]
        surface.update(triangles=np.array([[0, 1, 2], [2, 1, 3]]), sample_face=np.array([0, 1]),
                       barycentric=np.array([[.5, .375, .125], [.25, .25, .5]], np.float32))
        links['bindings'][1, 1] = 3
    elif case == 'disabled':
        links['active'].fill(False)
        links['bindings'].fill(-1)
        links['weights'].fill(np.nan)
        links['coordinate'].fill(np.nan)
    elif case == 'switch':
        links['active'][::2, 0] = False
        links['active'][1::2, 1] = False
    elif case == 'supports':
        surface['fixed'][::2, 0] = True
        links['cable_fixed'][:, 1] = True
        surface['node_mass'][::2, 0] = 0
        links['cable_mass'][:, 1] = 0
    elif case == 'empty':
        surface['pos'][:, :, 2] += 2
    elif case == 'perturb':
        surface['vel'][:, 0, 0] += np.linspace(-.75, .75, count)
        surface['smoothing_length'] = .85
    elif case == 'masked':
        surface['mass'][:4, 0] = [np.nan, np.inf, -1, 0]
        surface['valid'][4] = False
        surface['dt'][5] = 0
    elif case == 'coincident':
        surface['pos'][:] = [.375, .125, 0]
    elif case == 'collapsed':
        surface['node_pos'][:, 2] = surface['node_pos'][:, 1]
    elif case == 'pressure':
        surface['viscosity'] = 0.
        surface['reference_density'] = np.linspace(1, 4, count, dtype=np.float32)[:, None]
    elif case == 'viscosity':
        surface['pressure_coefficient'] = 0.
    elif case == 'no_links':
        for name in ('bindings', 'weights', 'coordinate', 'stiffness', 'damping'):
            links[name] = links[name][:0]
        links['active'] = True
    elif case in ('tail', 'two_steps'):
        rng = np.random.default_rng(140)
        surface['pos'] += rng.uniform(-.08, .08, surface['pos'].shape)
        surface['node_pos'] += rng.uniform(-.05, .05, surface['node_pos'].shape)
        surface['vel'] += rng.uniform(-.3, .3, surface['vel'].shape)
        links['coordinate'] = rng.uniform(0, 1, (count, 2)).astype(np.float32)
        links['active'][::3, 1] = False
    return surface, links


def _compiled(inputs):
    from neuron_sim.coupling.deformable.sph_cloth_cable_step import kernel as device

    compile_trn2 = compiled.namespace()['compile_trn2']
    model, data = device.prepare(**inputs)
    kernel = device.build(model)

    def launch(*args):
        path, outputs = compile_trn2(kernel.function, *args, simulate_compiled=True)
        assert Path(path).stat().st_size > 0
        assert len(outputs) == len(kernel.writes)
        return outputs

    return device.run(model, data, kernel, launch)


def _check(actual, expected):
    maximum = 0.
    peak = 0.
    assert actual.keys() == expected.keys()
    for key, reference in expected.items():
        value = actual[key]
        assert value.dtype == reference.dtype and value.shape == reference.shape, key
        if reference.dtype == bool:
            np.testing.assert_array_equal(value, reference)
            continue
        assert np.isfinite(value).all(), key
        error = abs(value.astype(float) - reference)
        ratio = error / (16 * np.finfo(np.float32).eps * (1 + abs(reference.astype(float))))
        assert np.all(ratio <= 1), (key, ratio.max())
        maximum = max(maximum, ratio.max(initial=0))
        peak = max(peak, error.max(initial=0))


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', CASES)
def test_joint_step(level, case):
    from neuron_sim.coupling.deformable.sph_cloth_cable_step import kernel as device
    from tests.support.kernel_contract_checks import simulator_only

    surface, links = _inputs(case)
    inputs = surface | links
    reference = inputs.copy()
    for frame in range(2 if case in ('two_steps', 'tail', 'switch') else 1):
        if frame and case == 'switch':
            inputs['active'] = reference['active'] = ~inputs['active']
        expected = numpy_ref(**reference)
        if level == 'nki':
            with simulator_only():
                actual = device.sph_cloth_cable_step(**inputs)
        else:
            actual = _compiled(inputs)
        _check(actual, expected)
        if case == 'transfer':
            assert np.all(actual['cable_vel'][..., 2] < 0)
            assert np.any(abs(actual['seam_impulse']) > 1e-4)
            for name, target in closed_form(surface, links).items():
                assert np.all(abs(actual[name] - target) <= 16 * np.finfo(np.float32).eps * (1 + abs(target))), name
        if case in ('empty', 'collapsed'):
            for name in ('force', 'face_force', 'density_increment', 'sample_reaction'):
                np.testing.assert_array_equal(actual[name], 0)
        if case in ('switch', 'disabled'):
            for name in ('seam_impulse', 'cloth_point_vel', 'cable_point_vel'):
                np.testing.assert_array_equal(actual[name][~inputs['active']], 0)
        if case == 'perturb':
            assert np.ptp(actual['seam_impulse'][:, 0, 0]) > 1e-5
        if case == 'supports':
            for name in ('node_pos', 'node_vel', 'cable_vel', 'cable_pos'):
                mask = inputs['cable_fixed' if name.startswith('cable') else 'fixed']
                np.testing.assert_array_equal(actual[name][mask], expected[name][mask])
        if case == 'masked':
            for name in ('pos', 'vel'):
                np.testing.assert_array_equal(actual[name][:6], inputs[name][:6])
            for name in STATES:
                np.testing.assert_array_equal(actual[name][5], inputs[name][5])
        for name in STATES:
            inputs[name] = actual[name]
            reference[name] = expected[name]
