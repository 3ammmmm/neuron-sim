"""Compare both physical execution paths with the SPH/cable exchange on the same raw frames.

Independent segment/particle quadrature and momentum checks.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.coupling.deformable.sph_cable_exchange import reference as numpy_ref
from neuron_sim.coupling.deformable.sph_cable_exchange.reference import sph_cable_exchange

BOUND = 16 * np.finfo(np.float32).eps


def _frame(case, count):
    rng = np.random.default_rng(113 + count)

    def draw(*shape):
        return rng.uniform(-0.4, 0.4, (count, *shape)).astype(np.float32)

    frame = dict(pos=draw(4, 3), vel=draw(4, 3), mass=1 + draw(4), density=1 + draw(4), valid=True,
                 position=draw(3, 3), velocity=draw(3, 3), inv_mass=1 + draw(3),
                 edges=np.array([[0, 1], [1, 2], [2, 0]]),
                 smoothing_length=0.875, axial_drag=0.75 + draw(3), transverse_drag=1 + draw(3),
                 dt=0.05 + draw() / 16, fraction=0.5 + draw(3))
    if case == 'coflow':
        frame['vel'][:] = frame['velocity'][:] = [0.25, -0.5, 1.]
    elif case == 'empty':
        frame['pos'] += 4
    elif case == 'collapsed':
        frame['position'][:, 1] = frame['position'][:, 0]
    elif case == 'shared':
        frame.update(edges=np.array([[0, 1], [2, 1], [0, 1]]), fixed=[False, True, False])
    elif case == 'masked':
        frame.update(valid=draw(4) > -0.2, node_valid=draw(3) > -0.2, edge_valid=draw(3) > -0.2,
                     fixed=draw(3) > 0.2)
    elif case == 'prescribed':
        frame['inv_mass'][:, 0] = 0
        frame.update(fixed=[False, True, False])
    elif case == 'invalid':
        frame['pos'][0, 1] = np.nan
        frame['vel'][1, 2, 0] = np.inf
        frame['position'][2, 0] = -np.inf
        frame['velocity'][3, 1, 1] = np.nan
        frame['mass'][4, :2] = [0, np.nan]
        frame['density'][5, :2] = [-1, np.inf]
        frame['inv_mass'][6, :2] = [-1, np.nan]
    elif case == 'zero_dt':
        frame.update(dt=0.)
    elif case == 'endpoints':
        frame.update(fraction=[0., 1., 0.5])
    elif case == 'axial':
        frame.update(transverse_drag=0.)
    elif case == 'transverse':
        frame.update(axial_drag=0.)
    elif case == 'no_drag':
        frame.update(axial_drag=0., transverse_drag=0.)
    elif case in ('volume', 'boundary'):
        frame.update(position=np.array([[[0, 0, 0], [2, 0, 0]]], np.float32),
                     velocity=np.zeros((1, 2, 3), np.float32), edges=np.array([[0, 1]]),
                     pos=np.zeros((1, 3, 3), np.float32), vel=np.array([[[0, 1, 0], [2, 0, 0], [4, 1, 0]]], np.float32),
                     smoothing_length=1., fraction=0., mass=[1, 2, 4], density=[1, 1, 4], inv_mass=1.,
                     axial_drag=1., transverse_drag=2., dt=0.25)
        if case == 'boundary':
            frame['pos'][:, :, 1] = 1
    return frame


def _execute(level, kernel, data, directory, monkeypatch):
    import nki

    with patch.object(numpy_ref, 'sph_cable_exchange', side_effect=AssertionError('host fallback')):
        if level == 'nki':
            with patch.object(nki, 'simulate', wraps=nki.simulate) as simulate:
                result = kernel.simulate(data)
                assert simulate.call_count == (data.nenv + 127) // 128
                return result
        from tests.support import compiled

        batches = []
        for batch, inputs in enumerate(kernel.batches(data)):
            folder = directory / str(batch)
            folder.mkdir(parents=True)
            neff, values = compiled.compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            batches.append(values)
        outputs = {}
        for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True):
            target = getattr(data, name)
            raw = np.concatenate(parts)[:data.nenv]
            assert raw.shape == (data.nenv, 1, target.shape[1], 1 if target.ndim == 2 else 3)
            if target.dtype == np.bool_:
                assert raw.dtype == np.int32 and np.isin(raw, [0, 1]).all()
            else:
                assert raw.dtype == np.float32
            outputs[name] = raw.reshape(target.shape)
        return data.replace(**outputs)


def _check_flags(data, result, edges, ref):
    from neuron_sim.coupling.deformable.sph_cable_exchange import kernel as exchange

    particles = data.valid & (data.mass > 0) & (data.density > 0) & np.isfinite(data.mass) & np.isfinite(data.density)
    particles &= np.isfinite(data.pos).all(-1) & np.isfinite(data.vel).all(-1)
    nodes = data.node_valid & (data.inv_mass >= 0) & np.isfinite(data.inv_mass)
    nodes &= np.isfinite(data.position).all(-1) & np.isfinite(data.velocity).all(-1)
    start, end = edges.T
    active = data.edge_valid & nodes[:, start] & nodes[:, end]
    active &= np.any(data.position[:, start] != data.position[:, end], axis=-1)
    offset = data.pos[:, None] - ref.sample_pos[:, :, None]
    inside = ((offset / data.smoothing_length[:, None, None, None]) ** 2).sum(-1) < 1
    supported = active & (inside & particles[:, None]).any(-1)
    for name, expected in zip(exchange._FLAGS, (particles, nodes, active, supported), strict=True):
        np.testing.assert_array_equal(getattr(result, name), expected, err_msg=name)


def _check_values(data, result, ref):
    errors = {}
    for name, expected in ref._asdict().items():
        actual = getattr(result, name)
        assert actual.dtype == expected.dtype == np.float32
        finite = np.isfinite(expected)
        np.testing.assert_array_equal(actual[~finite], expected[~finite])
        reference = expected[finite].astype(float)
        ratio = abs(actual[finite].astype(float) - reference) / (BOUND * (1 + abs(reference)))
        errors[name] = ratio.max(initial=0.)
        assert errors[name] <= 1, (name, errors[name])
    for name, force in (('vel', ref.particle_force), ('velocity', ref.node_force)):
        unchanged = (force == 0).all(-1) | (data.dt[:, None] == 0)
        if name == 'velocity':
            unchanged |= data.fixed | (data.inv_mass == 0)
        actual = getattr(result, name)[unchanged]
        initial = getattr(data, name)[unchanged]
        np.testing.assert_array_equal(actual.view(np.uint32), initial.view(np.uint32))


def _momentum(data, result, ref):
    particle_mass = data.mass.astype(float)[..., None]
    inverse = data.inv_mass.astype(float)
    node_mass = np.divide(1., inverse, out=np.zeros_like(inverse), where=inverse > 0)[..., None]

    def terms(values):
        return (particle_mass * values.vel, -particle_mass * data.vel, node_mass * values.velocity,
                -node_mass * data.velocity, -data.dt.astype(float)[:, None, None] * values.reaction)

    residual = sum(term.sum(1) for term in terms(result))
    bound = BOUND * (1 + sum(abs(term).sum(1) for term in terms(ref)))
    assert (abs(residual) <= bound).all()


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('compiler', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('case', 'count'), [
    ('volume', 1), ('boundary', 1), ('coflow', 7), ('empty', 7), ('collapsed', 7), ('shared', 129),
    ('masked', 129), ('prescribed', 7), ('invalid', 7), ('zero_dt', 7), ('endpoints', 7), ('axial', 7),
    ('transverse', 7), ('no_drag', 7), ('rebind', 7), ('tail', 129),
])
def test_exchange(level, case, count, tmp_path, monkeypatch):
    from neuron_sim.coupling.deformable.sph_cable_exchange import kernel as exchange

    frame = _frame(case, count)
    kernel = exchange.build(frame['pos'].shape[1], frame['position'].shape[1], frame['edges'])
    for index in range(3 if case == 'rebind' else 1):
        data = exchange.prepare(**frame)
        ref = numpy_ref.sph_cable_exchange(**frame)
        result = _execute(level, kernel, data, tmp_path / str(index), monkeypatch)
        _check_flags(data, result, frame['edges'], ref)
        _check_values(data, result, ref)
        if case != 'invalid':
            _momentum(data, result, ref)
        if case in ('empty', 'coflow', 'boundary', 'no_drag'):
            for name in ref._fields[4:9]:
                np.testing.assert_array_equal(getattr(result, name), 0)
        if case == 'volume':
            expected = np.array([[[-1, -0.5, 0], [-2, -1, 0], [-1, -0.5, 0]]], np.float32)
            np.testing.assert_allclose(result.particle_force, expected, rtol=BOUND, atol=0)
        if case == 'rebind' and index < 2:
            frame.update(vel=result.vel, velocity=result.velocity, fraction=0.25 + index * 0.5,
                         fixed=[False, index == 0, False], valid=index != 0, smoothing_length=1.25)
            frame['position'][:, 1] += [0.125, -0.25, 0.375]
            frame['pos'][:, 0] = frame['position'][:, 1]


@pytest.mark.simulator
@pytest.mark.parametrize('empty', ['particles', 'edges', 'neither'])
def test_nki_public_entry(empty):
    from neuron_sim.coupling.deformable.sph_cable_exchange import kernel as exchange

    frame = _frame('volume', 1)
    if empty == 'particles':
        frame.update(pos=frame['pos'][:, :0], vel=frame['vel'][:, :0], mass=1., density=1.)
    if empty == 'edges':
        frame.update(edges=frame['edges'][:0])
    ref = numpy_ref.sph_cable_exchange(**frame)
    with patch.object(numpy_ref, 'sph_cable_exchange', side_effect=AssertionError('host fallback')):
        actual = exchange.run(**frame)
    assert actual._fields == ref._fields
    for got, expected in zip(actual, ref, strict=True):
        np.testing.assert_array_equal(got, expected, strict=True)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def check(name, actual, expected, dtype, scale=None):
    assert actual.shape == expected.shape
    if scale is None:
        scale = np.abs(expected)
    ratio = np.abs(actual.astype(float) - expected) / (16 * np.finfo(dtype).eps * (1 + scale))
    assert np.all(ratio <= 1), (name, ratio.max())


def reference(data):
    pos, vel, mass, density, position, velocity, inv_mass = (
        data[key].astype(float) for key in ('pos', 'vel', 'mass', 'density', 'position', 'velocity', 'inv_mass')
    )
    edges = data['edges']
    samples = np.zeros((6, len(pos), len(edges), 3))
    points, directions, speeds, averages, axial, transverse = samples
    fluid, nodes = np.zeros_like(pos), np.zeros_like(position)
    fluid_sum, node_sum = np.zeros_like(pos), np.zeros_like(position)
    radius = float(data['smoothing_length'])
    for env in range(len(pos)):
        for edge, (start, end) in enumerate(edges):
            if not data['edge_valid'][env, edge] or not data['node_valid'][env, [start, end]].all():
                continue
            alpha = float(data['fraction'][edge])
            point = (1 - alpha) * position[env, start] + alpha * position[env, end]
            speed = (1 - alpha) * velocity[env, start] + alpha * velocity[env, end]
            points[env, edge], speeds[env, edge] = point, speed
            line = position[env, end] - position[env, start]
            length = np.linalg.norm(line)
            if length == 0:
                continue
            direction = line / length
            directions[env, edge] = direction
            weights = {}
            for particle, center in enumerate(pos[env]):
                distance = np.linalg.norm(point - center)
                if data['valid'][env, particle] and distance < radius:
                    volume = mass[env, particle] / density[env, particle]
                    weights[particle] = volume * (radius**2 - distance**2)**3
            if not weights:
                continue
            total = sum(weights.values())
            average = sum(weight * vel[env, index] for index, weight in weights.items()) / total
            averages[env, edge] = average
            flow = average - speed
            axial[env, edge] = float(data['axial_drag'][edge]) * np.dot(flow, direction) * line
            normal = np.cross(direction, np.cross(flow, direction))
            transverse[env, edge] = float(data['transverse_drag'][edge]) * length * normal
            load = axial[env, edge] + transverse[env, edge]
            for index, weight in weights.items():
                part = load * weight / total
                fluid[env, index] -= part
                fluid_sum[env, index] += abs(part)
            for index, share in ((start, 1 - alpha), (end, alpha)):
                nodes[env, index] += share * load
                node_sum[env, index] += share * abs(load)
    support = data['fixed'] | (inv_mass == 0)
    reaction = np.where(support[..., None], -nodes, 0)
    step = data['dt'].astype(float)[:, None, None]
    next_vel = vel + step * fluid / mass[..., None]
    next_velocity = velocity + step * (nodes + reaction) * inv_mass[..., None]
    return (*samples, fluid, nodes, reaction, next_vel, next_velocity), {6: fluid_sum, 7: node_sum, 8: node_sum}


@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('anchored', [False, True])
def test_shared_nodes(dtype, count, anchored):
    rng = np.random.default_rng(13013)

    def draw(*shape):
        return rng.uniform(-0.5, 0.5, shape).astype(dtype)

    fixed = np.zeros((count, 4), bool)
    inverse = 1 + draw(count, 4)
    if anchored:
        fixed[:, 1] = True
        inverse[:, 3] = 0
    data = dict(pos=draw(count, 9, 3), vel=draw(count, 9, 3), mass=1 + draw(count, 9),
                density=1 + draw(count, 9), valid=draw(count, 9) > -0.4, position=draw(count, 4, 3),
                velocity=draw(count, 4, 3), inv_mass=inverse, edges=np.array([[2, 1], [1, 3], [0, 2]]),
                smoothing_length=dtype(0.875), axial_drag=0.5 + draw(3), transverse_drag=1 + draw(3),
                dt=0.125 + draw(count) / 8, fraction=np.array([0.2, 0.75, 0.4], dtype), fixed=fixed,
                edge_valid=draw(count, 3) > -0.4, node_valid=draw(count, 4) > -0.45)
    result = sph_cable_exchange(**data)
    expected, scales = reference(data)
    for index, (actual, target) in enumerate(zip(result, expected, strict=True)):
        assert actual.dtype == dtype
        check(result._fields[index], actual, target, dtype, scales.get(index))
    for initial, updated, target in ((data['vel'], result.vel, expected[-2]),
                                     (data['velocity'], result.velocity, expected[-1])):
        unchanged = np.all(target == initial, axis=-1)
        np.testing.assert_array_equal(updated[unchanged], initial[unchanged])
    particle_mass = data['mass'].astype(float)[..., None]
    node_mass = np.divide(1., inverse.astype(float), out=np.zeros_like(inverse, float), where=inverse > 0)[..., None]
    impulse = data['dt'].astype(float)[:, None, None] * expected[8]
    terms = [particle_mass * result.vel, -particle_mass * data['vel'], node_mass * result.velocity,
             -node_mass * data['velocity'], -impulse]
    residual = sum(term.sum(axis=1) for term in terms)
    scale = sum(abs(term).sum(axis=1) for term in (particle_mass * expected[-2], terms[1],
                                                 node_mass * expected[-1], terms[3], -impulse))
    check('momentum', residual, np.zeros_like(residual), dtype, scale)


def scene(dtype):
    return dict(pos=np.array([[[0.5, 0, 0]]], dtype), vel=np.array([[[2, 4, 0]]], dtype),
                mass=2, density=1, valid=True, position=np.array([[[0, 0, 0], [2, 0, 0]]], dtype),
                velocity=np.zeros((1, 2, 3), dtype), inv_mass=[1, 0.5], edges=np.array([[0, 1]]),
                smoothing_length=1, axial_drag=1, transverse_drag=2, dt=0.25, fraction=0.25)


@pytest.mark.parametrize(('flow', 'force'), [([2, 0, 0], [4, 0, 0]), ([0, -4, 1], [0, -16, 4]),
                                            ([2, 4, 0], [4, 16, 0])])
def test_prescribed_end(dtype, flow, force):
    data = scene(dtype)
    data['velocity'][0, 0] = [0, 0, 4]
    data['vel'][0, 0] = np.array(flow) + [0, 0, 3]
    result = sph_cable_exchange(**data, fixed=[True, False])
    load = np.array(force)
    np.testing.assert_array_equal(result.sample_vel[0, 0], [0, 0, 3])
    np.testing.assert_array_equal(result.particle_force[0, 0], -load)
    np.testing.assert_array_equal(result.node_force[0], [0.75 * load, 0.25 * load])
    np.testing.assert_array_equal(result.reaction[0], [-0.75 * load, np.zeros(3)])
    np.testing.assert_array_equal(result.velocity[0], [[0, 0, 4], load / 32])
    np.testing.assert_array_equal(result.vel[0, 0], data['vel'][0, 0] - load / 8)


@pytest.mark.parametrize('endpoint', [0, 1])
def test_volume_weighted_return(dtype, endpoint):
    data = scene(dtype)
    data.update(fraction=endpoint, pos=np.array([[[2 * endpoint, 0, 0]] * 3], dtype),
                vel=np.array([[[0, 1, 0], [2, 0, 0], [4, 1, 0]]], dtype), mass=[1, 2, 4], density=[1, 1, 4])
    result = sph_cable_exchange(**data)
    np.testing.assert_array_equal(result.fluid_vel[0, 0], [2, 0.5, 0])
    np.testing.assert_array_equal(result.node_force[0, endpoint], [4, 2, 0])
    np.testing.assert_array_equal(result.node_force[0, 1 - endpoint], 0)
    np.testing.assert_array_equal(result.particle_force[0], [[-1, -0.5, 0], [-2, -1, 0], [-1, -0.5, 0]])
    np.testing.assert_array_equal(result.vel[0], [[-0.25, 0.875, 0], [1.75, -0.125, 0], [3.9375, 0.96875, 0]])


def test_resample_after_motion(dtype):
    data = scene(dtype)
    first = sph_cable_exchange(**data)
    data['position'][0, 1] = [0, 4, 0]
    empty = sph_cable_exchange(**data)
    np.testing.assert_array_equal(empty.sample_pos[0, 0], [0, 1, 0])
    np.testing.assert_array_equal(empty.tangent[0, 0], [0, 1, 0])
    np.testing.assert_array_equal(empty.node_force, 0)
    np.testing.assert_array_equal(empty.fluid_vel, 0)
    data['pos'][0, 0] = [0, 1, 0]
    last = sph_cable_exchange(**data)
    np.testing.assert_array_equal(first.particle_force[0, 0], [-4, -16, 0])
    np.testing.assert_array_equal(last.particle_force[0, 0], [-16, -16, 0])


@pytest.mark.parametrize('case', ['coflow', 'boundary', 'collapsed', 'disabled', 'bad_mass', 'bad_density',
                                  'no_drag', 'zero_step', 'no_particles', 'no_edges', 'invalid_node'])
def test_no_update(dtype, case):
    data = scene(dtype)
    if case == 'coflow':
        data['velocity'][:] = data['vel']
    elif case == 'boundary':
        data['pos'][0, 0, 2] = 1
    elif case == 'collapsed':
        data['position'][:] = 0
    elif case == 'disabled':
        data.update(valid=False, mass=np.nan)
    elif case == 'bad_mass':
        data.update(mass=0)
    elif case == 'bad_density':
        data.update(density=np.inf)
    elif case == 'no_drag':
        data.update(axial_drag=0, transverse_drag=0)
    elif case == 'zero_step':
        data.update(dt=0)
    elif case == 'no_particles':
        data.update(pos=data['pos'][:, :0], vel=data['vel'][:, :0])
    elif case == 'no_edges':
        data.update(edges=data['edges'][:0])
    elif case == 'invalid_node':
        data.update(node_valid=[False, True])
        data['position'][0, 0] = np.nan
    with np.errstate(all='raise'):
        result = sph_cable_exchange(**data)
    np.testing.assert_array_equal(result.vel, data['vel'])
    np.testing.assert_array_equal(result.velocity, data['velocity'])
    if case == 'zero_step':
        np.testing.assert_array_equal(result.particle_force[0, 0], [-4, -16, 0])
    else:
        for field in result[4:9]:
            np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize(('key', 'value'), [('fraction', 1.1), ('axial_drag', -1), ('dt', np.inf),
                                           ('smoothing_length', 0), ('edges', [[0, 2]]), ('fixed', 1)])
def test_reject_invalid(key, value):
    data = scene(np.float64)
    data[key] = value
    with pytest.raises(ValueError):
        sph_cable_exchange(**data)
