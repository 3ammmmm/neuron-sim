"""Compare each physical launch and both commits against the reference."""

import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.coupling.deformable.fem_cable_coupling import reference as numpy_ref
from neuron_sim.coupling.deformable.fem_cable_coupling.reference import run
from tests.support import compiled


def kernel_scene(case, count):
    rng = np.random.default_rng(108)
    points = rng.uniform(-1, 1, (count, 5, 3)).astype(np.float32)
    ends = rng.uniform(1, 2, (count, 3, 3)).astype(np.float32)
    inputs = dict(tets=[[2, 0, 3, 1], [1, 4, 0, 3]], owner=[1, 0, 1, 0], cable_node=[1, 0, 1, 2],
                  weights=[[.1, .2, .3, .4], [.125, .5, .25, .125], [.3, .4, .2, .1], [.25, .25, .25, .25]],
                  rest_length=[.6, .5, .8, 4], stiffness=[2, 1, 1.5, 2], damping=[.5, .25, .75, 1],
                  fem_position=points, fem_velocity=rng.uniform(-.5, .5, points.shape).astype(np.float32),
                  cable_position=ends, cable_velocity=rng.uniform(-.5, .5, ends.shape).astype(np.float32),
                  fem_inv_mass=[1, .5, 1, 1, 2], cable_inv_mass=[.75, 1, .5], fem_fixed=False, cable_fixed=False,
                  dt=rng.uniform(.01, .05, (count, 1)).astype(np.float32))
    if case in ('supports', 'tail'):
        inputs.update(fem_inv_mass=[0, .5, 1, 1, 2], cable_inv_mass=[0, 1, .5],
                      fem_fixed=rng.random((count, 5)) < .4, cable_fixed=rng.random((count, 3)) < .4)
        inputs['dt'][0] = -0.
        inputs['fem_velocity'][0, 2, 1] = -0.
        inputs['cable_fixed'][-1, 1] = True
    if case == 'tail':
        inputs.update(rest_length=rng.uniform(.3, 1.2, (count, 4)).astype(np.float32),
                      stiffness=rng.uniform(1, 2, (count, 1)).astype(np.float32),
                      damping=rng.uniform(.1, .5, (count, 4)).astype(np.float32))
    if case in ('release', 'axial'):
        points.fill(0)
        ends.fill(0)
        inputs['fem_velocity'].fill(0)
        inputs['cable_velocity'].fill(0)
        inputs.update(owner=[0], weights=[[.125, .25, .5, .125]], cable_node=[0], rest_length=1,
                      stiffness=4, damping=2, dt=.5, cable_inv_mass=1, fem_inv_mass=1)
        ends[:, 0, 0] = 2
        if case == 'axial':
            ends[:, 0, 0] = [0, .5, 1, 2, 2, 2, -2]
            inputs['cable_velocity'][:, 0, 0] = [5, 4, 3, -3, -1, 1, -2]
    return inputs


def compiled_run(inputs, folder):
    from neuron_sim.coupling.deformable.fem_cable_coupling import kernel as coupling

    compiler = compiled.fresh()
    kernel, data = coupling.prepare(**inputs)
    batches = []
    for index, args in enumerate(kernel.batches(data)):
        target = folder / str(index)
        target.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(target), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    assert len(batches) == (data.nenv + 127) // 128
    return coupling.FemCableCoupling(*(
        np.concatenate(parts)[:data.nenv].reshape(getattr(data, name).shape)
        for name, parts in zip(kernel.writes, zip(*batches, strict=True), strict=True)))


def kernel_check(actual, expected, inputs):
    worst = (0., '', 0)
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32, name
        assert np.isfinite(got).all()
        reference = want.astype(np.float64)
        ratio = np.abs(got - reference) / (16 * np.finfo(np.float32).eps * (1 + np.abs(reference)))
        if not ratio.size:
            continue
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        worst = max(worst, (float(ratio[index]), name, int(index[0])))
        assert ratio[index] <= 1, (name, index, got[index], want[index], ratio[index])
    np.testing.assert_array_equal(actual.tension[expected.tension == 0], 0)
    for side in ('fem_', 'cable_'):
        fixed = np.asarray(inputs[side + 'fixed']) | (np.asarray(inputs[side + 'inv_mass']) == 0)
        frozen = np.broadcast_to(fixed | (np.asarray(inputs['dt']) == 0), inputs[side + 'position'].shape[:2])
        for field in ('position', 'velocity'):
            name = side + field
            np.testing.assert_array_equal(getattr(actual, name)[frozen].view(np.uint32),
                                          inputs[name][frozen].view(np.uint32))
    return worst


@pytest.mark.parametrize('level', [pytest.param('level1', marks=pytest.mark.simulator),
                                   pytest.param('level2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,count', [('shared', 1), ('axial', 7), ('release', 1), ('supports', 9),
                                        ('replay', 17), ('tail', 129)])
def test_coupling(level, case, count, tmp_path):
    import nki

    from neuron_sim.coupling.deformable.fem_cable_coupling import kernel as coupling

    inputs = kernel_scene(case, count)
    reference = inputs.copy()
    for step in range(2 if case in ('release', 'replay') else 1):
        expected = numpy_ref.run(**reference)
        with (
            patch.object(numpy_ref, 'run', side_effect=AssertionError),
            patch.object(nki, 'simulate', wraps=nki.simulate) as sim,
        ):
            if level == 'level1':
                actual = coupling.run(**inputs)
                assert sim.call_count == (count + 127) // 128
            else:
                actual = compiled_run(inputs, tmp_path / str(step))
                sim.assert_not_called()
        kernel_check(actual, expected, reference)
        if case == 'axial':
            np.testing.assert_array_equal(actual.tension[:, 0], [0, 0, 0, 0, 2, 6, 8])
        if case == 'release':
            np.testing.assert_array_equal(actual.tension, [[0 if step else 4]])
            if step:
                assert actual.anchor_position[0, 0, 0] > 0
                np.testing.assert_array_equal(actual.fem_force, 0)
                np.testing.assert_array_equal(actual.cable_force, 0)
        for field in expected._fields[-4:]:
            inputs[field] = getattr(actual, field)
            reference[field] = getattr(expected, field)


@pytest.mark.simulator
def test_level1_unlinked_nodes_drift():
    from neuron_sim.coupling.deformable.fem_cable_coupling import kernel as coupling

    inputs = kernel_scene('shared', 3)
    inputs.update(owner=np.empty(0, int), cable_node=np.empty(0, int), weights=np.empty((0, 4)),
                  stiffness=0, rest_length=0, damping=0)
    kernel_check(coupling.run(**inputs), numpy_ref.run(**inputs), inputs)


@pytest.mark.simulator
def test_level1_wrong_endpoint_sign():
    from neuron_sim.coupling.deformable.fem_cable_coupling import kernel as coupling

    inputs = kernel_scene('shared', 1)
    expected = numpy_ref.run(**inputs)
    scatter = coupling._conv.scatter_add_static

    def reversed_load(cx, dst, indices, src):
        cx.issue('neg', src, src)
        scatter(cx, dst, indices, src)

    with patch.object(coupling._conv, 'scatter_add_static', reversed_load):
        actual = coupling.run(**inputs)
    with pytest.raises(AssertionError, match='cable_force'):
        kernel_check(actual, expected, inputs)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def single(dtype, length, rate):
    points = np.array([[[0, 0, 0], [4, 0, 0], [0, 4, 0], [0, 0, 4]]], dtype=dtype)
    velocity = np.zeros_like(points)
    velocity[0, 3] = [4, 2, -2]
    return dict(tets=[[0, 1, 2, 3]], owner=[0], weights=[[.125, .25, .125, .5]], cable_node=[0],
                rest_length=1, stiffness=4, damping=2, fem_position=points, fem_velocity=velocity,
                fem_inv_mass=1, fem_fixed=False, cable_position=np.array([[[1 + length, .5, 2]]], dtype=dtype),
                cable_velocity=np.array([[[2 + rate, -3, 5]]], dtype=dtype), cable_inv_mass=.5,
                cable_fixed=False, dt=.125)


@pytest.mark.parametrize('length,rate,expected', [(2, 1, 6), (2, 0, 4), (2, -1, 2), (2, -3, 0),
                                                  (.5, 8, 0), (1, 4, 0), (0, 3, 0)])
def test_axial_law(dtype, length, rate, expected):
    data = single(dtype, length, rate)
    with np.errstate(all='raise'):
        result = run(**data)
    np.testing.assert_array_equal(result.anchor_position, [[[1, .5, 2]]])
    np.testing.assert_array_equal(result.anchor_velocity, [[[2, 1, -1]]])
    np.testing.assert_array_equal(result.tension, [[expected]])
    fem = np.zeros_like(data['fem_position'])
    fem[0, :, 0] = np.array([1, 2, 1, 4]) * expected / 8
    np.testing.assert_array_equal(result.fem_force, fem)
    np.testing.assert_array_equal(result.cable_force, [[[-expected, 0, 0]]])
    for side, change in [('fem', fem / 8), ('cable', np.array([[[-expected / 16, 0, 0]]]))]:
        speed = data[side + '_velocity'] + change
        np.testing.assert_array_equal(getattr(result, side + '_velocity'), speed)
        np.testing.assert_array_equal(getattr(result, side + '_position'), data[side + '_position'] + speed / 8)
        np.testing.assert_array_equal(getattr(result, side + '_reaction'), 0)


def test_deform_and_release(dtype):
    data = single(dtype, 2, 1)
    data.update(fem_fixed=True, cable_fixed=True)
    for offset, expected in [(0, 6), (1, 4), (3, 0), (0, 6)]:
        data['fem_position'][0, 3, 0] = offset
        result = run(**data)
        np.testing.assert_array_equal(result.anchor_position, [[[1 + offset / 2, .5, 2]]])
        np.testing.assert_array_equal(result.tension, [[expected]])
        for side in ('fem', 'cable'):
            force = getattr(result, side + '_force')
            np.testing.assert_array_equal(getattr(result, side + '_reaction'), -force)
            if not expected:
                np.testing.assert_array_equal(force, 0)


REFERENCE = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2], [-2, 0, 0]], dtype=float)
MATERIAL = np.array([[.25, .5, 1], [.75, .25, .5], [-.5, 1, .25], [-.25, .25, .5]])


def reference_scene(dtype, count):
    rng = np.random.default_rng(8008)
    points = REFERENCE + rng.uniform(-.2, .2, (count, 5, 3))
    ends = [[1.5, 1, -.5], [-1, .5, 1.5], [.25, .25, .25]] + rng.uniform(-.25, .25, (count, 3, 3))
    return dict(tets=[[2, 0, 3, 1], [4, 3, 2, 0]], owner=[0, 0, 1, 1], cable_node=[0, 1, 1, 2],
                weights=[[.25, .125, .5, .125], [.125, .25, .25, .375], [.25, .125, .5, .125],
                         [.125, .25, .125, .5]], rest_length=[.5, .75, .5, 2], stiffness=[2, 1, 1.5, 3],
                damping=[.25, .5, .75, 1], fem_position=points.astype(dtype), cable_position=ends.astype(dtype),
                fem_velocity=rng.uniform(-.5, .5, points.shape).astype(dtype),
                cable_velocity=rng.uniform(-.5, .5, ends.shape).astype(dtype),
                fem_inv_mass=np.array([1, .5, 0, 2, .75]), cable_inv_mass=np.array([.5, 1.5, 1]),
                fem_fixed=rng.random(points.shape[:2]) < .2, cable_fixed=rng.random(ends.shape[:2]) < .3,
                dt=rng.choice([.03125, .0625], (count, 1)).astype(dtype))


def reference_check(name, actual, expected, dtype, scale=None):
    assert actual.dtype == dtype and actual.shape == expected.shape, name
    if scale is None:
        scale = np.abs(expected)
    bound = 16 * float(np.finfo(dtype).eps) * (1 + scale)
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
    assert ratio <= 1, (name, ratio)
    return ratio


def verify(data, result):
    points = data['fem_position'].astype(float)
    ends = data['cable_position'].astype(float)
    dtype = data['fem_position'].dtype
    terms = {side: np.zeros((len(MATERIAL), *state.shape)) for side, state in [('fem', points), ('cable', ends)]}
    anchor = np.empty((len(points), len(MATERIAL), 3))
    speed = np.empty_like(anchor)
    tension = np.empty(anchor.shape[:2])
    scale = np.empty_like(tension)
    for link, (owner, end) in enumerate(zip(data['owner'], data['cable_node'], strict=True)):
        nodes = data['tets'][owner]
        basis = np.column_stack((np.ones(4), REFERENCE[nodes]))
        sample = np.r_[1, MATERIAL[link]]
        shape = np.linalg.solve(basis.T, sample)
        for env in range(len(points)):
            anchor[env, link] = sample @ np.linalg.solve(basis, points[env, nodes])
            speed[env, link] = sample @ np.linalg.solve(basis, data['fem_velocity'][env, nodes].astype(float))
            delta = ends[env, end] - anchor[env, link]
            distance = math.hypot(*delta)
            relative = data['cable_velocity'][env, end] - speed[env, link]
            extension = distance - data['rest_length'][link]
            elastic = data['stiffness'][link] * extension
            viscous = data['damping'][link] * (relative @ delta) / distance
            scale[env, link] = abs(elastic) + abs(viscous)
            tension[env, link] = max(0, elastic + viscous) if extension > 0 else 0
            force = delta * (tension[env, link] / distance)
            terms['cable'][link, env, end] = -force
            for node, weight in zip(nodes, shape, strict=True):
                terms['fem'][link, env, node] = force * weight

    ratios = [reference_check('anchor', result.anchor_position, anchor, dtype),
              reference_check('speed', result.anchor_velocity, speed, dtype),
              reference_check('tension', result.tension, tension, dtype, scale)]
    np.testing.assert_array_equal(result.tension[tension == 0], 0)
    for side, position in [('fem', points), ('cable', ends)]:
        force = terms[side].sum(axis=0)
        load_scale = np.abs(terms[side]).sum(axis=0)
        inv_mass = data[side + '_inv_mass']
        fixed = data[side + '_fixed'] | (inv_mass == 0)
        reaction = np.where(fixed[..., None], -force, 0)
        step = np.where(fixed, 0, data['dt'].astype(float))[..., None]
        velocity = data[side + '_velocity'].astype(float) + step * inv_mass[:, None] * force
        fields = [('force', force, load_scale), ('reaction', reaction, load_scale),
                  ('velocity', velocity, None), ('position', position + step * velocity, None)]
        for field, reference, magnitude in fields:
            name = side + '_' + field
            actual = getattr(result, name)
            ratios.append(reference_check(name, actual, reference, dtype, magnitude))
            if field in ('velocity', 'position'):
                np.testing.assert_array_equal(actual[fixed], data[name][fixed])
            else:
                np.testing.assert_array_equal(actual[reference == 0], 0)
        reaction = getattr(result, side + '_reaction')
        np.testing.assert_array_equal(reaction[fixed], -getattr(result, side + '_force')[fixed])

    loads = np.concatenate((result.fem_force, result.cable_force), axis=1).astype(float)
    reference = np.concatenate((terms['fem'], terms['cable']), axis=2).sum(axis=0)
    coords = np.concatenate((points, ends), axis=1)
    for actual, expected in [(loads, reference), (np.cross(coords, loads), np.cross(coords, reference))]:
        bound = 16 * float(np.finfo(dtype).eps) * (1 + np.abs(expected).sum(axis=1))
        ratios.append(np.max(np.abs(actual.sum(axis=1)) / bound))
    assert max(ratios) <= 1
    return max(ratios)


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_links_replay(dtype, count):
    data = reference_scene(dtype, count)
    for _frame in range(3):
        snapshot = {key: value.copy() for key, value in data.items() if isinstance(value, np.ndarray)}
        result = run(**data)
        for key, value in snapshot.items():
            np.testing.assert_array_equal(data[key], value)
        verify(data, result)
        for name in ('fem_position', 'fem_velocity', 'cable_position', 'cable_velocity'):
            data[name] = getattr(result, name)


def test_withdraw_all(dtype):
    data = reference_scene(dtype, 7)
    loaded = run(**data)
    assert np.all(loaded.tension[:, :2] > 0)
    for name in ('fem_position', 'fem_velocity', 'cable_position', 'cable_velocity'):
        data[name] = getattr(loaded, name)
    data['rest_length'] = [4] * 4
    data['cable_velocity'] = 8 * data['cable_position']
    result = run(**data)
    verify(data, result)
    for field in ('tension', 'fem_force', 'cable_force', 'fem_reaction', 'cable_reaction'):
        np.testing.assert_array_equal(getattr(result, field), 0)
    for side in ('fem', 'cable'):
        np.testing.assert_array_equal(getattr(result, side + '_velocity'), data[side + '_velocity'])


def test_coincident_zero_rest(dtype):
    data = single(dtype, 0, 5)
    data.update(rest_length=0, dt=0)
    with np.errstate(all='raise'):
        result = run(**data)
    for field in ('tension', 'fem_force', 'cable_force'):
        np.testing.assert_array_equal(getattr(result, field), 0)
    for name in ('fem_position', 'fem_velocity', 'cable_position', 'cable_velocity'):
        np.testing.assert_array_equal(getattr(result, name), data[name])
