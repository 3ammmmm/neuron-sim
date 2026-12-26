"""Scalar cohesive histories and independent nodal virtual work, then the kernel against the reference.

The kernel cases exercise the reference contract against two independent NKI execution levels.
"""

import math
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cloth.seams.cloth_mixed_seam_damage.static import BINDING
from neuron_sim.cloth.seams.cloth_mixed_seam_damage.reference import advance
from neuron_sim.cloth.seams.cloth_mixed_seam_damage.reference import advance as reference
from tests.support import compiled
from tests.support.chip_probe import resources


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


EDGES = np.repeat(np.arange(6).reshape(1, 2, 3, 1), 2, axis=-1)
SPRINGS = (3, 2, 1.5)
ONSET = (.5, .25, .5)


def check(actual, expected):
    expected = np.asarray(expected, float)
    assert actual.shape == expected.shape
    if actual.dtype == np.float32:
        bound = 16 * np.finfo(np.float32).eps * (1 + abs(expected))
        ratio = np.max(abs(actual.astype(float) - expected) / bound)
        assert ratio <= 1
    else:
        assert actual.dtype == np.float64
        np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=2e-9)


def panels(height, along, across, angle):
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [1, 0, 0],
                       [0, -math.cos(angle), -math.sin(angle)]], float)
    points[3:] += (along, across, height)
    return points


def scalar(load, old):
    height, along, across, angle = load
    opening = max(0, height)
    slip = np.array([along, across, 0.])
    equivalent = math.hypot(2 * opening, 4 * along, 4 * across, 2 * angle)
    damage = old
    if equivalent >= 3:
        damage = 1.
    elif equivalent > 1 + 2 * old:
        damage = (equivalent - 1) / 2
    potential = (3 * opening**2 + 2 * (along**2 + across**2) + 1.5 * angle**2) / 2
    intact = 1 - damage
    pull = intact * np.array([2 * along, 2 * across, 3 * opening])
    twist = intact * 1.5 * angle
    tilt = intact * (3 * opening - 2 * height)
    left = np.array([twist + across * tilt, -along * tilt, 0])
    right = np.array([-twist, 0, 0])
    nodes = np.zeros((6, 3))
    nodes[:2] = pull / 2
    nodes[3:5] = -pull / 2
    nodes[1, 2] -= left[1]
    nodes[2, 2] = left[0]
    nodes[0, 2] += left[1] - left[0]
    nodes[5] = twist * np.array([0, -math.sin(angle), math.cos(angle)])
    nodes[3] -= nodes[5]
    return dict(opening=opening, slip=slip, angle=angle, equivalent=equivalent, damage=damage,
                failed=damage == 1, energy=intact * potential, dissipation=(damage - old) * potential,
                force=[pull, -pull], moment=[left, right], point_force=nodes.reshape(2, 3, 3), valid=True)


@pytest.mark.parametrize('load', [(0, 0, 0, 0), (.75, 0, 0, 0), (0, -.32, .24, 0),
                                 (0, 0, 0, -.8), (.4, .18, -.12, .4), (-.3, 0, 0, 0),
                                 (-.4, -.22, .3, -.2), (1.3, .5, 0, .8)])
def test_reference_modes(dtype, load):
    position = panels(*load)[None].astype(dtype)
    result = advance(position, EDGES, 0, SPRINGS, ONSET, 3)
    assert BINDING.writes == result._fields
    for name, expected in scalar(load, 0).items():
        actual = getattr(result, name)
        if name in ('valid', 'failed'):
            assert actual.dtype == np.bool_ and actual[0, 0] == expected
        else:
            assert actual.dtype == dtype
            check(actual[0, 0], expected)
    check(result.node_force, result.point_force.reshape(1, 6, 3))


def test_reference_history(dtype):
    old = 0.
    history = np.zeros((1, 1), dtype)
    for scale in (1.35, 1.35, .4, 0, 1.2, 2.1, 3.4, 1.8, .3):
        load = (.3 * scale, .12 * scale, 0, -.32 * scale)
        position = panels(*load)[None].astype(dtype)
        history.flags.writeable = position.flags.writeable = False
        result = advance(position, EDGES, .25, SPRINGS, ONSET, 3, history)
        expected = scalar(load, old)
        assert result.failed[0, 0] == (scale >= 3 or old == 1)
        for name in ('damage', 'energy', 'dissipation', 'force', 'moment', 'point_force'):
            check(getattr(result, name)[0, 0], expected[name])
        assert result.dissipation.item() >= 0
        if old == expected['damage']:
            assert result.dissipation.item() == 0
        if result.failed.item():
            for array in (result.force, result.moment, result.point_force, result.node_force, result.energy):
                assert not array.any()
        old, history = expected['damage'], result.damage


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_nodes(dtype, count):
    edges = np.concatenate([EDGES, np.where(EDGES < 3, EDGES, EDGES + 3)])
    position = np.empty((count, 9, 3), dtype)
    expected = np.zeros_like(position, dtype=float)
    history = np.linspace(.02, .45, count * 2, dtype=dtype).reshape(count, 2)
    reference = []
    for env in range(count):
        row = []
        for seam in range(2):
            load = (.2 + env / 400, -.14 + seam * .32, .09, .38 - seam * .8)
            if env % 3 == seam:
                load = (1.8, .1, -.2, .6)
            indices = edges[seam, ..., 0].ravel()
            position[env, indices] = panels(*load)
            values = scalar(load, float(history[env, seam]))
            expected[env, indices] += values['point_force'].reshape(6, 3)
            row.append(values)
        reference.append(row)
    result = advance(position, edges, 0, SPRINGS, ONSET, 3, history)
    check(result.node_force, expected)
    for name in reference[0][0]:
        values = [[item[name] for item in row] for row in reference]
        if name in ('valid', 'failed'):
            np.testing.assert_array_equal(getattr(result, name), values)
        else:
            check(getattr(result, name), values)


def unit(vector):
    return vector / np.linalg.norm(vector)


def potential(nodes, edges, fractions):
    samples = []
    for side, coords in zip(edges, fractions, strict=True):
        start, end, tip = [(1 - weight) * nodes[first] + weight * nodes[second]
                           for (first, second), weight in zip(side, coords, strict=True)]
        tangent = unit(end - start)
        samples.append(((start + end) / 2, tangent, unit(np.cross(tangent, tip - start))))
    (center, axis, normal), (other, direction, up) = samples
    delta = other - center
    height = delta @ normal
    shear = np.cross(delta, normal)
    if axis @ direction < 0:
        direction = -direction
    else:
        up = -up
    rotation = np.cross(axis, direction)
    first = np.cross(rotation, normal)
    moved = normal + first + np.cross(rotation, first) / (1 + axis @ direction)
    fold = math.atan2(direction @ np.cross(moved, up), moved @ up)
    error = math.remainder(fold - 6.1, math.tau)
    return 1.5 * max(0, height)**2 + shear @ shear + .75 * error**2


@pytest.mark.parametrize('reverse', [False, True])
def test_skew_virtual_work(dtype, reverse):
    position = np.array([[0, 0, 0], [1, .1, .1], [.1, 1, .2], [1, 1, .1],
                         [.2, -.1, .35], [1.2, -.2, .55], [.1, -1, .1], [.8, -1, -.1]], dtype)
    edges = np.array([[[0, 1], [0, 1], [2, 3]], [[4, 5], [4, 5], [6, 7]]])
    fractions = np.array([[.1, .9, .4], [.2, .85, .6]], dtype)
    if reverse:
        fractions[1, :2] = fractions[1, 1::-1]
    result = advance(position[None], edges[None], fractions, SPRINGS, ONSET, 3, .7, 6.1)
    nodes = position.astype(float)

    def energy(points):
        return .3 * potential(points, edges, fractions.astype(float))

    check(result.energy[0, 0], energy(nodes))
    expected = np.empty_like(nodes)
    for index in np.ndindex(nodes.shape):
        shift = np.zeros_like(nodes)
        shift[index] = 1e-4
        small = energy(nodes - shift) - energy(nodes + shift)
        large = energy(nodes - 2 * shift) - energy(nodes + 2 * shift)
        expected[index] = (8 * small - large) / .0012
    check(result.node_force[0], expected)
    check(np.cross(position, result.node_force[0]).sum(axis=0), np.zeros(3))
    check(result.node_force.sum(axis=1), np.zeros((1, 3)))


def test_material_rows(dtype):
    position = panels(.75, 0, 0, 0)[None].astype(dtype)
    result = advance(position, np.repeat(EDGES, 3, axis=0), 0,
                     [[2, 1, 1], [4, 1, 1], [8, 1, 1]],
                     [[1, 1, 1], [.5, 1, 1], [.25, 1, 1]], [3, 2, 2.5])
    check(result.equivalent, [[.75, 1.5, 3]])
    check(result.damage, [[0, .5, 1]])
    check(result.force[0, :, 0, 2], [1.5, 1.5, 0])
    check(result.dissipation, [[0, .5625, 2.25]])
    np.testing.assert_array_equal(result.failed, [[False, False, True]])


def test_reset_and_invalid(dtype):
    position = np.tile(panels(.75, 0, 0, 0), (4, 1, 1)).astype(dtype)
    position[2] = np.nan
    position[3, 1] = position[3, 0]
    result = advance(position, EDGES, 0, SPRINGS, ONSET, 3, [[1], [1], [.8], [.6]],
                     active=[[True], [True], [False], [True]], reset=[[True], [False], [True], [False]])
    check(result.damage[:, 0], [.25, 1, 0, .6])
    np.testing.assert_array_equal(result.valid[:, 0], [True, True, False, False])
    np.testing.assert_array_equal(result.failed[:, 0], [False, True, False, False])
    assert result.node_force[0].any()
    for array in (result.force, result.moment, result.point_force, result.node_force,
                  result.energy, result.dissipation):
        assert not array[1:].any()


def test_empty(dtype):
    result = advance(np.zeros((7, 0, 3), dtype), EDGES[:0], 0, SPRINGS, ONSET, 3)
    assert result.damage.shape == (7, 0)
    assert result.node_force.shape == (7, 0, 3)


@pytest.mark.parametrize('field,value', [('stiffness', -1), ('onset', (1, 0, 1)), ('failure', 1),
                                         ('damage', 1.1), ('target_angle', np.nan), ('coordinate', -.1)])
def test_parameters(field, value):
    params = dict(stiffness=SPRINGS, onset=ONSET, failure=3, coordinate=0)
    params[field] = value
    with pytest.raises(ValueError):
        advance(panels(0, 0, 0, 0)[None], EDGES, **params)


LIMIT = 16 * np.finfo(np.float32).eps


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    programs = []

    def run(program, *args):
        programs.append(program)
        assert program is programs[0]
        assert program.sbuf_peak <= CAPACITY
        if request.param == 'nki':
            with simulator_only():
                outputs = program.simulate_batch(*args)
        else:
            compile_trn2 = compiled.namespace()['compile_trn2']
            folder = tmp_path_factory.mktemp('mixed_seam')
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            stats = resources(folder)
            assert 0 < stats['sbuf_bytes_per_partition'] <= CAPACITY
            assert stats['instructions']['DMA'] == program.instructions['DMA']
        for name, value in zip(program.writes, outputs, strict=True):
            if name in ('valid', 'failed'):
                assert value.dtype == np.int32 and np.isin(value, [0, 1]).all()
            else:
                assert value.dtype == np.float32
        return outputs

    return run


def _inputs(count, opening, along=0., across=0., angle=0.):
    position = np.tile(np.array([[0, 0, 0], [1, 0, 0], [.25, 1, 0], [0, 0, 0], [1, 0, 0],
                                 [.5, -np.cos(angle), -np.sin(angle)]], np.float32), (count, 1, 1))
    position[:, 3:] += (along, across, opening)
    edges = np.repeat(np.arange(6), 2).reshape(1, 2, 3, 2)
    return dict(position=position, edges=edges, coordinate=.25, stiffness=[3., 2., 1.5],
                onset=[.5, .25, .5], failure=3.)


def _check(launch, inputs, previous=None):
    from neuron_sim.cloth.seams.cloth_mixed_seam_damage import kernel

    expected = reference(**(inputs if previous is None else dict(inputs, damage=previous)))
    result = kernel.advance(**inputs, launch=launch)
    assert result._fields == expected._fields
    blocked = ~expected.valid | expected.failed
    ratios = {}
    for name in expected._fields:
        actual, target = getattr(result, name), getattr(expected, name)
        assert actual.shape == target.shape and actual.dtype == target.dtype
        if name in ('valid', 'failed'):
            np.testing.assert_array_equal(actual, target)
            continue
        assert np.isfinite(actual).all() and target.dtype == np.float32
        if name != 'node_force':
            np.testing.assert_array_equal(actual[~expected.valid], target[~expected.valid])
        if name in ('energy', 'force', 'moment', 'point_force'):
            np.testing.assert_array_equal(actual[blocked], 0.)
        elif name == 'node_force':
            np.testing.assert_array_equal(actual[blocked.all(axis=1)], 0.)
        elif name == 'damage':
            np.testing.assert_array_equal(actual[expected.failed], 1.)
        elif name == 'dissipation':
            np.testing.assert_array_equal(actual[target == 0], 0.)
        scale = np.abs(target.astype(float))
        if name == 'node_force':
            edges = inputs['edges']
            coord = np.broadcast_to(np.asarray(inputs['coordinate'], np.float32), edges.shape[:-1])
            weights = np.stack((1 - coord, coord), axis=-1)
            terms = weights[..., None] * expected.point_force[..., None, :].astype(float)
            scale.fill(0.)
            np.add.at(scale, (slice(None), edges), np.abs(terms))
        ratios[name] = float(np.max(np.abs(actual.astype(float) - target) / ((1 + scale) * LIMIT)))
    assert max(ratios.values()) <= 1, ratios
    return result, expected


@pytest.mark.parametrize('load', [(.75, 0., 0., 0.), (-.4, .25, -.25, 0.), (0., 0., 0., -.8),
                                  (.4, .15, -.1, .4)], ids=['opening', 'compressed_slip', 'fold', 'competition'])
def test_kernel_modes(launch, load):
    result, _ = _check(launch, _inputs(1, *load))
    assert 0 < result.damage.item() < 1 and result.dissipation.item() > 0


def test_kernel_history(launch):
    damage = previous = 0.
    for height, wanted in ((.75, .25), (.125, .25), (.625, .25), (1., .5), (1.75, 1.), (.5, 1.)):
        inputs = dict(_inputs(1, height), damage=damage)
        result, expected = _check(launch, inputs, previous)
        assert expected.damage.item() == wanted
        if wanted == previous:
            np.testing.assert_array_equal(result.dissipation, 0.)
        damage, previous = result.damage, expected.damage


def test_invalid_reset(launch):
    inputs = _inputs(7, .75, .125, angle=.2)
    position = inputs['position']
    position[:2] = np.nan
    position[2, 1] = position[2, 0]
    position[3, 5] = position[3, 4]
    inputs.update(active=np.arange(7)[:, None] >= 2, reset=np.arange(7)[:, None] % 2 == 1, damage=.875)
    result, _ = _check(launch, inputs)
    np.testing.assert_array_equal(result.valid[:, 0], np.arange(7) >= 4)
    np.testing.assert_array_equal(result.damage[:4, 0], [.875, 0., .875, 0.])
    assert 0 < result.damage[5, 0] < .875


def test_reversed_wrapped(launch):
    inputs = _inputs(7, -.125, .15, .05, -.35)
    inputs['edges'][:, 1, :2] = inputs['edges'][:, 1, 1::-1]
    inputs.update(target_angle=np.array([.1, -.1, 6., -6., 17., -22., 2.**40], np.float32)[:, None],
                  failure=5., stiffness=np.arange(21, dtype=np.float32).reshape(7, 1, 3) / 10)
    result, _ = _check(launch, inputs)
    assert result.valid.all() and np.any(result.moment)


def test_shared_tail(launch):
    rng = np.random.default_rng(151)
    position = _inputs(129, .27, .1, -.05, .23)['position']
    position += rng.uniform(-.06, .06, position.shape).astype(np.float32)
    edges = np.array([[[[0, 1], [0, 1], [2, 1]], [[3, 4], [3, 4], [5, 3]]]] * 2)
    coordinate = [[[0., .6, .2], [.1, .75, .25]], [[.25, 1., .1], [.3, .9, .15]]]
    inputs = dict(position=position, edges=edges, coordinate=coordinate, stiffness=[1., 1.5, .75],
                  onset=rng.uniform(.25, .5, (129, 2, 3)), failure=[3., 2.], damage=rng.uniform(0., .4, (129, 2)),
                  active=rng.random((129, 2)) > .1, target_angle=rng.uniform(-.3, .3, (129, 2)))
    result, _ = _check(launch, inputs)
    assert result.valid.all(axis=1).any() and np.any(result.node_force[-1])
    assert np.any(result.failed) and np.any(result.dissipation)
