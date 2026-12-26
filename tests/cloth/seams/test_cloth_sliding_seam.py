"""Closed-form slip cycles and independent piecewise rail assembly.

Check dynamic material addressing and both load paths in two NKI execution tiers.
"""

from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.cloth.seams.cloth_sliding_seam.reference import cloth_sliding_seam
from neuron_sim.cloth.seams.cloth_sliding_seam.reference import cloth_sliding_seam as reference
from tests.support import compiled

EDGES = ([0, 1], [2, 3, 4, 5, 6])
KNOTS = ([0, 8], [0, 1, 2, 5, 8])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def straight(dtype, shift, **changes):
    position = np.zeros((1, 7, 3), dtype=dtype)
    position[0, :, 0] = [shift, 4 + shift, 0, 0.5, 1, 2.5, 4]
    position[0, 2:, 1] = 1
    options = dict(position=position, velocity=np.zeros_like(position), edges=EDGES, knots=KNOTS,
                   coordinate=[[4, 4]], limits=[-3, 3], stiffness=3, tangent_stiffness=4, friction=1)
    options.update(changes)
    return cloth_sliding_seam(**options)


@pytest.mark.parametrize('shift,offset,load,mode', [
    (0, 0, 0, 'sticking'), (0.125, 0, -0.5, 'sticking'), (0.25, 0, -1, 'sticking'),
    (1.125, 1.75, -1, 'sliding'), (-1.625, -2.75, 1, 'sliding'),
    (1.75, 3, -1, 'limited'), (2.25, 3, -3, 'limited'), (-2, -3, 2, 'limited'),
])
def test_straight(dtype, shift, offset, load, mode):
    result = straight(dtype, shift)
    for value in result:
        assert value.dtype == (np.bool_ if value.dtype.kind == 'b' else dtype)
    for name in ('sticking', 'sliding', 'limited'):
        equal(getattr(result, name), [[name == mode]])
    equal(result.slip, [[offset]])
    equal(result.travel, [[offset / 2]])
    equal(result.tangent, [[[1, 0, 0]]])
    equal(result.point_position[0, 0], [[2 + shift, 0, 0], [2 + offset / 2, 1, 0]])
    equal(result.point_force[0, 0], [[load, 3, 0], [-load, -3, 0]])


def test_cycle(dtype):
    history = np.array([[0]], dtype=dtype)
    for shift, offset, load in [(2, 3, -2), (1.625, 3, -0.5), (1.375, 3, 0.5),
                                (-1.5, -2.5, 1), (-1.25, -2.5, 0), (1, 1.5, -1)]:
        before = history.copy()
        result = straight(dtype, shift, slip=history)
        equal(history, before)
        equal(result.slip, [[offset]])
        equal(result.travel, (offset - before) / 2)
        equal(result.point_force[0, 0, 0], [load, 3, 0])
        equal(result.sticking, before == offset)
        history = result.slip


def test_disconnect_and_rejoin(dtype):
    result = straight(dtype, -2, slip=2, active=False, fixed=True)
    for value in result[3:]:
        equal(value, 0)
    joined = straight(dtype, 0.125, slip=result.slip)
    equal(joined.sticking, True)
    equal(joined.point_force[0, 0, 0], [-0.5, 3, 0])


def test_material_history_after_stretch(dtype):
    history = straight(dtype, 1).slip
    position = np.zeros((1, 7, 3), dtype=dtype)
    position[0, :2, 2] = [-4, -7.25]
    position[0, 2:, 2] = -np.array(KNOTS[1])
    result = straight(dtype, 0, position=position, slip=history)
    equal(result.slip, [[1.5]])
    equal(result.sticking, True)
    equal(result.travel, 0)
    equal(result.tangent, [[[0, 0, -1]]])
    equal(result.point_position[0, 0, 1], [0, 0, -5.5])
    equal(result.point_force[0, 0, 0], [0, 0, 0.5])


def test_weights_and_damping(dtype):
    velocity = np.zeros((1, 7, 3), dtype=dtype)
    velocity[0, 1] = [8, 4, 0]
    velocity[0, 3] = [-4, 0, 2]
    velocity[0, 4] = [4, 0, 6]
    result = straight(dtype, -0.625, coordinate=[[2, 4]], velocity=velocity, damping=2,
                      fixed=[True, False, False, True, False, False, True])
    equal(result.point_velocity[0, 0], [[2, 1, 0], [-2, 0, 3]])
    force = np.array([1, 1, 6])
    expected = np.array([0.75, 0.25, 0, -0.75, -0.25, 0, 0])[:, None] * force
    equal(result.node_force[0], expected)
    equal(result.reaction[0], -expected * np.array([1, 0, 0, 1, 0, 0, 1])[:, None])


def test_corner(dtype):
    position = np.array([[[2, 0, 0], [4, 0, 0], [0, 0, 1], [2, 0, 1], [2, 2, 1]]], dtype=dtype)
    result = cloth_sliding_seam(position, np.zeros_like(position), ([0, 1], [2, 3, 4]),
                                ([0, 1], [0, 1, 5]), [[0.5, 0.5]], [-0.5, 4.5], 2, 2, 1)
    equal(result.travel, [[1.5]])
    equal(result.slip, [[1.5]])
    equal(result.tangent, [[[0, 1, 0]]])
    equal(result.point_position[0, 0, 1], [2, 0.5, 1])
    equal(result.point_force[0, 0, 0], [-2, -1, 2])
    equal(result.node_force[0, 4], [0.5, 0.25, -0.5])


def test_collapsed_spans(dtype):
    position = np.zeros((2, 7, 3), dtype=dtype)
    position[:, :2, 0] = 2.75
    position[:, 2:, 1] = 1
    position[0, 2:, 0] = [0, 1, 1, 3, 3]
    with np.errstate(all='raise'):
        result = cloth_sliding_seam(position, np.zeros_like(position), EDGES, KNOTS, [[4, 1]],
                                    [-1, 7], 1, 4, 1, slip=[[0], [2]], fixed=True)
    equal(result.slip, [[3.25], [2]])
    equal(result.travel, [[1.5], [0]])
    equal(result.tangent[:, 0], [[1, 0, 0], [0, 0, 0]])
    equal(result.node_force[0, 4], [0.25, -0.25, 0])
    equal(result.node_force[1], 0)
    equal(result.reaction, -result.node_force)
    equal(result.sliding, [[True], [False]])


def test_locked_and_free(dtype):
    locked = straight(dtype, 1, limits=[0, 0])
    equal(locked.limited, True)
    equal(locked.point_force[0, 0, 0], [-4, 3, 0])
    free = straight(dtype, 1, friction=0)
    equal(free.slip, [[2]])
    equal(free.point_force[0, 0, 0], [0, 3, 0])
    off = straight(dtype, 1, tangent_stiffness=0, slip=1)
    equal(off.slip, [[1]])
    equal(off.point_force[0, 0, 0], [0, 3, 0])


def test_empty(dtype):
    result = straight(dtype, 0, coordinate=np.empty((0, 2)))
    assert result.point_force.shape == (1, 0, 2, 3)
    equal(result.node_force, 0)


@pytest.mark.parametrize('changes', [dict(knots=([0, 0], KNOTS[1])), dict(limits=[-5, 2]),
                                     dict(slip=4), dict(friction=-1), dict(stiffness=np.nan)])
def test_bad_material(dtype, changes):
    with pytest.raises(ValueError):
        straight(dtype, 0, **changes)


def basis(grid, location):
    return np.array([np.interp(location, grid, column) for column in np.eye(len(grid))])


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_nodes(dtype, count):
    rng = np.random.default_rng(38)
    edges = ([0, 1, 2], [3, 4, 5, 6, 7])
    left, right = [0, 0.5, 1], [0, 0.25, 0.5, 1.5, 2]
    coordinate = np.array([[0.125, 1], [0.375, 0.75], [0.625, 1.25], [0.875, 1]], dtype=dtype)
    shape = (count, len(coordinate))
    position = rng.uniform(-0.5, 0.5, (count, 8, 3)).astype(dtype)
    position[:, :3, 0] += [0, 0.875, 2]
    position[:, 3:, 0] = [0, 0.375, 0.75, 1.25, 2]
    position[:, 3:, 1:] = position[:, 3:4, 1:]
    velocity = rng.uniform(-0.5, 0.5, position.shape).astype(dtype)
    slip = rng.uniform(-0.25, 0.25, shape).astype(dtype)
    friction = rng.uniform(0.1, 0.4, shape).astype(dtype)
    fixed = rng.random(position.shape[:2]) < 0.4
    active = rng.random(shape) > 0.15
    result = cloth_sliding_seam(position, velocity, edges, (left, right), coordinate, [-0.75, 0.75],
                                1.25, 2, friction, 0.375, slip, active, fixed)
    points = np.empty(shape + (2, 3))
    speeds = np.empty_like(points)
    point_force = np.zeros_like(points)
    contributions = np.zeros(shape + (8, 3))
    updated = np.zeros(shape)
    travel = np.zeros(shape)
    modes = np.zeros(shape + (3,), dtype=bool)
    eps = 16 * np.finfo(dtype).eps
    thresholds = 0
    for env in range(count):
        rail = position[env, 3:, 0].astype(float)
        for stitch, (base, neutral) in enumerate(coordinate.astype(float)):
            key = env, stitch
            weights = np.zeros((2, 8))
            weights[0, :3] = basis(left, base)
            anchor = weights[0] @ position[env, :, 0]
            location = neutral
            if active[key]:
                old = neutral + float(slip[key])
                origin = np.interp(old, right, rail)
                radius = float(friction[key]) / 2
                drive = anchor - origin
                low, high = np.interp([neutral - 0.75, neutral + 0.75], right, rail)
                if abs(drive) <= radius:
                    location = old
                    modes[key][0] = True
                else:
                    goal = anchor - np.copysign(radius, drive)
                    location = np.interp(min(high, max(low, goal)), rail, right)
                    modes[key][1 if low < goal < high else 2] = True
                    thresholds += min(abs(goal - low), abs(goal - high)) <= eps * (1 + abs(goal))
                thresholds += abs(abs(drive) - radius) <= eps * (1 + radius)
                updated[key] = location - neutral
                travel[key] = np.interp(location, right, rail) - origin
            weights[1, 3:] = basis(right, location)
            points[key] = weights @ position[env]
            speeds[key] = weights @ velocity[env]
            if active[key]:
                gap = points[key][1] - points[key][0]
                load = 1.25 * gap + 0.375 * (speeds[key][1] - speeds[key][0])
                load[0] = 2 * gap[0]
                point_force[key] = [load, -load]
                contributions[key] = weights.T @ point_force[key]

    equal(np.stack((result.sticking, result.sliding, result.limited), axis=-1), modes)
    equal(result.point_force[~active], 0)
    equal(result.slip[~active], 0)
    equal(result.travel[~active], 0)
    equal(result.reaction[~fixed], 0)
    equal(result.reaction[fixed], -result.node_force[fixed])
    nodes = contributions.sum(axis=1)
    scale = np.abs(contributions).sum(axis=1)
    ratios = {}
    for name, expected in [('slip', updated), ('travel', travel), ('point_position', points),
                           ('point_velocity', speeds), ('point_force', point_force), ('node_force', nodes),
                           ('reaction', np.where(fixed[..., None], -nodes, 0))]:
        actual = getattr(result, name)
        assert actual.dtype == dtype
        magnitude = scale if name in ('node_force', 'reaction') else np.abs(expected)
        ratios[name] = float(np.max(np.abs(actual - expected) / (eps * (1 + magnitude))))
        assert ratios[name] <= 1, ratios
    assert thresholds == 0


CASES = ('stick', 'cross', 'reverse', 'stop', 'corner', 'disconnect', 'collapse', 'tail', 'locked_free')
BOUND = 16 * np.finfo(np.float32).eps


def _case(case, stitches):
    count = 129 if case == 'tail' else 1 if case in ('stick', 'cross') else 7
    rng = np.random.default_rng(138 + stitches)
    position = np.zeros((count, 8, 3), np.float32)
    position[:, :3, 0] = [0.5, 1.5, 2.5]
    position[:, :3, 1] = 0.5
    position[:, 3:, 0] = [0, 0.5, 1, 2, 3]
    velocity = rng.uniform(-0.5, 0.5, position.shape).astype(np.float32)
    coordinate = np.array([[1, 3], [0.25, 2], [2.5, 4]], np.float32)[:stitches]
    shape = count, stitches
    slip = np.zeros(shape, np.float32)
    active = np.ones(shape, bool)
    fixed = rng.random((count, 8)) < 0.3
    fixed[:, [1, 5]] = True
    rail = [3, 4, 5, 6, 7]
    if case == 'stick':
        position[:, :3, 0] += 0.0625
    elif case == 'cross':
        slip[:] = -1.5
        position[:, :3, 0] += 0.875
    elif case == 'reverse':
        rail.reverse()
        slip[:] = 1.25
        position[:, :3, 0] += 0.75
    elif case == 'stop':
        position[:, :3, 0] += np.where(np.arange(count) % 2, -4, 4)[:, None]
        fixed[:] = True
    elif case == 'corner':
        position[:, 6:, 0] = 1
        position[:, 6:, 1] = [1, 2]
        slip[:] = -1.5
    elif case == 'disconnect':
        slip[:] = 0.375
        active[::2] = False
    elif case == 'collapse':
        position[::2, 3:] = 0
        position[1::2, 5] = position[1::2, 4]
        position[1::2, 7] = position[1::2, 6]
        slip[:] = 0.5
    elif case == 'tail':
        position += rng.uniform(-0.09, 0.09, position.shape).astype(np.float32)
        slip[:] = rng.uniform(-1.25, 1.25, shape)
        active[:] = rng.random(shape) > 0.15
        active[-1] = True
        position[-1, :3, 0] += 1.75
    inputs = dict(position=position, velocity=velocity, edges=([0, 1, 2], rail),
                  knots=([0, 1, 3], [0, 1, 2, 4, 6]), coordinate=coordinate, limits=[-2, 2],
                  stiffness=1.5, tangent_stiffness=2., damping=0.375, friction=0.25,
                  active=active, fixed=fixed, slip=slip)
    if case == 'locked_free':
        position[:, :3, 0] += 0.5
        limits = np.tile([-2, 2], (count, stitches, 1))
        limits[::3] = 0
        tangential = np.where(np.arange(count) % 3 == 2, 0., 2.)[:, None]
        inputs.update(limits=limits, friction=0., tangent_stiffness=tangential)
    return inputs


def _compare(inputs, actual, indices, fractions):
    expected = reference(**inputs)
    worst = (0., '', ())

    def check(name, result, target):
        nonlocal worst
        assert result.dtype == target.dtype and result.shape == target.shape, name
        if target.dtype != np.float32:
            np.testing.assert_array_equal(result, target, err_msg=name)
            return
        assert np.isfinite(result).all() and np.isfinite(target).all(), name
        values = target.astype(np.float64)
        ratio = np.abs(result - values) / (BOUND * (np.abs(values) + 1))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        worst = max(worst, (float(ratio[index]), name, tuple(map(int, index))))
        assert ratio[index] <= 1, (name, index, result[index], target[index], ratio[index])

    for name, value, target in zip(expected._fields, actual, expected, strict=True):
        check(name, value, target)
    for side, knots in enumerate(inputs['knots']):
        grid = np.asarray(knots, np.float32)
        location = np.broadcast_to(inputs['coordinate'][:, side], expected.slip.shape)
        if side:
            location = location + expected.slip
        segment = np.searchsorted(grid, location, side='right').clip(1, len(grid) - 1) - 1
        check('segment', indices[..., side], segment.astype(np.int32))
        fraction = (location - grid[segment]) / (grid[segment + 1] - grid[segment])
        check('fraction', fractions[..., side], fraction)
    silent = ~(expected.sticking | expected.sliding | expected.limited)
    for name in ('slip', 'travel', 'point_force'):
        np.testing.assert_array_equal(getattr(actual, name)[silent], getattr(expected, name)[silent])
    np.testing.assert_array_equal(actual.reaction[inputs['fixed']], -actual.node_force[inputs['fixed']])
    np.testing.assert_array_equal(actual.reaction[~inputs['fixed']], 0)


@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('stitches', [1, 3])
@pytest.mark.parametrize('tier', [pytest.param('nki', marks=pytest.mark.simulator),
                                  pytest.param('trn2', marks=pytest.mark.compiled)])
def test_seam(tier, stitches, case, monkeypatch, tmp_path):
    from nki import _config

    from neuron_sim.cloth.seams.cloth_sliding_seam import kernel as seam
    from neuron_sim.runtime.conv import CAPACITY, Kernel
    from tests.support.kernel_contract_checks import simulator_only

    inputs = _case(case, stitches)
    launches = []
    if tier == 'trn2':
        compiler = compiled.namespace()

        def launch(program, *args):
            folder = tmp_path / str(len(launches))
            folder.mkdir()
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compiler['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                                          simulate_compiled=True)
            size = Path(neff).stat().st_size
            assert size and 0 < program.sbuf_peak <= CAPACITY
            launches.append(neff)
            return outputs

        monkeypatch.setattr(Kernel, 'simulate_batch', launch)
        outputs = seam.cloth_sliding_seam(**inputs, diagnostics=True)
        assert len(launches) == (len(inputs['position']) + 127) // 128
    else:
        with simulator_only():
            outputs = seam.cloth_sliding_seam(**inputs, diagnostics=True)
    _compare(inputs, *outputs)


@pytest.mark.simulator
def test_nki_history_reconnect():
    from neuron_sim.cloth.seams.cloth_sliding_seam import kernel as seam

    inputs = _case('cross', 3)
    for active, shift in ((True, 0.), (True, -1.5), (False, 0.), (True, 0.5)):
        inputs['active'][:] = active
        inputs['position'][:, :3, 0] += shift
        outputs = seam.cloth_sliding_seam(**inputs, diagnostics=True)
        _compare(inputs, *outputs)
        inputs['slip'] = outputs[0].slip


@pytest.mark.simulator
def test_empty_stitch_set():
    from neuron_sim.cloth.seams.cloth_sliding_seam import kernel as seam

    inputs = _case('stick', 1)
    inputs.update(coordinate=np.empty((0, 2), np.float32), active=True, slip=0.)
    for value, target in zip(seam.cloth_sliding_seam(**inputs), reference(**inputs), strict=True):
        np.testing.assert_array_equal(value, target, strict=True)
