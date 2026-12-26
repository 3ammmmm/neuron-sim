"""Exact guide loads and complex-step derivatives of the broken path.

The kernel cases compare both NKI execution levels against the reference, including frame changes.
"""

from itertools import count
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.supports.cable_guide.reference import run
from neuron_sim.cable.supports.cable_guide.reference import run as reference


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


@pytest.mark.parametrize(('end', 'lengths', 'forces', 'reaction'), [
    pytest.param([3, 0, 0], [2, 3], [[4, 0, 0], [-4, 0, 0]], [0, 0, 0], id='straight'),
    pytest.param([0, 3, 0], [2, 3], [[4, 0, 0], [0, -4, 0]], [-4, 4, 0], id='bend'),
    pytest.param([-3, 0, 0], [2, 3], [[4, 0, 0], [4, 0, 0]], [-8, 0, 0], id='fold'),
])
def test_directions(dtype, end, lengths, forces, reaction):
    position = np.array([[[-2, 0, 0], end]], dtype=dtype)
    guide = np.zeros((1, 1, 3), dtype=dtype)
    result = run(position, np.zeros_like(position), [[0, 1]], guide, guide, [0], 1, 3, 2)
    np.testing.assert_array_equal(result.side_length, [[lengths]])
    np.testing.assert_array_equal(result.tension, [[4]])
    np.testing.assert_array_equal(result.node_force, [forces])
    np.testing.assert_array_equal(result.guide_force, [[reaction]])
    np.testing.assert_array_equal(result.support_reaction, [[reaction]])


@pytest.mark.parametrize(('start', 'end', 'rates', 'tension', 'forces'), [
    (0, 3, [0, 2], 5, [0, -5]),
    (-2, 0, [1, 0], 3, [3, 0]),
    (0, 0, [0, 0], 0, [0, 0]),
])
def test_collapsed(dtype, start, end, rates, tension, forces):
    position = np.array([[[start, 0, 0], [end, 0, 0]]], dtype=dtype)
    velocity = np.array([[[-1, 2, 0], [2, 0, 1]]], dtype=dtype)
    guide = np.zeros((1, 1, 3), dtype=dtype)
    with np.errstate(all='raise'):
        result = run(position, velocity, [[0, 1]], guide, guide, [0], 1, 0, 1, 1)
    np.testing.assert_array_equal(result.side_length, [[[-start, end]]])
    np.testing.assert_array_equal(result.side_rate, [[rates]])
    np.testing.assert_array_equal(result.tangent[result.side_length == 0], 0)
    np.testing.assert_array_equal(result.tension, [[tension]])
    np.testing.assert_array_equal(result.node_force, [[[value, 0, 0] for value in forces]])
    np.testing.assert_array_equal(result.support_reaction, [[[-sum(forces), 0, 0]]])


def test_moving_guide_and_target(dtype):
    position = np.array([[[-2, 0, 0], [0, 3, 0]]], dtype=dtype)
    guide = np.zeros((1, 1, 3), dtype=dtype)
    speed = np.array([[[3, 1, 4]]], dtype=dtype)
    for target, payout, expected in [(6, -5, 0), (5, 0, 4), (4, -1, 9), (4, 4, 0), (7, 0, 0)]:
        result = run(position, np.zeros_like(position), [[0, 1]], guide, speed, [0], 1, target, 3, 2, payout)
        np.testing.assert_array_equal(result.side_rate, [[[3, -1]]])
        np.testing.assert_array_equal(result.length_rate, [[2]])
        np.testing.assert_array_equal(result.extension, [[5 - target]])
        np.testing.assert_array_equal(result.tension, [[expected]])
        np.testing.assert_array_equal(result.support_reaction, [[[-expected, expected, 0]]])
        if not expected:
            np.testing.assert_array_equal(result.node_force, 0)


def test_reference_shared_support(dtype):
    position = np.array([[[0, 0, 0], [1, 2, 0], [0, 1, 3]]], dtype=dtype)
    guide = np.array([[[1, 0, 0], [0, 1, 0]]], dtype=dtype)
    result = run(position, np.zeros_like(position), [[0, 1], [2, 0]], guide, np.zeros_like(guide),
                 [1, 1], 3, [2, 2], [2, 3])
    np.testing.assert_array_equal(result.tension, [[2, 6]])
    np.testing.assert_array_equal(result.node_force, [[[2, 6, 0], [0, -2, 0], [0, 0, -6]]])
    np.testing.assert_array_equal(result.guide_force, [[[-2, 2, 0], [0, -6, 6]]])
    np.testing.assert_array_equal(result.support_reaction, [[[0, 0, 0], [-2, -4, 6], [0, 0, 0]]])


def path_sides(nodes, guides, edges):
    return np.stack([np.sqrt(((nodes[:, indices] - guides) ** 2).sum(axis=-1)) for indices in edges.T], axis=-1)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_path_derivatives_and_balance(dtype, nenv):
    rng = np.random.default_rng(13013)
    edges = np.array([[3, 0], [1, 3], [0, 2], [2, 3]])
    supports = np.array([2, 0, 2, 0])
    position, velocity, guide, speed = rng.uniform(-1, 1, (4, nenv, 4, 3)).astype(dtype)
    target = rng.uniform(0.5, 3.5, (nenv, 4)).astype(dtype)
    payout = rng.uniform(-1, 1, target.shape).astype(dtype)
    result = run(position, velocity, edges, guide, speed, supports, 3, target, 1.5, 0.5, payout)

    nodes, motion, points, drift = (state.astype(np.float64) for state in (position, velocity, guide, speed))
    step = 1e-20j
    sides = path_sides(nodes + step * motion, points + step * drift, edges)
    rates = sides.imag / step.imag
    gradient = np.stack([path_sides(nodes, points + step * axis, edges).imag / step.imag
                         for axis in np.eye(3)], axis=-1)
    length = sides.real.sum(axis=-1)
    rate = rates.sum(axis=-1)
    extension = length - target
    tension = np.maximum(0, 1.5 * extension + 0.5 * (rate - payout))
    tension[extension < 0] = 0
    forces = tension[..., None, None] * gradient
    nodal = np.zeros_like(nodes)
    reactions = np.zeros((nenv, 3, 3))
    for index, pair in enumerate(edges):
        for side, node in enumerate(pair):
            nodal[:, node] += forces[:, index, side]
            reactions[:, supports[index]] -= forces[:, index, side]

    expected = (sides.real, rates, gradient, length, rate, extension, tension, nodal, -forces.sum(axis=2), reactions)
    for name, actual, ref in zip(result._fields, result, expected, strict=True):
        assert actual.dtype == dtype and actual.shape == ref.shape
        bound = 16 * np.finfo(dtype).eps * (1 + np.abs(ref))
        ratio = np.max(np.abs(actual - ref) / bound)
        assert ratio <= 1, (name, ratio)
    np.testing.assert_array_equal(result.tension[tension == 0], 0)
    np.testing.assert_array_equal(result.support_reaction[:, 1], 0)
    balance = result.node_force.sum(axis=1, dtype=float) + result.support_reaction.sum(axis=1, dtype=float)
    scale = np.abs(nodal).sum(axis=1) + np.abs(reactions).sum(axis=1)
    assert np.all(np.abs(balance) <= 16 * np.finfo(dtype).eps * (1 + scale))


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv

    if request.param == 'nki':
        return _conv.Kernel.simulate
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    from tests.support import compiled as compiled_support
    compiler = compiled_support.fresh()
    launches = count()

    def compiled(kernel, data):
        chunks = {name: [] for name in kernel.writes}
        for args in kernel.batches(data):
            folder = tmp_path / str(next(launches))
            folder.mkdir()
            neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert compiler.instruction_counts(folder)['TENSOR_TENSOR'] > 0
            for name, output in zip(kernel.writes, outputs, strict=True):
                assert output.dtype == np.float32 and output.shape[:2] == (128, kernel.G)
                chunks[name].append(output.reshape(128 * kernel.G, *getattr(data, name).shape[1:]))
        return data.replace(**{name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()})

    return compiled


def _check(execute, kernel, model, data):
    from neuron_sim.runtime import conv as _conv

    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    actual = execute(kernel, data)
    mask = data.valid
    controls = [np.where(mask, value, 0) for value in
                (data.target_length, data.stiffness, data.damping, data.target_rate)]
    expected = reference(data.position, data.velocity, model.edges, np.where(mask[..., None], data.guide_position, 0),
                         np.where(mask[..., None], data.guide_velocity, 0), model.support_id, model.nsupport, *controls)
    for name, value in expected._asdict().items():
        if name not in ('node_force', 'support_reaction'):
            value[~mask] = 0

    target, stiffness, damping, payout = controls
    terms = {
        'extension': expected.length + target,
        'length_rate': abs(expected.side_rate).sum(axis=2),
        'tension': abs(stiffness * expected.extension) + abs(damping * (expected.length_rate - payout)),
        'node_force': np.zeros_like(expected.node_force),
        'support_reaction': np.zeros_like(expected.support_reaction),
    }
    side_loads = abs(expected.tangent * expected.tension[..., None, None])
    terms['guide_force'] = side_loads.sum(axis=2)
    np.add.at(terms['node_force'], (slice(None), model.edges), side_loads)
    np.add.at(terms['support_reaction'], (slice(None), model.support_id), abs(expected.guide_force))
    for name, value in expected._asdict().items():
        got = getattr(actual, name)
        assert got.dtype == value.dtype == np.float32 and got.shape == value.shape
        assert np.isfinite(got).all()
        error = abs(got.astype(np.float64) - value)
        bound = 16 * np.finfo(np.float32).eps * (1 + terms.get(name, abs(value)).astype(np.float64))
        ratio = (error / bound).max()
        assert ratio <= 1, name
        if name not in ('node_force', 'support_reaction'):
            np.testing.assert_array_equal(got[~mask], 0)
    collapsed = expected.side_length == 0
    for values in (actual.side_length, actual.tangent, actual.side_rate):
        np.testing.assert_array_equal(values[collapsed], 0)
    np.testing.assert_array_equal(actual.tension[expected.tension == 0], 0)
    np.testing.assert_array_equal(actual.node_force[terms['node_force'] == 0], 0)
    np.testing.assert_array_equal(actual.support_reaction[terms['support_reaction'] == 0], 0)
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_kernel_shared_support(execute, nenv):
    from neuron_sim.cable.supports.cable_guide import kernel as cable_guide

    model = cable_guide.GuideModel(np.array([[3, 0], [1, 3], [0, 2], [2, 3]]), 5, np.array([2, 0, 2, 0]), 3)
    rng = np.random.default_rng(113)
    position, velocity = rng.uniform(-1, 1, (2, nenv, 5, 3)).astype(np.float32)
    guide, speed = rng.uniform(-1, 1, (2, nenv, 4, 3)).astype(np.float32)
    data = cable_guide.frame(model, position, velocity, guide, speed, [0.5, 1, 1.5, 2], [1, 2, 0.5, 1.5],
                             0.25, rng.uniform(-1, 1, (nenv, 1)))
    _check(execute, cable_guide.build(model), model, data)


@pytest.mark.simulator
@pytest.mark.parametrize(('left', 'right', 'target', 'payout', 'tension'), [
    pytest.param(-2, 3, 5, -2, 3, id='at-limit'),
    pytest.param(-2, 3, 4, 9, 0, id='clamped'),
    pytest.param(0, 3, 2, 0, 2, id='left-zero'),
    pytest.param(-2, 0, 1, 0, 3, id='right-zero'),
    pytest.param(0, 0, 0, -3, 0, id='both-zero'),
])
def test_bend(execute, left, right, target, payout, tension):
    from neuron_sim.cable.supports.cable_guide import kernel as cable_guide

    model = cable_guide.GuideModel(np.array([[0, 1]]), 2, np.array([0]), 1)
    position = np.array([[[left, 0, 0], [0, right, 0]]], np.float32)
    guide = np.zeros((1, 1, 3), np.float32)
    data = cable_guide.frame(model, position, np.zeros_like(position), guide, np.array([[[1, 0, 0]]], np.float32),
                             target, 2, 1, payout)
    actual = _check(execute, cable_guide.build(model), model, data)
    np.testing.assert_array_equal(actual.tension, [[tension]])
    force = np.array([[[tension if left else 0, 0, 0], [0, -tension if right else 0, 0]]], np.float32)
    np.testing.assert_array_equal(actual.node_force, force)
    np.testing.assert_array_equal(actual.support_reaction, -force.sum(axis=1, keepdims=True))


@pytest.mark.simulator
def test_moving_guide(execute):
    from neuron_sim.cable.supports.cable_guide import kernel as cable_guide

    model = cable_guide.GuideModel(np.array([[0, 1], [1, 1]]), 2, np.array([0, 0]), 1)
    kernel = cable_guide.build(model)
    position = np.zeros((7, 2, 3), np.float32)
    position[:, 1, 0] = 2
    guide = np.zeros_like(position)
    guide[:, 0, 0] = 1
    guide[:, 1, 0] = 3
    speed = np.zeros_like(guide)
    for offset, target, velocity, payout, expected in [(0, 1, 1, 0, 4), (1, 5, 2, -1, 0), (2, 2, -1, 1, 5)]:
        guide[:, 1, 0] = 3 + offset
        speed[:, 1, 0] = velocity
        data = cable_guide.frame(model, position, np.zeros_like(position), guide, speed, [1, target], 2, 1, [0, payout])
        actual = _check(execute, kernel, model, data)
        np.testing.assert_array_equal(actual.length_rate[:, 1], 2 * velocity)
        np.testing.assert_array_equal(actual.tension[:, 1], expected)


@pytest.mark.simulator
def test_invalid_slots(execute):
    from neuron_sim.cable.supports.cable_guide import kernel as cable_guide

    model = cable_guide.GuideModel(np.array([[0, 1], [1, 2]]), 3, np.array([1, 1]), 2)
    position = np.zeros((7, 3, 3), np.float32)
    guide = np.ones((7, 2, 3), np.float32)
    valid = np.arange(14).reshape(7, 2) % 3 == 0
    guide[~valid] = [np.nan, np.inf, -np.inf]
    control = np.where(valid, 1., np.nan)
    data = cable_guide.frame(model, position, position, guide, guide, control, control, control, control, valid)
    _check(execute, cable_guide.build(model), model, data)
