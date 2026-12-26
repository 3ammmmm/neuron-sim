"""Closed forms and independent Simpson quadrature for cable drag, then identical runtime frames in NKI and trn2 compiler-side simulation."""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.cable.core.cable_drag import reference as numpy_ref
from neuron_sim.cable.core.cable_drag.reference import run
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.mark.parametrize('motion, force, power', [
    ([2, 0, 0], [-24, 0, 0], 48),
    ([0, -3, 4], [0, 90, -120], 750),
    ([-1, 2, 1], [12, -60, -30], 162),
    ([0, 0, 0], [0, 0, 0], 0),
])
def test_uniform_drag(dtype, motion, force, power):
    position = np.array([[[0, 0, 0], [6, 0, 0]]], dtype=dtype)
    for shift in (0, np.array([5, -7, 11], dtype=dtype)):
        velocity = np.full_like(position, motion) + shift
        result = run(position + shift, velocity, np.array([[0, 1]]), shift, 2, 5)
        np.testing.assert_array_equal(result.edge_force, [[force]])
        np.testing.assert_array_equal(result.node_force, np.array([[force, force]]) / 2)
        np.testing.assert_array_equal(result.dissipation_power, [[power]])


@pytest.mark.parametrize('reverse', [False, True])
def test_opposing_flow(dtype, reverse):
    position = np.array([[[0, 0, 0], [0, 0, 6]]], dtype=dtype)
    edges = np.array([[1, 0] if reverse else [0, 1]])
    flow = np.array([[[1, 0, 2], [-1, 0, -2]]], dtype=dtype)
    result = run(position, np.zeros_like(position), edges, flow, 3, 2)
    np.testing.assert_array_equal(result.edge_force, 0)
    np.testing.assert_array_equal(result.node_force, [[[2, 0, 6], [-2, 0, -6]]])
    np.testing.assert_array_equal(result.dissipation_power, [[28]])


def test_collapse_and_reopen(dtype):
    position = np.zeros((2, 3, 3), dtype=dtype)
    velocity = np.zeros_like(position)
    for axis, force in ((1, 4), (0, 10)):
        position[1, 1] = 0
        position[1, 1, axis] = 2
        with np.errstate(all='raise'):
            result = run(position, velocity, np.array([[0, 1]]), [0, 1, 0], 2, 5)
        np.testing.assert_array_equal(result.edge_force, [[[0, 0, 0]], [[0, force, 0]]])
        np.testing.assert_array_equal(result.dissipation_power, [[0], [force]])
        np.testing.assert_array_equal(result.node_force[0], 0)
        np.testing.assert_array_equal(result.node_force[:, 2], 0)


def test_zero_coefficients(dtype):
    position = np.array([[[0, 0, 0], [1, 2, 3], [3, 1, 0]]], dtype=dtype)
    result = run(position, position, np.array([[0, 1], [1, 2]]), [1, -2, 3], 0, 0)
    for field in result:
        np.testing.assert_array_equal(field, 0)


def integrate(position, velocity, edges, flow, axial, transverse):
    position = position.astype(np.float64)
    relative = velocity.astype(np.float64) - flow.astype(np.float64)
    edge_force = np.zeros((*axial.shape, 3))
    power = np.zeros(axial.shape)
    node_force = np.zeros_like(position)
    magnitudes = np.zeros_like(position)
    for env, points in enumerate(position):
        for edge, (start, end) in enumerate(edges):
            delta = points[end] - points[start]
            length = np.linalg.norm(delta)
            if not length:
                continue
            projector = np.outer(delta, delta) / (delta @ delta)
            drag = axial[env, edge] * projector + transverse[env, edge] * (np.eye(3) - projector)
            endpoints = np.zeros((2, 3))
            for fraction, weight in ((0, 1), (0.5, 4), (1, 1)):
                basis = np.array([1 - fraction, fraction])
                speed = basis @ relative[env, [start, end]]
                force = -(drag @ speed) * length * weight / 6
                edge_force[env, edge] += force
                power[env, edge] -= force @ speed
                endpoints += np.outer(basis, force)
            node_force[env, [start, end]] += endpoints
            magnitudes[env, [start, end]] += np.abs(endpoints)
    return (edge_force, node_force, power), magnitudes


def check(actual, reference, scale, dtype):
    assert actual.dtype == dtype and actual.shape == reference.shape
    bound = 16 * float(np.finfo(dtype).eps) * (1 + scale)
    ratio = np.abs(actual.astype(np.float64) - reference) / bound
    assert ratio.max() <= 1, (ratio.max(), np.unravel_index(ratio.argmax(), ratio.shape))


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_chain(dtype, nenv):
    rng = np.random.default_rng(14014)
    edges = np.array([[2, 3], [0, 1], [3, 4], [1, 2]])
    position, velocity, flow = rng.uniform(-1, 1, (3, nenv, 5, 3)).astype(dtype)
    position[1::5, 3] = position[1::5, 2]
    axial, transverse = rng.uniform(0, 1, (2, nenv, 4)).astype(dtype)
    axial[:, 1] = transverse[:, 2] = 0
    result = run(position, velocity, edges, flow, axial, transverse)
    expected, magnitudes = integrate(position, velocity, edges, flow, axial, transverse)
    for name, actual, reference in zip(result._fields, result, expected, strict=True):
        scale = magnitudes if name == 'node_force' else np.abs(reference)
        check(actual, reference, scale, dtype)
    assert np.all(result.dissipation_power >= 0)
    work = np.sum(result.node_force * (velocity - flow), axis=(1, 2))
    assert np.all(work < 0)
    lost = expected[2].sum(axis=1)
    check(-work, lost, lost, dtype)


@pytest.mark.parametrize('axial, transverse', [(-1, 0), (0, np.inf), (np.nan, 1)])
def test_invalid_drag(dtype, axial, transverse):
    position = np.ones((1, 2, 3), dtype=dtype)
    with pytest.raises(ValueError, match='nonnegative'):
        run(position, position, np.array([[0, 1]]), 0, axial, transverse)


@pytest.fixture
def compiler(monkeypatch):
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    module = compiled.fresh()
    return module


def _compiled(compiler, kernel, data, folder):
    from neuron_sim.cable.core.cable_drag import kernel as cable_drag

    batches = []
    for index, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(index)
        artifacts.mkdir(parents=True)
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        stats = compiler.instruction_counts(artifacts)
        assert stats['TENSOR_TENSOR'] > 0
        edge, node, power = outputs
        assert power.shape == (128, 1, data.axial_drag.shape[1], 1)
        batches.append((edge[:, 0], node[:, 0], power[:, 0, :, 0]))
    assert len(batches) == (data.nenv + 127) // 128
    return cable_drag.CableDrag(*(np.concatenate(parts)[:data.nenv] for parts in zip(*batches, strict=True)))


def _check(actual, args):
    position, velocity, edges, flow, axial, normal = args
    expected = numpy_ref.run(*args)
    shape = expected.dissipation_power.shape
    axial, normal = np.broadcast_to(axial, shape), np.broadcast_to(normal, shape)
    magnitudes = np.zeros_like(expected.node_force, dtype=np.float64)
    for index in range(len(edges)):
        single = slice(index, index + 1)
        contribution = numpy_ref.run(position, velocity, edges[single], flow, axial[:, single], normal[:, single])
        magnitudes += np.abs(contribution.node_force)
    for name, result, target in zip(expected._fields, actual, expected, strict=True):
        assert result.shape == target.shape and result.dtype == target.dtype == np.float32
        assert np.isfinite(result).all()
        scale = magnitudes if name == 'node_force' else np.abs(target.astype(np.float64))
        error = np.abs(result.astype(np.float64) - target)
        ratio = error / (16 * float(np.finfo(np.float32).eps) * (1 + scale))
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, result[worst], target[worst])
    assert (actual.dissipation_power >= 0).all()
    inactive = expected.dissipation_power == 0
    np.testing.assert_array_equal(actual.dissipation_power[inactive], 0)
    np.testing.assert_array_equal(actual.edge_force[inactive], 0)
    np.testing.assert_array_equal(actual.node_force[magnitudes == 0], 0)


def _frames(case, nenv):
    rng = np.random.default_rng(114)
    edges = np.array([[0, 1], [1, 2], [3, 1], [1, 4]])
    position = rng.uniform(-1, 1, (nenv, 6, 3)).astype(np.float32)
    velocity = rng.uniform(-1, 1, position.shape).astype(np.float32)
    flow = rng.uniform(-1, 1, position.shape).astype(np.float32)
    axial = rng.uniform(0, 2, (nenv, 4)).astype(np.float32)
    normal = np.array([0, 1, 2, 0.5], np.float32)
    if case in ('axial', 'transverse', 'opposing', 'turn'):
        edges = np.array([[1, 0]])
        position.fill(0)
        position[:, 1, 0] = 6
        velocity[:] = [0, -3, 4] if case == 'transverse' else [2, 0, 0]
        if case == 'opposing':
            velocity[:, 1] *= -1
        axial, normal, flow = 2, 5, 0
    elif case == 'comoving':
        flow = velocity.copy()
    elif case == 'collapse':
        position[:, 1] = position[:, 2]
        position[0] = 0
    elif case == 'repeated':
        edges[2:] = [[1, 0], [0, 1]]
    yield position, velocity, edges, flow, axial, normal
    if case == 'turn':
        position[:, 1] = [0, 6, 0]
        yield position, velocity, edges, flow, axial, normal
        yield position, velocity, edges, [1, 0, 0], 0, 3
    elif case == 'collapse':
        position[:, 1] += [1, 0, 0]
        yield position, velocity, edges, flow, axial, normal


@pytest.mark.parametrize('level', [pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case,nenv', [
    ('axial', 1), ('transverse', 7), ('opposing', 1), ('turn', 7), ('comoving', 7),
    ('collapse', 7), ('repeated', 7), ('heterogeneous', 1), ('heterogeneous', 129),
])
def test_drag(level, case, nenv, request, tmp_path):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.cable.core.cable_drag import kernel as cable_drag

    for frame, args in enumerate(_frames(case, nenv)):
        edges = args[2]
        data = cable_drag._data(*args)
        if frame == 0:
            kernel = cable_drag.build(data.position.shape[1], edges)
            assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        if level == 'nki':
            with _testing.simulator_only():
                result = kernel.simulate(data)
            actual = cable_drag.CableDrag(*(getattr(result, name) for name in kernel.writes))
        else:
            actual = _compiled(request.getfixturevalue('compiler'), kernel, data, tmp_path / str(frame))
        _check(actual, args)
        if case == 'opposing':
            np.testing.assert_array_equal(actual.edge_force, 0)
            assert (actual.dissipation_power > 0).all()
            assert np.any(actual.node_force != 0)


@pytest.mark.simulator
def test_nki_public_entry(monkeypatch):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.cable.core.cable_drag import kernel as cable_drag

    args = next(_frames('heterogeneous', 7))
    with _testing.simulator_only():
        actual = cable_drag.run(*args)
    _check(actual, args)
    monkeypatch.setattr(cable_drag, '_weight', lambda *args: None)
    with pytest.raises(AssertionError, match='edge_force'):
        _check(cable_drag.run(*args), args)


@pytest.mark.simulator
def test_nki_no_edges():
    """With no edges the program reads the positions alone (the kernel's one optional input) and every node force is
    zero, as in the reference."""
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.cable.core.cable_drag import kernel as cable_drag

    rng = np.random.default_rng(3)
    position = rng.uniform(-1, 1, (7, 3, 3)).astype(np.float32)
    args = position, rng.uniform(-1, 1, position.shape).astype(np.float32), np.empty((0, 2), np.int32), 0, 1, 2
    kernel = cable_drag.build(position.shape[1], args[2])
    assert kernel.input_names == ('position',) and kernel.output_names == ('node_force',)
    with _testing.simulator_only():
        actual = cable_drag.run(*args)
    expected = numpy_ref.run(*args)
    assert actual.edge_force.shape == expected.edge_force.shape == (7, 0, 3)
    assert actual.dissipation_power.shape == expected.dissipation_power.shape == (7, 0)
    np.testing.assert_array_equal(actual.node_force, np.zeros_like(position), strict=True)
    np.testing.assert_array_equal(expected.node_force, 0)
