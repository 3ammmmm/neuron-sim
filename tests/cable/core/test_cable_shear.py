"""Closed forms and independent virtual work for cable shear.

The kernel cases run each physical batch through both NKI and trn2 instruction simulation.
"""

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.cable.core.cable_shear.reference import run
from neuron_sim.cable.core.cable_shear.reference import run as reference
from tests.support.chip_probe import resources

BOUND = 16 * np.finfo(np.float32).eps


def closed(actual, expected):
    expected = np.asarray(expected, float)
    assert np.all(np.abs(actual - expected) <= BOUND * (1 + np.abs(expected)))


def inputs(case):
    edges = np.array([[0, 1]])
    position = np.array([[[0, 0, 0], [1, -2, 3]]], np.float32)
    identity = [1, 0, 0, 0]
    if case == 'anisotropic':
        return position, edges, [[[0, 0, 0], [2, 1, 0]]], identity, [[[0, 0, 1], [0, 0, 0]]], 2, [4, 6], [2, 4]
    if case == 'axial':
        position[0, 1] = [3, 0, 0]
        return position, edges, -position, [1, 0, 1, 0], position, 1, [3, 4], 2
    if case == 'spin':
        spin = np.full_like(position, 2)
        return position, edges, np.cross(spin, position) + 5, identity, spin, 2, [2, 4], 7
    if case == 'rotation':
        position = np.concatenate((position, position[..., [2, 0, 1]]))
        spin = np.full_like(position, 0.5)
        quat = np.array([identity, [1, 1, 1, 1]])[:, None]
        return position, edges, np.cross(spin, position), quat, spin, 2, [2, 4], 7
    if case == 'moment':
        position[0, 1] = [1, 0, 2]
        return position, edges, position, identity, position * 0, 1, 2, 1
    if case == 'invalid':
        position = np.tile(position, (9, 1, 1))
        position[0, 1] = 0
        quat = np.tile(np.array(identity, np.float32), (9, 1, 1))
        quat[1] = 0
        quat[7, 0, 2] = np.inf
        length = np.array([1, 1, 0, -1, 1, np.nan, np.inf, 1, 1])[:, None]
        return position, edges, position, quat, position, length, 2, 3, np.arange(9)[:, None] != 4
    if case == 'shared':
        edges = np.array([[1, 0], [2, 1], [3, 2], [0, 2], [2, 1]])
        position = np.tile(np.array([[1, 0, 1], [0, 2, 1], [0, 0, 0], [2, 2, 2], [1, 2, 3]], np.float32), (7, 1, 1))
        return position, edges, position, identity, position * 0, 1, 0, 2, [True, True, False, True, True]
    return random_batch(129)


def random_batch(nenv):
    rng = np.random.default_rng(127027)
    edges = np.array([[0, 1], [1, 2], [1, 3], [3, 0]])
    shape = (nenv, len(edges))
    position, velocity, spin = rng.uniform(-0.5, 0.5, (3, nenv, 4, 3)).astype(np.float32)
    quat = rng.standard_normal((*shape, 4)).astype(np.float32)
    length = rng.uniform(0.8, 1.5, shape).astype(np.float32)
    stiffness, damping = rng.uniform(0.1, 1.2, (2, *shape, 2)).astype(np.float32)
    return position, edges, velocity, quat, spin, length, stiffness, damping, rng.random(shape) > 0.1


def compiled(args, folder):
    from neuron_sim.cable.core.cable_shear import kernel as shear
    from tests.support import compiled

    compiler = compiled.fresh()
    compile_neff = compiler._compile_bir_to_neff

    def observe(graph, options, inputs):
        flags = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_neff(graph, replace(options, neuronx_cc_args=flags), inputs)

    compiler._compile_bir_to_neff = observe
    program = shear.build(args[0].shape[1], args[1])
    data = shear.prepare(*args)
    chunks = []
    for index, batch in enumerate(program.batches(data)):
        path = str(folder / str(index))
        neff, outputs = compiler.compile_trn2(program.function, *batch, artifacts_dir=path, simulate_compiled=True)
        counts = compiler.instruction_counts(path)
        assert Path(neff).stat().st_size > 0 and counts
        stats = resources(Path(path))
        assert 0 < stats['sbuf_bytes_per_partition'] <= program.sbuf_peak <= 212984
        chunks.append(outputs)
    result = []
    for name, parts in zip(program.writes, zip(*chunks, strict=True), strict=True):
        target = getattr(data, name)
        value = np.concatenate(parts)[:data.nenv].reshape(target.shape)
        if name == 'edge_valid':
            assert value.dtype == np.int32 and np.isin(value, [0, 1]).all()
            value = value.astype(bool)
        result.append(value)
    return shear.CableShear(*result)


def compare(actual, expected, edges):
    assert actual._fields == expected._fields
    worst = (0., '', 0)
    for name, got, want in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype
        if name == 'edge_valid':
            np.testing.assert_array_equal(got, want)
            continue
        assert np.isfinite(got).all(), name
        scale = np.abs(want.astype(float))
        if name.startswith('node_'):
            scale.fill(0)
            for edge, pair in enumerate(edges):
                for node, side in zip(pair, ('start', 'end'), strict=True):
                    scale[:, node] += np.abs(getattr(expected, name[5:] + '_' + side)[:, edge])
            np.testing.assert_array_equal(got[scale == 0], want[scale == 0])
        else:
            inactive = ~expected.edge_valid
            np.testing.assert_array_equal(got[inactive], want[inactive])
        ratio = np.abs(got.astype(float) - want) / (BOUND * (1 + scale))
        peak = float(ratio.max())
        row = int(np.unravel_index(ratio.argmax(), ratio.shape)[0])
        assert peak <= 1, (name, peak, row)
        worst = max(worst, (peak, name, row))


@pytest.mark.parametrize('backend', [pytest.param('nki', marks=pytest.mark.simulator),
                                     pytest.param('compiled', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('case', ['anisotropic', 'axial', 'spin', 'rotation', 'moment', 'invalid', 'shared', 'tail129'])
def test_response(case, backend, tmp_path):
    from neuron_sim.cable.core.cable_shear import kernel as shear

    args = inputs(case)
    actual = shear.run(*args) if backend == 'nki' else compiled(args, tmp_path)
    compare(actual, reference(*args), args[1])
    if case == 'anisotropic':
        closed(actual.force_start, [[[3, -5, 0]]])
        closed(actual.torque_end, [[[7.5, 4.5, 0.5]]])
        closed(actual.energy, [[7]])
        closed(actual.dissipation, [[1.5]])
    elif case == 'rotation':
        closed(actual.strain[1], actual.strain[0])
        for field in (actual.node_force, actual.node_torque):
            closed(field[1], field[0][:, [2, 0, 1]])
        np.testing.assert_array_equal(actual.rate, 0)
    elif case == 'axial':
        for field in actual[:-1]:
            np.testing.assert_array_equal(field, 0)
    elif case == 'spin':
        for field in (actual.rate, actual.damping_force, actual.dissipation):
            np.testing.assert_array_equal(field, 0)
    elif case == 'moment':
        orbital = np.cross(args[0], actual.node_force).sum(axis=1)
        np.testing.assert_array_equal(orbital + actual.node_torque.sum(axis=1), 0)
        closed(orbital + actual.torque_start[:, 0], [[0, -3, 0]])


EDGE = np.array([[0, 1]])
IDENTITY = [1, 0, 0, 0]


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check(name, actual, expected, dtype, scale=None):
    expected = np.asarray(expected, dtype=float)
    assert actual.dtype == dtype and actual.shape == expected.shape
    if scale is None:
        scale = np.abs(expected)
    bound = (16 if dtype == np.float32 else 128) * float(np.finfo(dtype).eps) * (1 + scale)
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
    assert ratio <= 1, (name, ratio)


def test_anisotropic(dtype):
    position = np.array([[[0, 0, 0], [1, -2, 3]]], dtype=dtype)
    velocity = [[[0, 0, 0], [2, 1, 0]]]
    omega = [[[0, 0, 1], [0, 0, 0]]]
    out = run(position, EDGE, velocity, IDENTITY, omega, 2, [4, 6], [2, 4])
    np.testing.assert_array_equal(out.edge_valid, np.array([[True]]), strict=True)
    for field, expected in {
        'strain': [0.5, -1], 'rate': [0.5, 0.25], 'elastic_force': [2, -6, 0],
        'damping_force': [1, 1, 0], 'force_start': [3, -5, 0], 'force_end': [-3, 5, 0],
        'torque_start': [7.5, 4.5, 0.5], 'torque_end': [7.5, 4.5, 0.5],
        'energy': 7, 'dissipation': 1.5,
    }.items():
        check(field, getattr(out, field), [[expected]], dtype)


@pytest.mark.parametrize('length', [0.5, 3])
def test_axial(dtype, length):
    position = np.array([[[0, 0, 0], [length, 0, 0]]], dtype=dtype)
    out = run(position, EDGE, -position, [1, 0, 1, 0], position, 1, [3, 4], 2)
    assert out.edge_valid.all()
    for field in out[:-1]:
        np.testing.assert_array_equal(field, 0)


def test_rigid_spin(dtype):
    position = np.array([[[1, 2, 3], [3, 1, 4]]], dtype=dtype)
    omega = np.full_like(position, 2)
    velocity = np.cross(omega, position) + 5
    out = run(position, EDGE, velocity, IDENTITY, omega, 2, [2, 4], 7)
    check('energy', out.energy, [[3]], dtype)
    for field in (out.rate, out.damping_force, out.dissipation):
        np.testing.assert_array_equal(field, 0)


def test_common_rotation(dtype):
    rng = np.random.default_rng(27028)
    quat = rng.normal(size=(129, 1, 4))
    quat = (quat / np.linalg.norm(quat, axis=-1, keepdims=True)).astype(dtype)
    axes = directors(quat)
    normal = np.cross(axes[..., 0, :], axes[..., 1, :])
    direction = (axes[..., 0, :] - axes[..., 1, :] + normal) / 2
    position = np.concatenate((np.zeros_like(direction), direction), axis=1).astype(dtype)
    spin = np.broadcast_to(np.array([0.25, -0.5, 0.125], dtype=dtype), position.shape)
    velocity = np.cross(spin, position)
    out = run(position, EDGE, velocity, quat, spin, 1, [1, 2], 3)
    offset = local_offset(position.astype(float), axes, EDGE, velocity.astype(float), spin.astype(float))
    check('rotated strain', out.strain, offset.real, dtype)
    force = np.einsum('...i,...ij->...j', offset.real * [1, 2], axes)
    check('rotated force', out.elastic_force, force, dtype)
    np.testing.assert_array_equal(out.rate, 0)
    np.testing.assert_array_equal(out.dissipation, 0)


def test_failed_edges(dtype):
    position = np.tile(np.array([[[0, 0, 0], [1, 2, 3]]], dtype=dtype), (6, 1, 1))
    position[0, 1] = 0
    quat = np.tile(IDENTITY, (6, 1, 1))
    quat[1] = 0
    length = np.array([1, 1, 0, -1, 1, 1])[:, None]
    mask = np.arange(6)[:, None] != 4
    with np.errstate(all='raise'):
        out = run(position, EDGE, position, quat, position, length, 2, 3, mask)
    np.testing.assert_array_equal(out.edge_valid, np.arange(6)[:, None] == 5, strict=True)
    for field in out[:-1]:
        np.testing.assert_array_equal(field[:-1], 0)
    np.testing.assert_array_equal(out.energy[-1], [5])
    np.testing.assert_array_equal(out.dissipation[-1], [15])


def test_shared_node(dtype):
    position = np.array([[[1, 0, 1], [0, 2, 1], [0, 0, 0], [2, 2, 2]]], dtype=dtype)
    edges = np.array([[2, 1], [0, 2], [2, 3]])
    out = run(position, edges, position, IDENTITY, position * 0, 1, 0, 2, [True, True, False])
    check('node_force', out.node_force, [[[-2, 0, 0], [0, -4, 0], [2, 4, 0], [0, 0, 0]]], dtype)
    check('node_torque', out.node_torque, [[[0, 1, 0], [-2, 0, 0], [-2, 1, 0], [0, 0, 0]]], dtype)
    np.testing.assert_array_equal(out.energy, 0)
    np.testing.assert_array_equal(out.dissipation, [[8, 2, 0]])


def test_missing_end_moment_breaks_balance(dtype):
    position = np.array([[[0, 0, 0], [1, 0, 2]]], dtype=dtype)
    out = run(position, EDGE, position, IDENTITY, position * 0, 1, 2, 1)
    orbital = np.cross(position, out.node_force).sum(axis=1)
    np.testing.assert_array_equal(orbital + out.node_torque.sum(axis=1), 0)
    np.testing.assert_array_equal(orbital + out.torque_start[:, 0], [[0, -3, 0]])


def directors(quat):
    matrices = np.empty((*quat.shape[:-1], 3, 3))
    for index in np.ndindex(quat.shape[:-1]):
        unit = quat[index].astype(float)
        mujoco.mju_normalize4(unit)
        mujoco.mju_quat2Mat(matrices[index].ravel(), unit)
    return matrices.swapaxes(-1, -2)[..., :2, :]


def local_offset(position, axes, edges, translation, rotation):
    start, end = edges.T
    step = 1e-20j
    moved = position + step * translation
    turn = (rotation[:, start] + rotation[:, end]) / 2
    rotated = axes + step * np.cross(turn[..., None, :], axes)
    return np.einsum('...ij,...j->...i', rotated, moved[:, end] - moved[:, start])


@pytest.mark.parametrize('damped', [False, True])
def test_virtual_work_and_balance(dtype, damped):
    rng = np.random.default_rng(27027)
    edges = np.array([[2, 0], [3, 2], [1, 3]])
    quat = rng.normal(size=(129, 3, 4))
    quat = (quat / np.linalg.norm(quat, axis=-1, keepdims=True)).astype(dtype)
    axes = directors(quat)
    position, velocity, omega = rng.uniform(-0.5, 0.5, (3, 129, 4, 3)).astype(dtype)
    length = rng.uniform(0.75, 1.5, (129, 3)).astype(dtype)
    modulus = rng.uniform(0.25, 1.5, (129, 3, 2)).astype(dtype)
    stiffness, damping = (0, modulus) if damped else (modulus, 0)
    out = run(position, edges, velocity, quat, omega, length, stiffness, damping)
    assert out.edge_valid.all()
    pos, vel, spin, rest, coeff = [value.astype(float) for value in (position, velocity, omega, length, modulus)]
    offset = local_offset(pos, axes, edges, vel, spin)
    displacement = offset.real
    speed = offset.imag / 1e-20
    check('strain', out.strain, displacement / rest[..., None], dtype)
    check('rate', out.rate, speed / rest[..., None], dtype)
    state = speed if damped else displacement
    potential = np.sum(coeff * state**2, axis=-1) / rest
    check('power' if damped else 'energy', out.dissipation if damped else out.energy,
          potential if damped else potential / 2, dtype)
    np.testing.assert_array_equal(out.energy if damped else out.dissipation, 0)
    np.testing.assert_array_equal(out.elastic_force if damped else out.damping_force, 0)
    shift, turn = rng.normal(size=(2, *pos.shape))
    variation = local_offset(pos, axes, edges, shift, turn).imag
    perturbed = state + 1j * variation
    derivative = np.sum(coeff * perturbed**2 / (2 * rest[..., None]), axis=(1, 2)).imag / 1e-20
    force = np.einsum('...i,...ij->...j', coeff * state / rest[..., None], axes)
    start, end = edges.T
    moment = np.cross(pos[:, end] - pos[:, start], force) / 2
    check('force_start', out.force_start, force, dtype)
    check('force_end', out.force_end, -force, dtype)
    check('torque_start', out.torque_start, moment, dtype)
    check('torque_end', out.torque_end, moment, dtype)
    incidence = np.eye(pos.shape[1])[start] - np.eye(pos.shape[1])[end]
    loads = incidence.T @ force
    couples = abs(incidence.T) @ moment
    check('node_force', out.node_force, loads, dtype, abs(incidence.T) @ abs(force))
    check('node_torque', out.node_torque, couples, dtype, abs(incidence.T) @ abs(moment))
    work = np.sum(out.node_force * shift + out.node_torque * turn, axis=(1, 2))
    scale = np.sum(abs(loads * shift) + abs(couples * turn), axis=(1, 2))
    check('directional derivative', -work.astype(dtype), derivative, dtype, scale)
    zeros = np.zeros((len(pos), 3))
    check('linear', out.node_force.sum(axis=1), zeros, dtype, abs(loads).sum(axis=1))
    angular = np.cross(position, out.node_force) + out.node_torque
    scale = (abs(np.cross(pos, loads)) + abs(couples)).sum(axis=1)
    check('angular', angular.sum(axis=1), zeros, dtype, scale)
