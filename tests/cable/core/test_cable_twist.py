"""Closed-form twists and independent double-precision matrix transport.

Cable twist comparisons on NKI and on the compiled trn2 program.
"""

from itertools import count
from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.cable.core.cable_twist.reference import run
from neuron_sim.cable.core.cable_twist.reference import run as reference

EDGES = np.array([[0, 1], [1, 2]])
REFERENCE_LINE = np.array([[0, 0, 0], [1, 0, 0], [3, 0, 0]])


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def check(actual, expected, dtype, field='site_xpos'):
    segment = 'kinematics' if field == 'site_xpos' else 'passive'
    assert_fields({field: actual}, {field: np.asarray(expected, float)}, segment, dtype=dtype)


def radial(angles):
    return np.stack([np.zeros_like(angles), np.cos(angles), np.sin(angles)], axis=-1)


@pytest.mark.parametrize('step', [-0.75, 0, 0.375, 2.5])
def test_uniform_twist(dtype, step):
    position = np.zeros((1, 6, 3), dtype)
    position[0, :, 0] = np.arange(6)
    edges = np.column_stack([np.arange(5), np.arange(1, 6)])
    angles = np.arange(5)[None] * step
    material = radial(angles).astype(dtype)
    result = run(position, edges, material, 0, 2, 1, 0.5, 0.25)
    phase = np.unwrap(np.arctan2(material[..., 2].astype(float), material[..., 1].astype(float)))
    expected = np.pad(np.diff(phase), ((0, 0), (1, 1)))
    torque = 2 * np.diff(expected)
    check(result.twist, expected, dtype)
    check(result.spring_torque, 2 * expected, dtype, 'qfrc_spring')
    check(result.edge_torque, torque, dtype, 'qfrc_spring')
    check(result.next_omega, torque / 8, dtype)
    check(result.next_material, radial(phase + torque / 32), dtype)
    np.testing.assert_array_equal(result.damping_torque, 0)


def test_uniform_quarter_turn(dtype):
    position = np.array([[[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0]]], dtype)
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4]])
    material = [[0, 1, 0], [0, 0, 1], [0, -1, 0], [0, 0, -1]]
    result = run(position, edges, material, 0, 2, 1, 1, 0.5)
    check(result.twist, [[0, np.pi / 2, np.pi / 2, np.pi / 2, 0]], dtype)
    check(result.edge_torque, [[np.pi, 0, 0, -np.pi]], dtype, 'qfrc_spring')
    diagonal = np.sqrt(0.5)
    check(result.next_material, [[[0, diagonal, diagonal], [0, 0, 1], [0, -1, 0], [0, -diagonal, -diagonal]]], dtype)


def test_pure_bend(dtype):
    position = np.array([[[0, 0, 0], [1, 0, 0], [1, 2, 0], [1, 2, 3]]], dtype)
    material = np.array([[[0, 1, 1], [-1, 0, 1], [-1, -1, 0]]], dtype)
    result = run(position, np.array([[0, 1], [1, 2], [2, 3]]), material, 0, 4, 1, 1, 0.1)
    np.testing.assert_array_equal(result.hinge_valid, [[False, True, True, False]])
    check(result.transported[:, 1:3], material[:, 1:].astype(float) / np.sqrt(2), dtype)
    np.testing.assert_array_equal(result.twist, 0)
    np.testing.assert_array_equal(result.edge_torque, 0)


@pytest.mark.parametrize('omega', [[-2, 3], [4, 1], [-1, -1]])
def test_damping(dtype, omega):
    result = run(REFERENCE_LINE[None].astype(dtype), EDGES, [0, 1, 0], omega, 0, 0.5, [1, 2], 0.125)
    moment = (omega[1] - omega[0]) / 2
    check(result.damping_torque, [[0, moment, 0]], dtype, 'qfrc_damper')
    check(result.edge_torque, [[moment, -moment]], dtype, 'qfrc_damper')
    check(result.next_omega, [[omega[0] + moment / 8, omega[1] - moment / 4]], dtype)
    check(np.sum(result.edge_torque * np.array(omega, dtype), axis=1), [-2 * moment**2], dtype)


@pytest.mark.parametrize('fixed', [[True, False], [False, True], [True, True]])
def test_fixed(dtype, fixed):
    material = np.array([[[1, 2, 0], [0, 0, 1]]], dtype)
    result = run(REFERENCE_LINE[None].astype(dtype), EDGES, material, [1, -1], 1, 0.25, 2, 0.5, fixed)
    moment = np.pi / 2 - 0.5
    speed = np.array([[1 + moment, -1 - moment]])
    check(result.edge_torque, [[moment, -moment]], dtype, 'qfrc_spring')
    check(result.next_omega, np.where(fixed, [1, -1], speed), dtype)
    rotated = radial([[0, np.pi / 2]] + speed / 2)
    check(result.next_material, np.where(np.array(fixed)[:, None], material, rotated), dtype)
    np.testing.assert_array_equal(result.next_material[:, fixed], material[:, fixed])


@pytest.mark.parametrize('offset', [0, 1.e-5, -1.e-4])
def test_reversal(dtype, offset):
    position = np.array([[[0, 0, 0], [1, 0, 0], [0, offset, 0]]], dtype)
    result = run(position, EDGES, [[0, 1, 0], [0, 0, 1]], [0, 1], 1, 1, 1, 0)
    np.testing.assert_array_equal(result.hinge_valid, [[False, offset != 0, False]])
    np.testing.assert_array_equal(result.frame_valid, True)
    if offset:
        moved = np.array([[-float(position[0, 2, 1]), -1, 0]])
        check(result.transported[:, 1], moved / np.linalg.norm(moved), dtype)
        check(result.twist, [[0, np.pi / 2, 0]], dtype)
    else:
        np.testing.assert_array_equal(result.transported, 0)
        np.testing.assert_array_equal(result.edge_torque, 0)


def test_degenerate_batch(dtype):
    position = np.tile(REFERENCE_LINE.astype(dtype), (5, 1, 1))
    position[0, 0] = position[0, 1]
    position[1, 2] = position[1, 1]
    material = np.tile(np.array([[0, 2, 0], [0, 0, 1]], dtype), (5, 1, 1))
    material[2, 0] = 0
    material[3, 1] = [2, 0, 0]
    with np.errstate(all='raise'):
        result = run(position, EDGES, material, [1, 2], 1, 1, 1, np.array([[1], [1], [1], [1], [0]]))
    valid = np.array([[False, True], [True, False]] * 2 + [[True, True]])
    np.testing.assert_array_equal(result.frame_valid, valid)
    np.testing.assert_array_equal(result.hinge_valid[:, 1], valid.all(axis=1))
    np.testing.assert_array_equal(result.director[~valid], 0)
    np.testing.assert_array_equal(result.binormal[~valid], 0)
    np.testing.assert_array_equal(result.edge_torque[:4], 0)
    np.testing.assert_array_equal(result.next_material[~valid], material[~valid])
    np.testing.assert_array_equal(result.next_material[4], material[4])
    np.testing.assert_array_equal(result.next_omega, np.tile([1, 2], (5, 1)))
    check(result.edge_torque[4], [np.pi / 2 + 1, -np.pi / 2 - 1], dtype)


def unit(vector):
    return vector / np.linalg.norm(vector)


def matrix(axis, angle):
    quaternion = np.empty(4)
    mujoco.mju_axisAngle2Quat(quaternion, unit(axis), angle)
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, quaternion)
    return rotation.reshape(3, 3)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_rotated_chain(dtype, nenv):
    rng = np.random.default_rng(1010)
    rotations = np.array([matrix(rng.normal(size=3), rng.uniform(-np.pi, np.pi)) for _ in range(nenv)])
    position = (np.array([[0, 0, 0], [1, 1, 0], [1, 2, 2], [3, 2, 3]]) @ rotations).astype(dtype)
    material = (np.array([[1, -1, 1], [1, 1, 0], [0, -1, 1]]) @ rotations).astype(dtype)
    omega = rng.normal(size=(nenv, 3)).astype(dtype)
    edges = np.array([[0, 1], [1, 2], [2, 3]])
    order = [2, 0, 1]
    result = run(position, edges[order], material[:, order], omega[:, order], [0, 0.5, 1, 0],
                 [0, 0.25, 0.125, 0], [2, 1, 0.5], 0.125)
    expected = {name: np.zeros_like(value, dtype=float) for name, value in result._asdict().items()}
    for env in range(nenv):
        tangent = np.array([unit(delta) for delta in np.diff(position[env].astype(float), axis=0)])
        reference = material[env].astype(float)
        director = np.array([unit(vector - axis * (axis @ vector))
                             for vector, axis in zip(reference, tangent, strict=True)])
        expected['tangent'][env] = tangent[order]
        expected['director'][env] = director[order]
        expected['binormal'][env] = np.cross(tangent, director)[order]
        speed = omega[env].astype(float)
        torque = np.zeros(3)
        for node, stiffness, damping in [(1, 0.5, 0.25), (2, 1, 0.125)]:
            before, after = tangent[node - 1:node + 1]
            rotation = matrix(np.cross(before, after), np.arccos(before @ after))
            moved = rotation @ director[node - 1]
            target = director[node]
            twist = np.arctan2(target @ np.cross(after, moved), target @ moved)
            expected['transported'][env, node] = moved
            expected['twist'][env, node] = twist
            expected['spring_torque'][env, node] = stiffness * twist
            drag = damping * (speed[node] - speed[node - 1])
            expected['damping_torque'][env, node] = drag
            torque[node - 1:node + 1] += np.array([1, -1]) * (stiffness * twist + drag)
        speed += torque * [1, 0.5, 2] / 8
        expected['edge_torque'][env] = torque[order]
        expected['next_omega'][env] = speed[order]
        for slot, edge in enumerate(order):
            expected['next_material'][env, slot] = matrix(tangent[edge], speed[edge] / 8) @ director[edge]
    np.testing.assert_array_equal(result.frame_valid, True)
    np.testing.assert_array_equal(result.hinge_valid, np.tile([False, True, True, False], (nenv, 1)))
    for name, value in result._asdict().items():
        if value.dtype != bool:
            rule = {'spring_torque': 'qfrc_spring', 'damping_torque': 'qfrc_damper'}.get(name, 'site_xpos')
            check(value, expected[name], dtype, rule)


def test_frame_drift(dtype):
    position = np.array([[[0, 0, 0], [2, -3, 5]]], dtype)
    axis = unit(position[0, 1].astype(float))
    material = np.array([[[4, 1, -2]]], dtype)
    rotation = matrix(axis, 0.375)
    history, reference = [], []
    for _ in range(256):
        direction = material[0, 0].astype(float)
        reference.append(rotation @ unit(direction - (direction @ axis) * axis))
        result = run(position, EDGES[:1], material, 3, 1, 1, 1, 0.125)
        material = result.next_material
        history.append(material[0, 0])
    history = np.array(history)
    check(history, reference, dtype)
    check(np.linalg.norm(history, axis=1), np.ones(256), dtype)
    check(history @ axis.astype(dtype), np.zeros(256), dtype)


def _compiled(kernel, data, folder):
    from tests.support import compiled
    from neuron_sim.cable.core.cable_twist import kernel as cable

    chunks = {name: [] for name in kernel.writes}
    for batch, args in enumerate(kernel.batches(data)):
        artifacts = folder / str(batch)
        artifacts.mkdir(parents=True)
        neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(artifacts),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, output in zip(kernel.output_names, outputs, strict=True):
            logical = getattr(data, name)
            tail = logical.shape[1:]
            width = tail[1] if len(tail) == 2 else 1
            assert output.shape == (128, kernel.G, tail[0], width)
            if logical.dtype == bool:
                assert output.dtype == np.int32 and np.isin(output, [0, 1]).all()
                output = output.astype(bool)
            chunks[name].append(output.reshape(-1, *tail))
    return cable.CableTwist(*(np.concatenate(parts)[:data.nenv] if parts else getattr(data, name)
                              for name, parts in chunks.items()))


def _check(actual, expected, data):
    assert actual._fields == expected._fields
    for name, got, want in zip(actual._fields, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype
        if want.dtype == bool:
            np.testing.assert_array_equal(got, want)
            continue
        assert got.dtype == np.float32
        finite = np.isfinite(want)
        np.testing.assert_array_equal(got[~finite], want[~finite])
        ratio = np.zeros(want.shape)
        target = want[finite].astype(float)
        ratio[finite] = np.abs(got[finite] - target) / (1 + np.abs(target))
        if ratio.size:
            index = np.unravel_index(ratio.argmax(), ratio.shape)
            assert ratio[index] <= 16 * np.finfo(np.float32).eps, (name, index, ratio[index])
    inactive = data.fixed | ~expected.frame_valid | (data.dt == 0)
    for state, original in ((actual.next_material, data.material), (actual.next_omega, data.omega)):
        np.testing.assert_array_equal(state[inactive], original[inactive])
    for field in (actual.transported, actual.twist, actual.spring_torque, actual.damping_torque):
        np.testing.assert_array_equal(field[~expected.hinge_valid], 0)
    np.testing.assert_array_equal(actual.edge_torque[~expected.frame_valid], 0)


@pytest.fixture(params=['level1', pytest.param('level2', marks=pytest.mark.compiled)])
def advance(request, tmp_path, monkeypatch):
    from neuron_sim.cable.core.cable_twist import kernel as cable

    launches = count()

    def run(*args):
        data = cable._data(*args)
        if request.param == 'level1':
            actual = cable.run(*args)
        else:
            kernel = cable.build(args[0].shape[1], args[1])
            actual = _compiled(kernel, data, tmp_path / str(next(launches)))
        _check(actual, reference(*args), data)
        return actual

    return run


KERNEL_LINE = np.array([[[0, 0, 0], [1, 0, 0], [3, 0, 0]]], np.float32)
PAIR = np.array([[0, 1], [1, 2]])
CHAIN = np.array([[0, 1], [1, 2], [2, 3]])


@pytest.mark.simulator
@pytest.mark.parametrize('phase', [-2.4, -0.375, 0.75, 2.8])
def test_signed_twist(advance, phase):
    material = radial(np.array([0., phase], np.float32))
    result = advance(KERNEL_LINE, PAIR, material, [1, -2], 2, 0.25, [1, 2], 0.125)
    moment = 2 * phase - 0.75
    np.testing.assert_allclose(result.edge_torque, [[moment, -moment]], rtol=16 * np.finfo(np.float32).eps, atol=0)
    np.testing.assert_array_equal(result.damping_torque, [[0, -0.75, 0]])


@pytest.mark.simulator
def test_pure_bending(advance):
    position = np.array([[[0, 0, 0], [1, 0, 0], [1, 2, 0], [1, 2, 3]]], np.float32)
    result = advance(position, CHAIN, [[0, 1, 1], [-1, 0, 1], [-1, -1, 0]], 0, 4, 1, 1, 0.1)
    np.testing.assert_array_equal(result.hinge_valid, [[False, True, True, False]])
    np.testing.assert_array_equal(result.twist, 0)
    np.testing.assert_array_equal(result.edge_torque, 0)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_shared_edges(advance, nenv):
    rng = np.random.default_rng(110)
    rotations = np.array([matrix(rng.normal(size=3), rng.uniform(-np.pi, np.pi)) for _ in range(nenv)])
    position = (np.array([[0, 0, 0], [1, 1, 0], [1, 2, 2], [3, 2, 3]]) @ rotations).astype(np.float32)
    material = (np.array([[0, -1, 1], [1, -1, 1], [1, 1, 0]]) @ rotations).astype(np.float32)
    result = advance(position, CHAIN[[2, 0, 1]], material, rng.normal(size=(nenv, 3)).astype(np.float32),
                     [0, 0.5, 1, 0], [0, 0.25, 0.125, 0], [2, 1, 0.5], 0.125)
    total = result.spring_torque + result.damping_torque
    np.testing.assert_array_equal(result.edge_torque[:, 2], total[:, 2] - total[:, 1])


@pytest.mark.simulator
def test_degenerate(advance):
    position = np.tile(KERNEL_LINE, (7, 1, 1))
    position[0, 1] = position[0, 0]
    position[1:4, 2] = 0
    position[2:4, 2, 1] = np.array([4, 5]) * np.finfo(np.float32).eps
    material = np.tile(np.array([[0, 1, 0], [0, 0, 2]], np.float32), (7, 1, 1))
    material[4, 0] = [1, 0, 0]
    material[5, 1] = 0
    result = advance(position, PAIR, material, [1, 2], 1, 0.5, 1, 0.125)
    np.testing.assert_array_equal(result.hinge_valid[:, 1], [False, False, False, True, False, False, True])


@pytest.mark.simulator
@pytest.mark.parametrize('fixed, step', [([True, False], 0.25), ([False, True], 0.25),
                                         ([False, False], [0., 0.125])])
def test_reactions(advance, fixed, step):
    result = advance(KERNEL_LINE, PAIR, [[1, 2, 0], [0, 0, 3]], [1, -1], 1, 0.25, 2, step, fixed)
    assert result.edge_torque[0, 0] > 1
    assert result.edge_torque[0, 0] == -result.edge_torque[0, 1]


@pytest.mark.simulator
def test_carry(advance):
    from neuron_sim.cable.core.cable_twist import kernel as cable

    material = np.array([[[0, 1, 0], [0, 0, 1]]], np.float32)
    speed = np.array([[1, -1]], np.float32)
    expected_material, expected_speed = material, speed
    for frame in range(3):
        position = KERNEL_LINE.copy()
        position[0, 2, 1] = frame * 0.25
        result = advance(position, PAIR, material, speed, 1, 0.125, [1, 2], 0.125)
        inputs = position, PAIR, expected_material, expected_speed, 1, 0.125, [1, 2], 0.125
        expected = reference(*inputs)
        _check(result, expected, cable._data(*inputs))
        expected_material, expected_speed = expected.next_material, expected.next_omega
        assert not np.array_equal(result.next_material, material)
        assert not np.array_equal(result.next_omega, speed)
        material, speed = result.next_material, result.next_omega


@pytest.mark.simulator
def test_isolated_spin(advance):
    result = advance(KERNEL_LINE[:, :2], PAIR[:1], [0, 2, 0], 3, 0, 0, 1, 0.125)
    np.testing.assert_array_equal(result.next_omega, 3)
    np.testing.assert_array_equal(result.edge_torque, 0)
    np.testing.assert_allclose(result.next_material, radial(np.array([[0.375]])),
                               atol=16 * np.finfo(np.float32).eps, rtol=0)


@pytest.mark.simulator
def test_nonfinite_isolation(advance):
    position = np.tile(KERNEL_LINE, (7, 1, 1))
    material = np.tile(np.array([[0, 1, 0], [0, 0, 1]], np.float32), (7, 1, 1))
    material[1, 0, 1] = np.nan
    material[3, 1, 2] = np.inf
    speed = np.zeros((7, 2), np.float32)
    speed[5, 0] = -np.inf
    with np.errstate(invalid='ignore'):
        result = advance(position, PAIR, material, speed, 1, 0.25, 1, 0.125)
    np.testing.assert_array_equal(np.isfinite(result.next_material).all(axis=(1, 2)),
                                  [True, False, True, False, True, True, True])
