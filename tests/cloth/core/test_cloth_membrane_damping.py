"""Analytic modes and scalar virtual work for membrane viscosity.

Compare all membrane damping outputs in the NKI and lowered trn2 simulators.
"""

from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cloth.core.cloth_membrane_damping.reference import cloth_membrane_damping
from neuron_sim.cloth.core.cloth_membrane_damping.reference import cloth_membrane_damping as numpy_ref
from tests.support import compiled as compiled_support

FACE = np.array([[0, 1, 2]])
UV = np.array([[0, 0], [2, 0], [0, 1]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


@pytest.mark.parametrize('length, speed, stretch', [(3, 2, 4), (1, -2, 4), (2, 0, 3), (3, 1, 0)])
def test_axial(dtype, length, speed, stretch):
    position = np.array([[[0, 0, 0], [length, 0, 0], [0, 1, 0]]], dtype=dtype)
    velocity = np.zeros_like(position)
    velocity[0, 1, 0] = speed
    result = cloth_membrane_damping(UV.astype(dtype), position, velocity, FACE, stretch, 7)
    rate = length * speed / 4
    tension = stretch * rate * length / 4
    assert result.valid.item()
    np.testing.assert_array_equal(result.strain_rate[0, 0], [[rate, 0], [0, 0]])
    np.testing.assert_array_equal(result.stress[0, 0], [[stretch * rate, 0], [0, 0]])
    np.testing.assert_array_equal(result.face_force[0, 0], [[tension, 0, 0], [-tension, 0, 0], [0, 0, 0]])
    assert result.dissipation.item() == tension * speed


@pytest.mark.parametrize('shear', [0, 3])
def test_pure_shear(dtype, shear):
    position = np.array([[[0, 0, 0], [2, 0, 0], [0, 1, 0]]], dtype=dtype)
    velocity = position[..., [1, 0, 2]]
    result = cloth_membrane_damping(UV.astype(dtype), position, velocity, FACE, 5, shear)
    np.testing.assert_array_equal(result.strain_rate[0, 0], [[0, 1], [1, 0]])
    np.testing.assert_array_equal(result.stress[0, 0], [[0, 2 * shear], [2 * shear, 0]])
    np.testing.assert_array_equal(result.node_force[0], shear * np.array([[2, 1, 0], [0, -1, 0], [-2, 0, 0]]))
    assert result.dissipation.item() == 4 * shear


@pytest.mark.parametrize('spin, shift', [([0, 0, 0], [3, 4, -1]), ([1, -2, 3], [0, 0, 0]),
                                       ([-2, 1, 1], [3, -2, 4])])
def test_rigid_velocity(dtype, spin, shift):
    position = np.array([[[1, 2, 0], [2, -1, 3], [3, 1, 1]]], dtype=dtype)
    velocity = np.cross(np.array(spin, dtype=dtype), position) + np.array(shift, dtype=dtype)
    result = cloth_membrane_damping(UV.astype(dtype), position, velocity, FACE, 2, 3)
    assert result.valid.item()
    for field in result[2:-1]:
        np.testing.assert_array_equal(field, 0)


def _scalar(uv, points, speeds, stretch, shear):
    coords = uv.tolist()
    twice_area = sum(coords[row][0] * (coords[row - 2][1] - coords[row - 1][1]) for row in range(3))
    area = abs(twice_area) / 2
    basis = [((coords[row - 2][1] - coords[row - 1][1]) / twice_area,
              (coords[row - 1][0] - coords[row - 2][0]) / twice_area) for row in range(3)]

    def derivative(values):
        return [[sum(values[row][axis] * basis[row][dim] for row in range(3))
                 for dim in range(2)] for axis in range(3)]

    gradient = derivative(points.tolist())
    change = derivative(speeds.tolist())
    uu = sum(col[0] * dot[0] for col, dot in zip(gradient, change, strict=True))
    vv = sum(col[1] * dot[1] for col, dot in zip(gradient, change, strict=True))
    gamma = sum(col[0] * dot[1] + col[1] * dot[0] for col, dot in zip(gradient, change, strict=True))
    rate = [[uu, gamma / 2], [gamma / 2, vv]]
    stress = [[stretch * uu, shear * gamma], [shear * gamma, stretch * vv]]
    forces = [[-area * (stretch * (uu * du * gu + vv * dv * gv) + shear * gamma * (du * gv + dv * gu))
               for gu, gv in gradient] for du, dv in basis]
    loss = area * (stretch * (uu**2 + vv**2) + shear * gamma**2)
    return gradient, change, rate, stress, forces, loss


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('per_corner', [False, True])
def test_shared_nodes(dtype, nenv, per_corner):
    rng = np.random.default_rng(609)
    faces = np.array([[0, 1, 2], [2, 3, 1], [3, 2, 4]])
    reference = np.array([[1, 1], [3, 2], [1, 3], [3, 4], [2, 3], [0, 0]], dtype=dtype)
    if per_corner:
        reference = reference[faces]
        reference[1] = [[2, 1], [2, 2], [1, 2]]
    position, velocity = rng.integers(-2, 3, (2, nenv, 6, 3)).astype(dtype) / 2
    stretch = np.array([1, 0.5, 2], dtype=dtype)
    shear = rng.integers(0, 4, (nenv, 3)).astype(dtype) / 2
    active = np.ones((nenv, 3), dtype=bool)
    active[1::2, 1] = False
    result = cloth_membrane_damping(reference, position, velocity, faces, stretch, shear, active)
    assert all(field.dtype == dtype for field in result[:-1])
    assert result.valid.dtype == np.bool_
    np.testing.assert_array_equal(result.valid, active)
    expected = [np.zeros((nenv, 3) + tail) for tail in [(3, 2), (3, 2), (2, 2), (2, 2), (3, 3), ()]]
    assembled = np.zeros(position.shape)
    for env, face in zip(*np.nonzero(active), strict=True):
        indices = faces[face]
        uv = reference[face] if per_corner else reference[indices]
        values = _scalar(uv, position[env, indices], velocity[env, indices],
                         float(stretch[face]), float(shear[env, face]))
        for field, value in zip(expected, values, strict=True):
            field[env, face] = value
        for node, force in zip(indices, values[4], strict=True):
            assembled[env, node] += force
    expected.insert(5, assembled)
    for actual, target in zip(result[:-1], expected, strict=True):
        np.testing.assert_array_equal(actual, target)
    assert np.all(result.dissipation >= 0)
    np.testing.assert_array_equal((velocity * result.node_force).sum(axis=(1, 2)), -result.dissipation.sum(axis=1))
    np.testing.assert_array_equal(result.node_force.sum(axis=1), 0)
    np.testing.assert_array_equal(np.cross(position, result.node_force).sum(axis=1), 0)


def test_rotated_motion(dtype):
    rotation = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=dtype)
    points = np.array([[0, 0, 0], [4, 0, 0], [0, 1, 0]], dtype=dtype)
    speeds = np.array([[0, 0, 0], [2, 0, 0], [0, -1, 0]], dtype=dtype)
    position = (points @ rotation.T + 3)[None]
    velocity = speeds @ rotation.T + np.cross(np.array([2, 1, 3], dtype=dtype), position)
    result = cloth_membrane_damping(UV.astype(dtype), position, velocity, FACE, 2, 4)
    np.testing.assert_array_equal(result.strain_rate[0, 0], [[2, 0], [0, -1]])
    np.testing.assert_array_equal(result.node_force[0], np.array([[4, -2, 0], [-4, 0, 0], [0, 2, 0]]) @ rotation.T)
    assert result.dissipation.item() == 10


def test_degenerate_reference(dtype):
    eps = np.finfo(dtype).eps
    reference = np.array([UV, [[0, 0], [0, 0], [1, 1]], [[0, 0], [1, 0], [2, 0]],
                          [[0, 0], [1, 0], [1, eps]], [[0, 0], [1, 0], [1, 2 * eps]]], dtype=dtype)
    faces = np.tile(FACE, (5, 1))
    position = np.array([[[0, 0, 0], [1, 0, 0], [1, 2 * eps, 0]]], dtype=dtype)
    with np.errstate(all='raise'):
        result = cloth_membrane_damping(reference, position, position, faces, 1, 2, [False, True, True, True, True])
    np.testing.assert_array_equal(result.valid, [[False, False, False, False, True]])
    for field in (*result[:5], result.dissipation):
        np.testing.assert_array_equal(field[~result.valid], 0)
    np.testing.assert_array_equal(result.gradient[0, 4], [[1, 0], [0, 1], [0, 0]])
    np.testing.assert_array_equal(result.node_force, result.face_force[:, 4])


@pytest.mark.parametrize('length', [0, 2])
def test_current_collapse(dtype, length):
    position = np.array([[[0, 0, 0], [length, 0, 0], [0, 0, 0]]], dtype=dtype)
    result = cloth_membrane_damping(UV.astype(dtype), position, position, FACE, 3, 2)
    assert result.valid.item()
    assert result.dissipation.item() == 3 * (length / 2)**4


def test_empty_faces(dtype):
    state = np.ones((7, 3, 3), dtype=dtype)
    result = cloth_membrane_damping(UV.astype(dtype), state, state, FACE[:0], 1, 1)
    assert result.face_force.shape == (7, 0, 3, 3)
    np.testing.assert_array_equal(result.node_force, np.zeros_like(state))


@pytest.mark.parametrize('stretch, shear', [(-1, 1), (1, -1), (np.nan, 0), (0, np.inf)])
def test_invalid_viscosity(dtype, stretch, shear):
    state = np.ones((1, 3, 3), dtype=dtype)
    with pytest.raises(ValueError, match='viscosities'):
        cloth_membrane_damping(UV.astype(dtype), state, state, FACE, stretch, shear)


EPS = np.finfo(np.float32).eps
CASES = ('translation', 'spin', 'stretch', 'compression', 'shear', 'mixed', 'collapse', 'threshold',
         'masked', 'revoke', 'shared', 'tail', 'skew', 'nonfinite')


def _sample(case):
    nenv = {'tail': 129, 'stretch': 1, 'compression': 1, 'shared': 17}.get(case, 7)
    uv = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [2, 1]], np.float32)
    faces = np.array([[0, 1, 2], [3, 1, 2], [1, 4, 3]])
    position = np.zeros((nenv, 5, 3), np.float32)
    position[:, :, :2] = uv
    velocity = np.zeros_like(position)
    stretch, shear, active = 2., 3., True
    if case == 'translation':
        velocity[:] = [2, -1, 4]
    elif case == 'spin':
        position[:, :, 2] = uv[:, 1] / 2
        velocity[:] = np.cross([1, -2, 3], position) + [2, 5, 1]
    elif case in ('stretch', 'compression'):
        velocity[:, :, 0] = uv[:, 0] * (0.5 if case == 'stretch' else -0.5)
    elif case == 'shear':
        velocity[:, :, 0] = uv[:, 1]
    elif case == 'threshold':
        faces = np.tile(faces[:1], (5, 1))
        uv = uv[faces]
        uv[:, 2] = [[0, 0], [2, 0], [1, EPS / 2], [1, EPS], [1, 2 * EPS]]
        position[:, 2] = [1, 2 * EPS, 0]
        velocity[:] = position
    else:
        rng = np.random.default_rng(109)
        position += rng.integers(-4, 5, position.shape) / 16
        velocity[:] = rng.integers(-8, 9, velocity.shape) / 16
        stretch = np.array([1, 2, 0.5], np.float32)
        shear = rng.integers(1, 9, (nenv, 1)).astype(np.float32) / 4
        if case == 'collapse':
            position[:, 1:3] = position[:, :1]
        elif case == 'masked':
            active = np.array([True, True, False])
            position[:, 4] = [np.inf, np.nan, -np.inf]
            velocity[:, 4] = np.nan
            stretch[2] = np.nan
        elif case == 'nonfinite':
            velocity[3, 4] = [np.nan, np.inf, 1]
        elif case == 'shared':
            faces = faces[[2, 0, 1]]
            uv = uv[faces]
            uv[0, 1, 0] += 1
        elif case == 'tail':
            active = np.arange(nenv)[:, None] % 3 != np.arange(3)
            velocity[-1, 1] = [1, 2, 3]
        elif case == 'skew':
            uv = uv @ np.array([[1.2, 0.15], [-0.3, 1.1]], np.float32)
            velocity *= np.float32(0.73)
    return uv, position, velocity, faces, stretch, shear, active


def _compare(actual, expected, case, velocity):
    assert actual._fields == expected._fields
    np.testing.assert_array_equal(actual.valid, expected.valid, strict=True)
    worst = (0., '', ())
    for name in expected._fields[:-1]:
        value, target = getattr(actual, name), getattr(expected, name)
        assert value.dtype == target.dtype == np.float32 and value.shape == target.shape
        for classify in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(classify(value), classify(target))
        if name != 'node_force':
            np.testing.assert_array_equal(value[~expected.valid], 0)
        finite = np.isfinite(target)
        ratio = np.zeros(target.shape, np.float64)
        ref = target[finite].astype(np.float64)
        ratio[finite] = np.abs(value[finite] - ref) / (np.abs(ref) + 1)
        index = tuple(map(int, np.unravel_index(ratio.argmax(), ratio.shape)))
        worst = max(worst, (float(ratio[index]), name, index))
        assert ratio[index] <= 16 * EPS, (case, name, index, ratio[index])
    if case in ('spin', 'translation', 'off'):
        for field in actual[3:7]:
            np.testing.assert_array_equal(field, 0)
    if case in ('stretch', 'compression', 'shear'):
        np.testing.assert_array_equal(actual.dissipation, 1.5 if case == 'shear' else 0.25)
    if case == 'threshold':
        np.testing.assert_array_equal(actual.valid[0], [False, False, False, False, True])
    if case == 'masked':
        np.testing.assert_array_equal(actual.node_force[:, 4], 0)
    if case not in ('masked', 'nonfinite'):
        work = (velocity.astype(np.float64) * actual.node_force).sum(axis=(1, 2))
        loss = actual.dissipation.sum(axis=1, dtype=np.float64)
        assert np.all(loss >= 0)
        assert np.all(np.abs(work + loss) / (1 + loss) <= 16 * EPS)


@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('level', [pytest.param('level1', marks=pytest.mark.simulator),
                                   pytest.param('level2', marks=pytest.mark.compiled)])
def test_damping(case, level, tmp_path):
    from neuron_sim.cloth.core.cloth_membrane_damping import kernel
    from neuron_sim.runtime.conv import Kernel
    from tests.support.kernel_contract_checks import simulator_only

    inputs = _sample(case)
    launches = []

    def compiled(self, *args):
        folder = tmp_path / str(len(launches))
        folder.mkdir()
        compile_trn2 = compiled_support.namespace()['compile_trn2']
        neff, outputs = compile_trn2(self.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert np.isin(outputs[-1], [0., 1.]).all()
        launches.append(neff)
        return outputs

    def run(label, args):
        with np.errstate(invalid='ignore'):
            expected = numpy_ref(*args)
            if level == 'level1':
                with simulator_only():
                    actual = kernel.cloth_membrane_damping(*args)
            else:
                with patch.object(Kernel, 'simulate_batch', compiled):
                    actual = kernel.cloth_membrane_damping(*args)
        _compare(actual, expected, label, args[2])
        return actual

    reuse = nullcontext()
    if case == 'revoke':
        program = kernel.build(faces=inputs[3], vertices=inputs[1].shape[1])
        reuse = patch.object(kernel, 'build', return_value=program)
    with reuse:
        result = run(case, inputs)
        if case == 'revoke':
            assert np.all(result.dissipation > 0)
            active = np.ones_like(result.valid)
            active[3, 1] = False
            partial = run('partial', (*inputs[:-1], active))
            np.testing.assert_array_equal(partial.face_force[active], result.face_force[active])
            np.testing.assert_array_equal(partial.valid, active)
            off = run('off', (*inputs[:4], 0., 0., True))
            np.testing.assert_array_equal(off.strain_rate, result.strain_rate)
            disabled = run('off', (*inputs[:-1], False))
            assert not disabled.valid.any()
            np.testing.assert_array_equal(run(case, inputs).node_force, result.node_force)
    if level == 'level2':
        assert len(launches) == {'tail': 2, 'revoke': 5}.get(case, 1)
