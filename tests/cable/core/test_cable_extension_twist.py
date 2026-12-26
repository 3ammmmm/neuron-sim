"""Independent energy derivatives and endpoint balances for coupled cables.

Compare both execution levels with the extension-twist reference and independent energy gradients.
"""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.cable.core.cable_extension_twist.reference import run
from neuron_sim.cable.core.cable_extension_twist.reference import run as reference
from tests.support import compiled as compiled_support


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def reference_check(actual, expected, dtype, scale=None):
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.dtype == dtype and actual.shape == expected.shape
    if scale is None:
        scale = np.abs(expected)
    bound = 16 * float(np.finfo(dtype).eps) * (1 + scale)
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound)
    assert ratio <= 1, ratio


def derivatives(extension, twist, rest, axial, torsional, coupling):
    def energy(length_change, rotation):
        return (axial * length_change**2 + 2 * coupling * length_change * rotation
                + torsional * rotation**2) / (2 * rest)

    step = 1e-20
    force = energy(extension + step * 1j, twist).imag / step
    moment = energy(extension, twist + step * 1j).imag / step
    return energy(extension, twist), force, moment


@pytest.mark.parametrize('length,angle', [(2.5, 0), (2, 0.5), (1.75, -0.7)])
@pytest.mark.parametrize('coupling', [1.5, -1.5, 0])
def test_energy_gradient(dtype, length, angle, coupling):
    position = np.array([[[0, 0, 0], [length, 0, 0]]], dtype=dtype)
    material = np.array([[0, 1, 0], [0, np.cos(angle), np.sin(angle)]], dtype=dtype)
    result = run(position, [[0, 1]], material, 2, 4, 3, coupling, fixed=[True, False])
    twist = np.arctan2(float(material[1, 2]), float(material[1, 1]))
    energy, force, torque = derivatives(length - 2, twist, 2, 4, 3, coupling)
    np.testing.assert_array_equal(result.edge_valid, np.array([[True]]), strict=True)
    reference_check(result.strain, [[(length - 2) / 2]], dtype)
    reference_check(result.twist, [[twist]], dtype)
    reference_check(result.energy, [[energy]], dtype)
    reference_check(result.axial_force, [[force]], dtype)
    reference_check(result.torque, [[torque]], dtype)
    reference_check(result.node_force, [[[force, 0, 0], [-force, 0, 0]]], dtype)
    reference_check(result.section_torque, [[[torque, 0, 0], [-torque, 0, 0]]], dtype)
    reference_check(result.reaction_force, [[[-force, 0, 0], [0, 0, 0]]], dtype)
    reference_check(result.reaction_torque, [[[-torque, 0, 0], [0, 0, 0]]], dtype)


def test_reciprocity(dtype):
    position = np.zeros((2, 2, 3), dtype=dtype)
    position[:, 1, 0] = [3, 2]
    material = [[[0, 1, 0], [0, 1, 0]], [[0, 1, 0], [0, 0, 1]]]
    result = run(position, [[0, 1]], material, 2, 4, 2, -1)
    reference_check(result.torque[0], [-0.5], dtype)
    reference_check(result.axial_force[1] / (np.pi / 2), [-0.5], dtype)


def test_rest_and_invalid(dtype):
    position = np.zeros((5, 2, 3), dtype=dtype)
    position[:, 1, 0] = [2, 0, 3, 3, 3]
    material = np.tile([[0, 1, 0], [0, 0, 1]], (5, 1, 1))
    material[2, 0] = [1, 0, 0]
    material[3, 1] = 0
    result = run(position, [[0, 1]], material, 2, 4, 2, 1, np.pi / 2,
                 edge_valid=np.arange(5)[:, None] != 4, fixed=True)
    np.testing.assert_array_equal(result.edge_valid, np.arange(5)[:, None] == 0, strict=True)
    for field in result[1:]:
        assert field.dtype == dtype
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('parameters', [(-1, 2, 3, 1), (0, 2, 3, 1), (2, -1, 3, 0), (2, 2, 0, 0),
                                        (2, 2, 8, -4), (2, 2, 8, 5), (2, 2, np.inf, 0), (2, 2, 3, np.nan)])
def test_unstable(dtype, parameters):
    with pytest.raises(ValueError, match='finite|positive definite'):
        run(np.eye(3, dtype=dtype)[None], [[0, 1]], [0, 0, 1], *parameters)


def test_principal_branch(dtype):
    position = np.array([[[0, 0, 0], [1, 0, 0]]], dtype=dtype)
    result = run(position, [[0, 1]], [[0, 1, 0], [0, 0, -1]], 1, 2, 3, 1, 3 * np.pi / 4)
    reference_check(result.twist, [[3 * np.pi / 4]], dtype)


def test_half_turn(dtype):
    position = np.zeros((129, 2, 3), dtype=dtype)
    position[:, 1, 0] = 1
    material = np.tile(np.array([[0, 1, 0], [0, -1, 0]], dtype=dtype), (129, 1, 1))
    material[:, 1, 2] = np.linspace(-0.01, 0.01, 129)
    result = run(position, [[0, 1]], material, 1, 2, 3, 1)
    sine = material[:, 1, 2:3].astype(float)
    angle = np.arctan2(sine, -1)
    if dtype == np.float32:
        tied = np.abs(sine) <= 16 * np.finfo(np.float32).eps
        assert tied.sum() == 1
        angle[tied] = np.copysign(np.pi, result.twist[tied].astype(float))
    reference_check(result.twist, angle, dtype)
    reference_check(result.axial_force, angle, dtype)
    reference_check(result.torque, 3 * angle, dtype)
    reference_check(result.energy, 1.5 * angle**2, dtype)


def test_rotated_shared_node(dtype):
    rng = np.random.default_rng(2901)
    quaternions = rng.normal(size=(129, 4))
    rotations = np.empty((129, 3, 3))
    for rotation, quat in zip(rotations, quaternions, strict=True):
        mujoco.mju_quat2Mat(rotation.ravel(), quat / np.linalg.norm(quat))
    points = np.array([[-1.25, 0, 0], [0, 0, 0], [0, 2, 0]])
    directors = np.array([[0.25, 1, 1], [0, 0, 1], [-1, 0.5, 1]])
    position = (points @ rotations.transpose(0, 2, 1)).astype(dtype)
    material = (directors @ rotations.transpose(0, 2, 1)).astype(dtype)
    edges = [[1, 2], [0, 1]]
    fixed = np.zeros((129, 3), dtype=bool)
    fixed[::2, 1] = True
    fixed[1::2, [0, 2]] = True
    constants = [(2.25, 2, 3, -1, 0.125), (1, 3, 2, 0.5, -0.25)]
    result = run(position, edges, material, *np.transpose(constants), fixed=fixed)
    np.testing.assert_array_equal(result.edge_valid, np.ones((129, 2), bool), strict=True)
    loads = np.zeros((2, 129, 3, 3))
    scale = np.zeros_like(loads)
    for index, (start, end) in enumerate(edges):
        rest, axial, torsional, coupling, offset = constants[index]
        delta = position[:, end].astype(float) - position[:, start].astype(float)
        length = np.linalg.norm(delta, axis=1)
        axis = delta / length[:, None]
        first = material[:, start].astype(float)
        last = material[:, end].astype(float)
        transverse = first - axis * np.sum(axis * first, axis=1, keepdims=True)
        cosine = np.sum(transverse * last, axis=1)
        sine = np.sum(np.cross(axis, first) * last, axis=1)
        twist = np.arctan2(sine, cosine) - offset
        energy, force, torque = derivatives(length - rest, twist, rest, axial, torsional, coupling)
        reference_check(result.strain[:, index], length / rest - 1, dtype)
        reference_check(result.twist[:, index], twist, dtype)
        reference_check(result.energy[:, index], energy, dtype)
        reference_check(result.axial_force[:, index], force, dtype)
        reference_check(result.torque[:, index], torque, dtype)
        vectors = np.stack([force, torque])[..., None] * axis
        loads[:, :, start] += vectors
        loads[:, :, end] -= vectors
        scale[:, :, start] += np.abs(vectors)
        scale[:, :, end] += np.abs(vectors)
    for index, (total, reaction) in enumerate(((result.node_force, result.reaction_force),
                                                (result.section_torque, result.reaction_torque))):
        reference_check(total, loads[index], dtype, scale[index])
        reference_check(reaction[fixed], -loads[index][fixed], dtype, scale[index][fixed])
        np.testing.assert_array_equal(reaction[fixed], -total[fixed])
        np.testing.assert_array_equal(reaction[~fixed], 0)


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path, monkeypatch):
    if request.param == 'nki':
        return lambda kernel, args: kernel.simulate_batch(*args)
    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = compiled_support.fresh()

    def compiled(kernel, args):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        neff, results = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert sum(compiler.instruction_counts(folder).values()) > 0
        return results

    return compiled


def kernel_check(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert np.isfinite(actual).all()
    error = np.abs(actual.astype(float) - expected)
    ratio = error / (16 * float(np.finfo(np.float32).eps) * (1 + np.abs(expected.astype(float))))
    assert ratio.max() <= 1, ratio.max()
    return error.max(), ratio.max()


def evaluate(execute, kernel, edges, position, material, rest, axial, torsional, coupling,
             offset=0, valid=True, fixed=False):
    from neuron_sim.cable.core.cable_extension_twist import kernel as cable

    nenv = len(position)
    expected = reference(position, edges, material, rest, axial, torsional, coupling, offset, valid, fixed)
    args = (position, material, rest, axial, torsional, coupling, offset, valid, fixed)
    data = SimpleNamespace(nenv=nenv)
    for name, shape, value in zip(kernel.reads, kernel.shapes, args, strict=True):
        tail = shape[2:] if shape[-1] == 3 else shape[2:3]
        setattr(data, name, np.broadcast_to(value, (nenv, *tail)))
    chunks = []
    assert kernel.writes == expected._fields
    for batch in kernel.batches(data):
        physical = execute(kernel, batch)
        fields = []
        for output, target in zip(physical, expected, strict=True):
            assert output.shape == (128, 1, target.shape[1], 3 if target.ndim == 3 else 1)
            assert output.dtype == (np.int32 if target.dtype == bool else np.float32)
            fields.append(output.reshape(128, *target.shape[1:]))
        chunks.append(fields)
    assert len(chunks) == (nenv + 127) // 128
    actual = cable.ExtensionTwist(*(np.concatenate(parts)[:nenv] for parts in zip(*chunks, strict=True)))
    np.testing.assert_array_equal(actual.edge_valid, expected.edge_valid)
    errors = []
    for got, want in zip(actual[1:], expected[1:], strict=True):
        errors.append(kernel_check(got, want))
        if got.ndim == 2:
            np.testing.assert_array_equal(got[~expected.edge_valid], 0)
    loads = ((actual.node_force, actual.reaction_force), (actual.section_torque, actual.reaction_torque))
    for total, reaction in loads:
        np.testing.assert_array_equal(reaction[data.fixed], -total[data.fixed])
        np.testing.assert_array_equal(reaction[~data.fixed], 0)
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize('length, angle, coupling', [
    pytest.param(2.5, 0., 1.5, id='pure-extension'),
    pytest.param(2., 0.5, -1.5, id='pure-twist'),
    pytest.param(1.75, -0.7, 0., id='uncoupled'),
    pytest.param(1.75, -0.7, 1.5, id='mixed'),
])
def test_gradient(execute, length, angle, coupling):
    from neuron_sim.cable.core.cable_extension_twist import kernel as cable

    edges = [[0, 1]]
    position = np.array([[[0, 0, 0], [length, 0, 0]]], np.float32)
    material = np.array([[1, 1, 0], [-0.5, np.cos(angle), np.sin(angle)]], np.float32)
    result = evaluate(execute, cable.build(2, edges), edges, position, material, 2, 4, 3, coupling, fixed=[True, False])
    energy, force, moment = derivatives(length - 2, angle, 2, 4, 3, coupling)
    for got, want in zip(result[3:6], (energy, force, moment), strict=True):
        kernel_check(got, np.array([[want]], np.float32))
    for got, load in ((result.node_force, force), (result.section_torque, moment)):
        kernel_check(got, np.array([[[load, 0, 0], [-load, 0, 0]]], np.float32))


@pytest.mark.simulator
def test_masks_and_wrap(execute):
    from neuron_sim.cable.core.cable_extension_twist import kernel as cable

    edges = [[0, 1]]
    position = np.zeros((7, 2, 3), np.float32)
    position[:, 1, 0] = [2, 0, 3, 3, 3, 2, 1]
    material = np.tile(np.array([[0, 1, 0], [0, 0, 1]], np.float32), (7, 1, 1))
    material[2, 0] = [1, 0, 0]
    material[3, 1] = 0
    material[5, 1, 2] = -1
    offset = np.array([np.pi / 2, 0, 0, 0, 0, 3 * np.pi / 4, -8 * np.pi], np.float32)[:, None]
    result = evaluate(execute, cable.build(2, edges), edges, position, material, 2, 4, 2, 1, offset,
                      np.arange(7)[:, None] != 4, True)
    np.testing.assert_array_equal(result.edge_valid[:, 0], [1, 0, 0, 0, 0, 1, 1])
    for output in result[1:]:
        np.testing.assert_array_equal(output[:5], 0)


@pytest.mark.simulator
def test_rotating_junction(execute):
    from neuron_sim.cable.core.cable_extension_twist import kernel as cable

    edges = [[1, 2], [0, 1], [1, 3]]
    kernel = cable.build(4, edges)
    points = np.array([[-1.25, 0, 0], [0, 0, 0], [0, 2, 0], [1, 0, 1]])
    directors = np.array([[0.25, 1, 1], [0, 0, 1], [-1, 0.5, 1], [0, 1, 1.]])
    indices = np.arange(129)[:, None]
    for frame in range(2):
        phase = np.linspace(0, 1.8 * np.pi, 129) + frame * 0.2
        rotations = np.zeros((129, 3, 3))
        rotations[:, 0, 0] = rotations[:, 1, 1] = np.cos(phase)
        rotations[:, 0, 1] = np.sin(phase)
        rotations[:, 1, 0] = -np.sin(phase)
        rotations[:, 2, 2] = 1
        position = (points @ rotations).astype(np.float32)
        directors[2, 0] = -1 + frame * 1.5
        material = (directors @ rotations).astype(np.float32)
        fixed = (indices + np.arange(4) + frame) % 3 == 0
        coupling = (1 - 2 * frame) * np.array([-1, 0.5, 0.25])
        valid = (indices + np.arange(3) + frame) % 13 != 4
        result = evaluate(execute, kernel, edges, position, material, [2.25, 1, 1.5], [2, 3, 2], [3, 2, 1],
                          coupling, [0.125, -0.25, 0.2], valid, fixed)
        base = reference(points[None].astype(np.float32), edges, directors, [2.25, 1, 1.5], [2, 3, 2], [3, 2, 1],
                         coupling, [0.125, -0.25, 0.2])
        for column in range(3):
            twists = result.twist[valid[:, column], column]
            kernel_check(twists, np.full_like(twists, base.twist[0, column]))


@pytest.mark.simulator
def test_nki_public_run():
    from neuron_sim.cable.core.cable_extension_twist import kernel as cable

    position = np.array([[[0, 0, 0], [1, 0, 0]]], np.float32)
    args = (position, [[0, 1]], [[0, 1, 0], [0, -1, 0]], 1, 2, 3, 1)
    result = cable.run(*args)
    np.testing.assert_array_equal(result.edge_valid, [[True]], strict=True)
    for got, want in zip(result[1:], reference(*args)[1:], strict=True):
        kernel_check(got, want)
    with pytest.raises(ValueError, match='positive definite'):
        cable.run(*args[:-1], 3)
