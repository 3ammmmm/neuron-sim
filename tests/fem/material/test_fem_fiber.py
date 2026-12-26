"""Closed-form loads and independent energy derivatives for tetrahedral fibers, the float32 fiber response
including per-lane world-node relabeling, and every physical batch compiled and executed in the trn2
instruction simulator."""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.fem.material.fem_fiber.reference import fem_fiber
from neuron_sim.fem.material.fem_fiber.reference import fem_fiber as numpy_ref
from tests.support import compiled

_UNIT = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
_TET = np.array([[0, 1, 2, 3]])


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _check(actual, expected):
    assert actual.shape == expected.shape
    ratio = np.abs(actual.astype(np.float64) - expected) / (16 * np.finfo(actual.dtype).eps * (1 + np.abs(expected)))
    assert np.max(ratio) <= 1, np.max(ratio)


@pytest.mark.parametrize(('length', 'pre', 'stiffness', 'load', 'energy'), [
    (0, 1, 12, 0, 0),
    (0.75, 1, 12, 0, 0),
    (1, 1, 12, 0, 0),
    (1.5, 1, 12, 6, 0.25),
    (1, 1.5, 12, 9, 0.25),
    (1.5, 0.5, 12, 0, 0),
    (2, 1, 0, 0, 0),
], ids=['collapse', 'compression', 'rest', 'pull', 'pretension', 'slack', 'disabled'])
def test_uniaxial(dtype, length, pre, stiffness, load, energy):
    reference = np.array(_UNIT, dtype)
    current = reference[None] * np.array([length, 2, 0.5], dtype)
    with np.errstate(all='raise'):
        result = fem_fiber(reference, _TET, current, np.array([[2, 0, 0]], dtype),
                           np.array([stiffness], dtype), np.array([pre], dtype))
    assert all(field.dtype == dtype for field in result)
    np.testing.assert_array_equal(result.stretch, [[length]])
    np.testing.assert_array_equal(result.energy, [[energy]])
    np.testing.assert_array_equal(result.first_piola, np.diag([load, 0, 0])[None, None])
    np.testing.assert_array_equal(result.second_piola, np.diag([load / length if length else 0, 0, 0])[None, None])
    forces = np.zeros((1, 4, 3))
    forces[0, :2, 0] = [load / 6, -load / 6]
    np.testing.assert_array_equal(result.element_force, forces[:, None])
    np.testing.assert_array_equal(result.nodal_force, forces)


def test_rigid_motion(dtype):
    reference = np.array(_UNIT, dtype)
    current = reference[None] @ np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype) + 2
    result = fem_fiber(reference, _TET, current, np.array([[3, 4, 0]], dtype),
                       np.array([12], dtype), np.ones(1, dtype))
    np.testing.assert_array_equal(result.stretch, [[1]])
    for field in result[1:]:
        np.testing.assert_array_equal(field, 0)


@pytest.mark.parametrize('sign', [-1, 1])
def test_rotated_pull(dtype, sign):
    reference = np.array(_UNIT, dtype)
    current = reference[None] @ np.array([[0, 1.5, 0], [-1, 0, 0], [0, 0, 1]], dtype) + 3
    result = fem_fiber(reference, _TET, current, np.array([[sign, 0, 0]], dtype),
                       np.array([12], dtype), np.ones(1, dtype))
    np.testing.assert_array_equal(result.stretch, [[1.5]])
    np.testing.assert_array_equal(result.energy, [[0.25]])
    np.testing.assert_array_equal(result.second_piola[0, 0], np.diag([4, 0, 0]))
    np.testing.assert_array_equal(result.first_piola[0, 0], [[0, 0, 0], [6, 0, 0], [0, 0, 0]])
    forces = [[0, 1, 0], [0, -1, 0], [0, 0, 0], [0, 0, 0]]
    np.testing.assert_array_equal(result.element_force[0, 0], forces)
    np.testing.assert_array_equal(result.nodal_force[0], forces)


def _mesh(dtype, count):
    reference = np.array([*_UNIT, [0.5, 0.25, -2], [4, 4, 4]], dtype)
    tets = np.array([[0, 1, 2, 3], [1, 2, 0, 4]])
    current = np.broadcast_to(reference, (count, *reference.shape)).copy()
    current[:, 1, 0] = np.linspace(0.5, 2, count)
    current[:, 2, 0] = 0.5
    current[:, 3, 1] = 0.25
    current[:, 4, 2] = np.linspace(-3, -2, count)
    direction = np.array([[3, 4, 0], [-2, 1, 2]], dtype)
    return reference, tets, current, direction, np.array([2, 3], dtype), np.array([1, 1.25], dtype)


def _line(reference, nodes, direction):
    basis = np.column_stack((np.ones(4), reference[nodes]))
    axis = direction.astype(np.float64) / np.linalg.norm(direction.astype(np.float64))
    weights = np.linalg.solve(basis.T, np.r_[0, axis])
    return axis, weights, abs(np.linalg.det(basis)) / 6


@pytest.mark.parametrize('count', [1, 7, 129])
def test_shared_nodes(dtype, count):
    reference, tets, current, direction, stiffness, pre = _mesh(dtype, count)
    result = fem_fiber(reference, tets, current, direction, stiffness, pre)
    nodal = np.zeros_like(current, dtype=np.float64)
    for elem, nodes in enumerate(tets):
        axis, weights, volume = _line(reference, nodes, direction[elem])
        line = weights @ current[:, nodes].astype(np.float64)
        length = np.linalg.norm(line, axis=1)
        excess = np.maximum(pre[elem] * length - 1, 0)
        load = stiffness[elem] * pre[elem] * excess
        traction = line * (load / length)[:, None]
        local = -volume * weights[None, :, None] * traction[:, None, :]
        nodal[:, nodes] += local
        _check(result.stretch[:, elem], length)
        _check(result.energy[:, elem], volume * stiffness[elem] * excess**2 / 2)
        _check(result.second_piola[:, elem], (load / length)[:, None, None] * np.outer(axis, axis))
        _check(result.first_piola[:, elem], traction[:, :, None] * axis)
        _check(result.element_force[:, elem], local)
    _check(result.nodal_force, nodal)
    np.testing.assert_array_equal(result.nodal_force[:, -1], 0)
    _check(result.element_force.sum(axis=2), np.zeros((count, 2, 3)))
    torque = np.cross(current[:, tets], result.element_force).sum(axis=2)
    _check(torque, np.zeros((count, 2, 3)))


def test_energy_derivative():
    reference, tets, current, direction, stiffness, pre = _mesh(np.float64, 3)
    positions = current[-1]
    result = fem_fiber(reference, tets, positions[None], direction, stiffness, pre)

    def energies(points):
        values = []
        for elem, nodes in enumerate(tets):
            _, weights, volume = _line(reference, nodes, direction[elem])
            stretch = np.linalg.norm(weights @ points[nodes])
            values.append(volume * stiffness[elem] * max(pre[elem] * stretch - 1, 0)**2 / 2)
        return np.array(values)

    step = np.cbrt(np.finfo(np.float64).eps)
    forces = np.empty((len(tets), *positions.shape))
    for index in np.ndindex(positions.shape):
        offset = np.zeros_like(positions)
        offset[index] = step
        forces[:, *index] = (energies(positions - offset) - energies(positions + offset)) / (2 * step)
    local = forces[np.arange(len(tets))[:, None], tets]
    np.testing.assert_allclose(result.element_force[0], local, atol=8 * step**2, rtol=0)
    np.testing.assert_allclose(result.nodal_force[0], forces.sum(axis=0), atol=8 * step**2, rtol=0)


@pytest.mark.parametrize(('field', 'value'), [(3, 0), (3, np.nan), (4, -1), (5, 0)])
def test_invalid_material(dtype, field, value):
    args = _mesh(dtype, 1)
    args[field][0] = value
    with pytest.raises(ValueError):
        fem_fiber(*args)


REST = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, .25, -2], [4, 4, 4]], np.float32)
TETS = np.array([[0, 1, 2, 3], [1, 2, 0, 4]], np.int32)
AXIAL = {
    'collapse': (0, 1, 12), 'compression': (.75, 1, 12), 'rest': (1, 1, 12),
    'pull': (1.5, 1, 12), 'pretension': (1, 1.5, 12), 'slack': (1.5, .5, 12),
    'disabled': (2, 1, 0), 'rotated': (1.5, 1, 12), 'reversed': (1.5, 1, 12), 'rigid': (1, 1, 12),
}
CASES = [*AXIAL, 'shared', 'materials', 'remap', 'invalid', 'all_invalid', 'tail']


def case(name):
    if name in AXIAL:
        length, pre, modulus = AXIAL[name]
        current = REST[None, :4] * np.array([length, 1, 1], np.float32)
        if name in ('rotated', 'reversed', 'rigid'):
            current = current[..., [2, 0, 1]] + 3
        direction = [[3, 4, 0]] if name == 'rigid' else [[-2 if name == 'reversed' else 2, 0, 0]]
        args = current, np.array(direction, np.float32), np.array([modulus], np.float32), np.array([pre], np.float32)
        return REST[:4], TETS[:1], args

    count = 129 if name == 'tail' else 7
    current = np.tile(REST, (count, 1, 1))
    current[:, 1, 0] = np.linspace(.5, 2, count)
    current[:, 2, 0] = .5
    current[:, 3, 1] = .25
    current[:, 4, 2] = np.linspace(-3, -2, count)
    direction = np.tile(np.array([[3, 4, 0], [-2, 1, 2]], np.float32), (count, 1, 1))
    stiffness = np.tile(np.array([2, 3], np.float32), (count, 1))
    pre = np.tile(np.array([1, 1.25], np.float32), (count, 1))
    valid = np.ones((count, 2), bool)
    owners = np.tile(TETS, (count, 1, 1))
    if name in ('materials', 'tail'):
        direction[::2, 0] = [1, -2, 2]
        stiffness[1::3, 1] = .5
        pre[2::3, 0] = 1.5
    if name in ('remap', 'tail'):
        permutation = np.array([5, 2, 4, 0, 1, 3])
        owners[2::3] = permutation[TETS]
        current[2::3, permutation] = current[2::3].copy()
    if name in ('invalid', 'all_invalid', 'tail'):
        valid[::3, 1] = False
        valid[1::3, 0] = False
        if name == 'all_invalid':
            valid[:] = False
        direction[~valid] = np.nan
        stiffness[~valid] = np.inf
        pre[~valid] = np.nan
        current[::3, 4] = np.nan
        owners[1::3, 0] = -1
    return REST, TETS, (current, direction, stiffness, pre, valid, owners)


def reference(rest, tets, args):
    if len(args) == 4:
        return numpy_ref(rest, tets, *args)
    current, direction, stiffness, pre, valid, owners = args
    shape = valid.shape
    fields = [np.zeros((*shape, *tail), np.float32) for tail in ((), (), (3, 3), (3, 3), (4, 3))]
    nodal = np.zeros_like(current)
    for env, live in enumerate(valid):
        if not live.any():
            continue
        original = tets[live].ravel()
        world = owners[env, live].ravel()
        pose = np.zeros_like(rest)
        pose[original] = current[env, world]
        result = numpy_ref(rest, tets[live], pose[None], direction[env, live], stiffness[env, live], pre[env, live])
        for target, expected in zip(fields, result[:-1], strict=True):
            target[env, live] = expected[0]
        nodal[env, world] = result.nodal_force[0, original]
    return *fields, nodal


def check(actual, expected):
    from neuron_sim.fem.material.fem_fiber import kernel as fiber

    ratios = {}
    for name, got, want in zip(fiber.BINDING.writes, actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        assert np.isfinite(got).all(), name
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(want.astype(np.float64)))
        ratio = abs(got.astype(np.float64) - want) / bound
        ratios[name] = float(ratio.max())
        assert ratios[name] <= 1, (name, ratios[name], np.unravel_index(ratio.argmax(), ratio.shape))
        silent = (want == 0).reshape(*want.shape[:2], -1).all(-1)
        np.testing.assert_array_equal(got[silent], 0, err_msg=name)
    return ratios


@pytest.mark.simulator
@pytest.mark.parametrize('name', CASES)
def test_response(name):
    from neuron_sim.fem.material.fem_fiber import kernel as fiber
    from tests.support.kernel_contract_checks import simulator_only

    rest, tets, args = case(name)
    with simulator_only():
        actual = fiber.fem_fiber(rest, tets, *args)
    check(actual, reference(rest, tets, args))
    if name in ('rotated', 'reversed'):
        np.testing.assert_array_equal(actual.first_piola[0, 0], [[0, 0, 0], [6, 0, 0], [0, 0, 0]])
        np.testing.assert_array_equal(actual.nodal_force[0, :, 1], [1, -1, 0, 0])


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 2])
def test_reuse(group):
    from neuron_sim.fem.material.fem_fiber import kernel as fiber
    from tests.support.kernel_contract_checks import simulator_only

    with simulator_only():
        program = fiber.build(REST, TETS, G=group)
        frames = [case(name)[2] for name in ('shared', 'materials', 'remap', 'invalid', 'tail')]
        outputs = [program.run(*args) for args in frames]
    for args, actual in zip(frames, outputs, strict=True):
        check(actual, reference(REST, TETS, args))
    assert not np.array_equal(outputs[0].stretch, outputs[1].stretch)
    assert not np.array_equal(outputs[0].nodal_force, outputs[2].nodal_force)


@pytest.mark.simulator
@pytest.mark.parametrize(('index', 'bad'), [(1, 0), (1, np.inf), (2, -1), (3, 0), (5, -1)])
def test_invalid_active_input(index, bad):
    from neuron_sim.fem.material.fem_fiber import kernel as fiber

    rest, tets, args = case('shared')
    args[index][0, 0] = bad
    with pytest.raises(IndexError if index == 5 else ValueError):
        fiber.fem_fiber(rest, tets, *args)


@pytest.mark.compiled
@pytest.mark.parametrize('name', CASES)
def test_compiled_response(name, tmp_path, monkeypatch):
    from neuron_sim.fem.material.fem_fiber import kernel as fiber

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = compiled.namespace()['compile_trn2']
    rest, tets, args = case(name)
    expected = reference(rest, tets, args)
    program = fiber.build(rest, tets)
    data = program.inputs(*args)
    chunks = [[] for _ in expected]
    for batch, inputs in enumerate(program.batches(data)):
        folder = tmp_path / str(batch)
        folder.mkdir()
        neff, outputs = compiler(program.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for parts, output, want in zip(chunks, outputs, expected, strict=True):
            assert output.shape == (128, 1, want.shape[1], int(np.prod(want.shape[2:])))
            parts.append(output.reshape(128, *want.shape[1:]))
    actual = [np.concatenate(parts)[:data.nenv] for parts in chunks]
    check(actual, expected)
