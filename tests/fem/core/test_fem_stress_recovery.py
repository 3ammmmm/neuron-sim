"""Both simulation levels exercise the complete result on the same frames.

Analytic and independent patch checks for tetrahedral stress recovery.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.fem.core.fem_stress_recovery.reference import fem_stress_recovery as numpy_ref
from neuron_sim.fem.core.fem_boundary_mesh.reference import fem_boundary_mesh
from neuron_sim.fem.core.fem_embedded_surface.reference import fem_embedded_surface
from neuron_sim.fem.material.fem_first_piola import fem_first_piola
from neuron_sim.fem.core.fem_stress_recovery.reference import fem_stress_recovery
from neuron_sim.fem.core.fem_tet_deformation import run
from tests.support import compiled

CASES = [('interface', 1), ('stretch', 7), ('rotation', 129), ('failed', 9), ('normals', 5),
         ('unsupported', 3), ('mixed', 129), ('empty', 1), ('no_points', 7)]


def _frame(case, nenv):
    gradient = np.tile(np.eye(3, dtype=np.float32), (nenv, 3, 1, 1))
    first_piola = gradient * np.array([2, -3, 6], np.float32)[None, :, None, None]
    valid = np.ones((nenv, 3), bool)
    normal = np.tile(np.array([1, -2, 2], np.float32), (nenv, 5, 1))
    volume = np.array([1, 2, 3], np.float32)
    data = dict(nnode=7, tets=np.array([[0, 1, 2, 3], [0, 3, 2, 5], [2, 1, 0, 4]]),
                material=np.array([71, -4, 71], np.int32), volume=volume, gradient=gradient,
                first_piola=first_piola, valid=valid, owner=np.array([0, 1, 2, -1, 0]),
                weights=np.array([[1, 0, 0, 0], [1, 0, 0, 0], [.1, .2, .3, .4], [0] * 4,
                                  [.25, .125, .125, .5]], np.float32), normal=normal)
    if case == 'stretch':
        gradient[:, 0, 0, 0] = np.linspace(.5, 2, nenv)
        gradient[:, 2, 1, 2] = .75
        first_piola[:, 0, 2, 1] = -.8
        data['valid'] = np.array([True, False, True])
    elif case == 'rotation':
        angle = np.linspace(-.4, 2.1, nenv)
        rotation = gradient[:, 0]
        rotation[:, 0, 0] = rotation[:, 1, 1] = np.cos(angle)
        rotation[:, 1, 0] = np.sin(angle)
        rotation[:, 0, 1] = -np.sin(angle)
        gradient[:] = rotation[:, None]
        first_piola[:] = (rotation @ np.diag([2, -1, .5]))[:, None]
        normal[:] = (rotation @ [1, -2, 2])[:, None]
    elif case == 'failed':
        valid[::3, 0] = False
        gradient[1::3, 0, 1, 0] = np.nan
        first_piola[2::3, 2, 0, 2] = -np.inf
        gradient[::2, 1, 2, 2] = -1
        gradient[1::2, 2, 0] = 0
        first_piola[0, 0] = np.nan
    elif case == 'normals':
        normal[:, 0] = 0
        normal[:, 1, 2] = np.inf
        normal[:, 2, 0] = np.nan
        normal[:, 4] = [1, 0, 0]
    elif case == 'unsupported':
        volume[:] = [0, -1, np.inf]
    elif case == 'mixed':
        rng = np.random.default_rng(131)
        gradient += rng.uniform(-.2, .2, gradient.shape).astype(np.float32)
        first_piola[:] = rng.normal(size=gradient.shape)
        normal[:] = rng.normal(size=normal.shape)
        valid[:] = rng.random(valid.shape) > .2
        valid[-1] = [True, False, True]
    elif case == 'no_points':
        data['material'] = np.full(3, 42, np.int64)
        data['normal'] = normal[:, :0]
        data['owner'] = data['owner'][:0]
        data['weights'] = data['weights'][:0]
    elif case == 'empty':
        for name in ('volume', 'material', 'tets'):
            data[name] = data[name][:0]
        for name in ('gradient', 'first_piola', 'valid'):
            data[name] = data[name][:, :0]
        data['owner'][:] = -1
    return data


def _check(actual, expected):
    assert actual._fields == expected._fields
    peak = 0.
    for field in expected._fields:
        got, ref = getattr(actual, field), getattr(expected, field)
        assert got.shape == ref.shape and got.dtype == ref.dtype, field
        if ref.dtype != np.float32:
            np.testing.assert_array_equal(got, ref, err_msg=field)
            continue
        assert np.isfinite(got).all(), field
        ratio = np.abs(got.astype(np.float64) - ref) / ((np.abs(ref.astype(np.float64)) + 1) * 16 * np.finfo('f').eps)
        worst = ratio.max(initial=0.)
        assert worst <= 1, (field, worst)
        peak = max(peak, worst)
        prefix = field.split('_')[0]
        mask = getattr(expected, f'{prefix}_valid' if prefix in ('node', 'point', 'element') else 'traction_valid')
        np.testing.assert_array_equal(got[~mask], ref[~mask], err_msg=field)


def _program(data):
    from neuron_sim.fem.core.fem_stress_recovery import kernel as recovery

    return recovery.build(data['nnode'], data['tets'], data['material'], data['owner'])


def _inputs(data):
    from neuron_sim.fem.core.fem_stress_recovery import kernel as recovery

    return tuple(data[name] for name in recovery.BINDING.reads)


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv', CASES)
def test_nki(case, nenv):
    from neuron_sim.fem.core.fem_stress_recovery import kernel as recovery
    from tests.support.kernel_contract_checks import simulator_only

    data = _frame(case, nenv)
    expected = numpy_ref(**data)
    with simulator_only():
        actual = recovery.fem_stress_recovery(**data)
    _check(actual, expected)
    if case == 'interface':
        np.testing.assert_array_equal(actual.point_stress[0, :2, 0, 0], [5, -3])


@pytest.mark.compiled
@pytest.mark.parametrize('case,nenv', CASES)
def test_trn2(case, nenv, tmp_path):
    from neuron_sim.runtime.conv import CAPACITY

    data = _frame(case, nenv)
    program = _program(data)
    assert program.sbuf_peak <= CAPACITY
    tools = compiled.namespace()
    batches = []

    def launch(*args):
        folder = tmp_path / str(len(batches))
        folder.mkdir()
        neff, outputs = tools['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        size = Path(neff).stat().st_size
        assert size > 0
        for name, output in zip(program.writes, outputs, strict=True):
            if name.endswith('_valid'):
                assert output.dtype == np.int32 and ((output == 0) | (output == 1)).all()
        batches.append(neff)
        return outputs

    actual = program.run(*_inputs(data), launch=launch)
    assert len(batches) == (nenv + 127) // 128
    _check(actual, numpy_ref(**data))


@pytest.mark.simulator
def test_nki_rebind_last_environment():
    from tests.support.kernel_contract_checks import simulator_only

    data = _frame('mixed', 129)
    program = _program(data)
    with simulator_only():
        before = program.run(*_inputs(data))
    _check(before, numpy_ref(**data))
    data['valid'][-1, 0] = False
    data['gradient'][-1, 2, 0, 0] += .5
    data['first_piola'][-1, 2, 1, 0] -= 1
    data['normal'][-1, 2] *= -1
    with simulator_only():
        after = program.run(*_inputs(data))
    _check(after, numpy_ref(**data))
    assert not after.point_valid[-1, 0] and before.point_valid[-1, 0]
    assert not np.array_equal(before.traction[-1, 2], after.traction[-1, 2])
    np.testing.assert_array_equal(before.node_stress[:-1], after.node_stress[:-1])


@pytest.mark.simulator
def test_nki_detect_missing_frame_transform():
    from neuron_sim.fem.core.fem_stress_recovery import kernel as recovery
    from tests.support.kernel_contract_checks import simulator_only

    data = _frame('rotation', 7)
    expected = numpy_ref(**data)
    def omit_transform(cx, piola, transpose):
        return cx.binary('copy', piola)

    with patch.object(recovery, 'emit_mat_mat', omit_transform), simulator_only():
        wrong = recovery.fem_stress_recovery(**data)
    with pytest.raises(AssertionError, match='element_stress'):
        _check(wrong, expected)


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


TETS = np.array([[0, 1, 2, 3], [2, 1, 0, 4], [0, 3, 2, 5]])
MATERIAL = np.array([71, 71, 4])


def check(actual, expected, dtype):
    assert actual.dtype == dtype
    expected = np.asarray(expected, dtype=np.float64)
    ratio = np.abs(actual.astype(np.float64) - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
    assert np.max(ratio, initial=0) <= 1


def inputs(dtype, nenv=1):
    gradient = np.broadcast_to(np.eye(3, dtype=dtype), (nenv, 3, 3, 3)).copy()
    return dict(
        nnode=7, tets=TETS, material=MATERIAL, volume=np.array([1, 3, 2], dtype=dtype),
        gradient=gradient, first_piola=gradient * np.array([2, 6, -3], dtype=dtype)[None, :, None, None],
        valid=np.ones((nenv, 3), bool), owner=np.array([0, 1, 2]),
        weights=np.array([[.5, .25, 0, .25], [.125, .25, .125, .5], [.5, 0, .25, .25]], dtype=dtype),
        normal=np.broadcast_to(np.array([1, -2, 2], dtype=dtype), (nenv, 3, 3)).copy(),
    )


@pytest.mark.parametrize('load', [0, 1, -2])
def test_uniform_boundary(dtype, load):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -3]], dtype=dtype)
    tets = TETS[:2]
    affine = np.array([[2, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=dtype)
    current = (reference @ affine.T)[None]
    gradient, volume, _ = run(reference, tets, current)
    boundary = fem_boundary_mesh(reference, tets, current)
    points = reference[boundary.faces].mean(axis=1)
    binding = fem_embedded_surface(
        reference, tets, points, boundary.owner, current, np.zeros_like(current), np.zeros_like(points[None])
    )
    assert binding.valid.all()
    second = np.broadcast_to(np.diag(np.array([1, 2, -4], dtype=dtype)) * load, gradient.shape)
    result = fem_stress_recovery(
        len(reference), tets, np.array([7, 7]), volume, gradient, fem_first_piola(gradient, second, True),
        True, binding.owner, binding.weights, boundary.normal,
    )
    exact = np.array([[3, 1, 0], [1, 1, 0], [0, 0, -2]]) * load
    assert result.node_valid.all() and result.point_valid.all() and result.traction_valid.all()
    for field in (result.element_stress, result.node_stress, result.point_stress):
        check(field, exact, dtype)
    unit = boundary.normal.astype(np.float64)
    unit /= np.linalg.norm(unit, axis=-1, keepdims=True)
    force = unit @ exact.T
    scalar = (unit * force).sum(axis=-1)
    check(result.traction, force, dtype)
    check(result.normal_traction, scalar, dtype)
    check(result.tangential_traction, force - scalar[..., None] * unit, dtype)


def test_interface_sides(dtype):
    data = inputs(dtype)
    data['weights'][:] = [[.5, 0, .25, .25], [0, 0, 0, 1], [.5, .25, .25, 0]]
    data['normal'][0, 2] *= -1
    result = fem_stress_recovery(**data)
    np.testing.assert_array_equal(result.materials, [4, 71])
    np.testing.assert_array_equal(result.node_volume[0], [[2, 4], [0, 4], [2, 4], [2, 1], [0, 3], [2, 0], [0, 0]])
    np.testing.assert_array_equal(result.node_stress[0, 0], np.array([-3, 5])[:, None, None] * np.eye(3))
    check(result.point_stress[0], np.array([4.25, 6, -3])[:, None, None] * np.eye(3), dtype)
    check(result.normal_traction[0], [4.25, 6, -3], dtype)
    check(result.tangential_traction, 0, dtype)


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_patch_reconstruction(dtype, nenv):
    data = inputs(dtype, nenv)
    rng = np.random.default_rng(3107)
    gradient = data['gradient']
    gradient += rng.uniform(-.2, .2, gradient.shape).astype(dtype)
    raw = rng.uniform(-.5, .5, gradient.shape).astype(dtype)
    data['first_piola'] = gradient @ (raw + raw.swapaxes(-1, -2))
    data['valid'][:, 1] = np.arange(nenv) % 3 != 1
    data['normal'][:] = rng.normal(size=data['normal'].shape)
    result = fem_stress_recovery(**data)
    np.testing.assert_array_equal(result.element_valid, data['valid'])
    np.testing.assert_array_equal(result.point_valid, data['valid'])
    np.testing.assert_array_equal(result.traction_valid, data['valid'])
    for env in range(nenv):
        deformation = gradient[env].astype(np.float64)
        jacobian = np.linalg.det(deformation)
        volume = data['volume'] * jacobian * data['valid'][env]
        spatial = np.zeros((3, 3, 3))
        for cell in np.flatnonzero(data['valid'][env]):
            area_map = jacobian[cell] * np.linalg.inv(deformation[cell]).T
            spatial[cell] = np.linalg.solve(area_map.T, data['first_piola'][env, cell].astype(np.float64).T).T
        check(result.element_stress[env], spatial, dtype)
        recovered = np.zeros((7, 2, 3, 3))
        total = np.zeros((7, 2))
        for node in range(7):
            for slot, label in enumerate([4, 71]):
                patch = [cell for cell, tet in enumerate(TETS) if node in tet and MATERIAL[cell] == label]
                total[node, slot] = sum(volume[patch])
                if total[node, slot]:
                    recovered[node, slot] = np.average(spatial[patch], axis=0, weights=volume[patch])
        check(result.node_volume[env], total, dtype)
        check(result.node_stress[env], recovered, dtype)
        np.testing.assert_array_equal(result.node_valid[env], total > 0)
        for sample, cell in enumerate(data['owner']):
            patch = recovered[TETS[cell], int(MATERIAL[cell] == 71)]
            tensor = np.einsum('i,ijk->jk', data['weights'][sample], patch) if volume[cell] else np.zeros((3, 3))
            direction = data['normal'][env, sample].astype(np.float64)
            direction /= np.linalg.norm(direction)
            force = tensor @ direction
            check(result.point_stress[env, sample], tensor, dtype)
            check(result.traction[env, sample], force, dtype)
            check(result.normal_traction[env, sample], force @ direction, dtype)
            check(result.tangential_traction[env, sample], np.cross(direction, np.cross(force, direction)), dtype)


def test_rotation(dtype):
    data = inputs(dtype, 129)
    angle = np.linspace(-np.pi, np.pi, 129)
    rotation = np.tile(np.eye(3), (129, 1, 1))
    rotation[:, 0, 0] = rotation[:, 1, 1] = np.cos(angle)
    rotation[:, 1, 0] = np.sin(angle)
    rotation[:, 0, 1] = -np.sin(angle)
    principal = np.diag([2., -1., .5])
    data['gradient'][:] = rotation[:, None]
    data['first_piola'][:] = (rotation @ principal)[:, None]
    data['normal'][:] = (rotation @ np.array([1., -2., 2.]))[:, None]
    result = fem_stress_recovery(**data)
    check(result.point_stress, (rotation @ principal @ rotation.swapaxes(-1, -2))[:, None], dtype)
    check(result.traction, (rotation @ np.array([2., 2., 1.]))[:, None] / 3, dtype)
    check(result.normal_traction, 0, dtype)
    check(result.tangential_traction, (rotation @ np.array([2., 2., 1.]))[:, None] / 3, dtype)


def test_failed_cells(dtype):
    data = inputs(dtype, 3)
    data['valid'][0, 1] = False
    data['first_piola'][0, 1] = np.inf
    data['gradient'][0, 1] = np.nan
    data['gradient'][1, 0, 0, 0] = -1
    data['gradient'][1, 1, 2, 2] = 0
    data['first_piola'][1, 2] = np.nan
    with np.errstate(all='raise'):
        result = fem_stress_recovery(**data)
    expected = [[True, False, True], [False] * 3, [True] * 3]
    for mask in (result.element_valid, result.point_valid, result.traction_valid):
        np.testing.assert_array_equal(mask, expected)
    np.testing.assert_array_equal(result.node_stress[0, 0, 1], 2 * np.eye(3))
    np.testing.assert_array_equal(result.node_stress[2, 0, 1], 5 * np.eye(3))
    assert not result.node_valid[1].any() and not result.node_valid[:, 6].any()
    np.testing.assert_array_equal(result.node_stress[~result.node_valid], 0)
    np.testing.assert_array_equal(result.node_volume[~result.node_valid], 0)
    for field in (result.element_stress, result.point_stress, result.traction,
                  result.normal_traction, result.tangential_traction):
        np.testing.assert_array_equal(field[~result.point_valid], 0)


def test_unbound_and_degenerate_normal(dtype):
    data = inputs(dtype)
    data['owner'][0] = -1
    data['weights'][0] = np.nan
    data['normal'][0, 1] = 0
    data['normal'][0, 2] = np.inf
    result = fem_stress_recovery(**data)
    np.testing.assert_array_equal(result.point_valid, [[False, True, True]])
    np.testing.assert_array_equal(result.point_stress[0], np.array([0, 5.5, -3])[:, None, None] * np.eye(3))
    assert not result.traction_valid.any()
    for field in (result.traction, result.normal_traction, result.tangential_traction):
        np.testing.assert_array_equal(field, 0)


def test_repeated_owners_and_invalid_volume(dtype):
    data = inputs(dtype, 7)
    data['volume'][:] = [1, np.nan, 0]
    data['owner'] = np.array([2, 0, 1, 0])
    data['weights'] = np.eye(4, dtype=dtype)
    data['normal'] = np.broadcast_to(np.array([0, 0, -1], dtype=dtype), (7, 4, 3))
    data['valid'] = np.array([True, True, True])
    with np.errstate(all='raise'):
        result = fem_stress_recovery(**data)
    np.testing.assert_array_equal(result.element_valid, [[True, False, False]] * 7)
    np.testing.assert_array_equal(result.point_valid, [[False, True, False, True]] * 7)
    np.testing.assert_array_equal(result.normal_traction, [[0, 2, 0, 2]] * 7)
    np.testing.assert_array_equal(result.node_volume[:, :, 0], 0)


def test_empty_mesh(dtype):
    data = inputs(dtype)
    for name in ('tets', 'material', 'volume'):
        data[name] = data[name][:0]
    for name in ('gradient', 'first_piola', 'valid'):
        data[name] = data[name][:, :0]
    data['owner'][:] = -1
    result = fem_stress_recovery(**data)
    assert result.node_stress.shape == (1, 7, 0, 3, 3)
    assert not result.point_valid.any()
    np.testing.assert_array_equal(result.point_stress, 0)
