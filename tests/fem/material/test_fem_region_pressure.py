"""Closed forms and independent signed-volume checks for regional pressure, then the same frames in both NKI execution modes."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.fem.material.fem_region_pressure.reference import assemble
from tests.support import compiled


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _mesh(dtype):
    reference = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -3], [-2, 0, 0]], dtype)
    tets = np.array([[0, 1, 2, 3], [0, 1, 2, 4], [0, 2, 3, 5]])
    return reference, tets, np.array([0, 0, 2]), np.array([6, 8, 3], dtype)


def _check(actual, expected, terms=None):
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    scale = np.abs(expected) if terms is None else terms
    bound = 16 * np.finfo(actual.dtype).eps * (scale + 1)
    error = np.abs(actual.astype(np.float64) - expected) / bound
    assert np.max(error, initial=0) <= 1


@pytest.mark.parametrize('scale', [0.5, 1.5, 2])
def test_uniform_dilation(dtype, scale):
    reference, tets, region, bulk = _mesh(dtype)
    result = assemble(reference, tets[:1], reference[None] * scale, region[:1], bulk[:1])
    strain = scale**3 - 1
    _check(result.volume_ratio, [[scale**3]])
    _check(result.reference_volume, [[1 / 6]])
    _check(result.strain, [[strain]])
    _check(result.pressure, [[-6 * strain]])
    _check(result.energy, [[strain**2 / 2]])
    force = -strain * scale**2 * np.vstack((-np.ones(3), np.eye(3)))
    _check(result.element_force, force[None, None])
    _check(result.nodal_force, np.vstack((force, np.zeros((2, 3))))[None])


def test_unequal_volume_cancellation(dtype):
    reference, tets, region, bulk = _mesh(dtype)
    current = reference[None].copy()
    current[0, 3, 2] = 1.75
    current[0, 4, 2] = -2.25
    result = assemble(reference, tets[:2], current, region[:2], bulk)
    np.testing.assert_array_equal(result.volume_ratio, [[1.75, 0.75]])
    _check(result.reference_volume, [[2 / 3, 0, 0]])
    for field in result[2:]:
        np.testing.assert_array_equal(field, 0)


def test_region_isolation_and_shared_nodes(dtype):
    reference, tets, region, bulk = _mesh(dtype)
    current = reference[None] * 1.25
    current[0, 4, 2] = -1.5
    result = assemble(reference, tets, current, region, bulk)
    current[0, 5, 0] = -4
    changed = assemble(reference, tets, current, region, bulk)
    assert changed.energy[0, 2] != result.energy[0, 2]
    for before, after in zip(result[:-1], changed[:-1], strict=True):
        np.testing.assert_array_equal(before[:, :2], after[:, :2])
    for output in (result, changed):
        local = output.element_force[0, :, 0].astype(np.float64)
        _check(output.nodal_force[0, 0], local.sum(axis=0), np.abs(local).sum(axis=0))


def test_local_order_and_reference_shear(dtype):
    reference, tets, region, bulk = _mesh(dtype)
    current = reference[None] * 1.25
    current[0, 3] = [0.25, -0.5, 0.75]
    original = assemble(reference, tets, current, region, bulk)
    sheared = reference @ np.array([[1, 1, 2], [0, 1, -1], [0, 0, 1]], dtype) + 3
    order = [2, 0, 3, 1]
    changed = assemble(sheared, tets[:, order], current, region, bulk)
    for before, after in zip(original[:5], changed[:5], strict=True):
        np.testing.assert_array_equal(after, before)
    _check(changed.element_force, original.element_force[:, :, order])
    _check(changed.nodal_force, original.nodal_force)


@pytest.mark.parametrize('transform', [
    np.eye(3), [[0, -1, 0], [0, 0, 1], [-1, 0, 0]], [[1, 2, 0], [0, 1, 0], [0, 0, 1]],
], ids=['translation', 'rotation', 'shear'])
def test_volume_preserving(dtype, transform):
    reference, tets, region, bulk = _mesh(dtype)
    current = reference[None] @ np.array(transform, dtype) + 4
    result = assemble(reference, tets, current, region, bulk)
    np.testing.assert_array_equal(result.volume_ratio, 1)
    for field in result[2:]:
        np.testing.assert_array_equal(field, 0)


def _independent(tets, current, region, bulk, valid):
    ratio = np.zeros(valid.shape)
    volume = np.zeros((len(current), len(bulk)))
    change = np.zeros_like(volume)
    gradients = np.zeros((*valid.shape, 4, 3))
    for batch, index in zip(*np.nonzero(valid), strict=True):
        nodes = tets[index]
        deformed = np.column_stack((np.ones(4), current[batch, nodes]))
        initial = (1, -3, -2)[index] / 6
        signed = np.linalg.det(deformed) * np.sign(initial) / 6
        ratio[batch, index] = signed / abs(initial)
        volume[batch, region[index]] += abs(initial)
        change[batch, region[index]] += signed - abs(initial)
        gradients[batch, index] = signed * np.linalg.inv(deformed).T[:, 1:]
    strain = np.divide(change, volume, out=np.zeros_like(change), where=volume != 0)
    pressure = -bulk * strain
    energy = volume * bulk * strain**2 / 2
    local = gradients * pressure[:, region, None, None]
    nodal = np.zeros(current.shape)
    terms = np.zeros_like(nodal)
    for index, nodes in enumerate(tets):
        nodal[:, nodes] += local[:, index]
        terms[:, nodes] += np.abs(local[:, index])
    return (ratio, volume, strain, pressure, energy, local, nodal), terms


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_independent_reduction(dtype, nenv):
    reference, tets, region, bulk = _mesh(dtype)
    rng = np.random.default_rng(19019)
    current = reference + rng.uniform(-0.125, 0.125, (nenv, *reference.shape)).astype(dtype)
    valid = rng.random((nenv, len(tets))) > 0.25
    valid[-1] = True
    args = reference, tets, current, region, bulk, valid
    result = assemble(*args)
    expected, terms = _independent(tets, current, region, bulk, valid)
    for actual, target in zip(result, expected, strict=True):
        assert actual.dtype == dtype
        _check(actual, target, terms if actual is result.nodal_force else None)
    np.testing.assert_array_equal(result.element_force[~valid], 0)
    np.testing.assert_array_equal(result.volume_ratio[~valid], 0)
    for field in result[1:5]:
        np.testing.assert_array_equal(field[expected[1] == 0], 0)


@pytest.mark.parametrize('height', [0, -1, 1.5])
def test_energy_gradient(height):
    """Volume is affine in one coordinate, so the centered energy difference is exact in real arithmetic."""
    reference, tets, region, bulk = _mesh(np.float64)
    current = reference[None].copy()
    current[0, 3] = [0.25, -0.125, height]
    current[0, 4, 2] = -2.25
    current[0, 1, 1] = 0.25
    result = assemble(reference, tets, current, region, bulk)
    assert result.volume_ratio[0, 0] == height
    step = 0.125
    for index in np.ndindex(current.shape):
        delta = np.zeros_like(current)
        delta[index] = step
        plus = assemble(reference, tets, current + delta, region, bulk).energy.sum()
        minus = assemble(reference, tets, current - delta, region, bulk).energy.sum()
        _check(result.nodal_force[index], (minus - plus) / (2 * step), (abs(plus) + abs(minus)) / (2 * step))


def test_masked_degenerate_and_nonfinite_state(dtype):
    reference, tets, region, bulk = _mesh(dtype)
    tets[1, 3] = 0
    current = np.repeat(reference[None] * 2, 2, axis=0)
    current[0, 5] = np.nan
    current[1] = np.inf
    with np.errstate(all='raise'):
        result = assemble(reference, tets, current, region, bulk, [[True, False, False], [False] * 3])
    _check(result.reference_volume[0], [1 / 6, 0, 0])
    assert result.pressure[0, 0] == -42
    for field in result:
        assert np.all(np.isfinite(field))
        np.testing.assert_array_equal(field[1], 0)
    with pytest.raises(ValueError, match='reference volume'):
        assemble(reference, tets, current, region, bulk)


def test_empty_mesh(dtype):
    reference, tets, region, bulk = _mesh(dtype)
    result = assemble(reference, tets[:0], reference[None], region[:0], bulk)
    assert result.element_force.shape == (1, 0, 4, 3)
    assert result.pressure.shape == (1, 3)
    for field in result:
        np.testing.assert_array_equal(field, 0)


def test_disabled_material(dtype):
    reference, tets, region, bulk = _mesh(dtype)
    result = assemble(reference, tets, reference[None] * 2, region, bulk * 0, [True, False, True])
    _check(result.strain, [[7, 0, 7]])
    for field in result[3:]:
        np.testing.assert_array_equal(field, 0)


REFERENCE = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -3], [-2, 0, 0]], np.float32)
TETS = np.array([[0, 1, 2, 3], [0, 2, 3, 5], [0, 1, 2, 4]], np.int32)
REGION = np.array([0, 2, 0], np.int32)
CASES = [('rest', 1), ('compression', 7), ('dilation', 1), ('cancel', 7), ('flat', 1), ('inverted', 7),
         ('soft', 7), ('masked', 7), ('empty', 1), ('shear', 7), ('random', 129), ('isolate', 129)]


@pytest.fixture(scope='module')
def program():
    from neuron_sim.fem.material.fem_region_pressure import kernel as fem

    return fem.build(REFERENCE, TETS, REGION, 3)


def _frame(case, count):
    current = np.tile(REFERENCE, (count, 1, 1))
    valid = np.ones((count, len(TETS)), bool)
    bulk = np.array([6, 8, 3], np.float32)
    if case == 'compression':
        current *= np.linspace(.5, .875, count, dtype=np.float32)[:, None, None]
    elif case == 'dilation':
        current *= 1.5
    elif case == 'cancel':
        current[:, 3, 2] = 1.75
        current[:, 4, 2] = -2.25
    elif case in ('flat', 'inverted'):
        current[:, 3] = [.25, -.5, 0 if case == 'flat' else -1]
    elif case == 'soft':
        current *= 1.25
        bulk[:] = [0, 2, 9]
    elif case == 'masked':
        valid[:, 2] = False
        current[:, 4] = np.nan
        current[:, 3, 2] = .5
    elif case == 'empty':
        valid[:] = False
        current[:] = np.nan
    elif case == 'shear':
        current[:, :, 0] += .25 * current[:, :, 2]
        current += [2, 1, -4]
    elif case == 'random':
        rng = np.random.default_rng(119)
        current += rng.uniform(-.2, .2, current.shape).astype(np.float32)
        valid[:] = rng.random(valid.shape) > .3
        valid[-1] = True
    elif case == 'isolate':
        current[:, 5, 0] -= np.arange(count, dtype=np.float32) / 128
        current[:, 4, 2] = -1.5
        bulk[:] = [3.25, 1, 5.5]
    return current, bulk, valid


def _compare(outputs, expected, valid):
    from neuron_sim.fem.material.fem_region_pressure import kernel as fem

    terms = np.zeros_like(expected.nodal_force, dtype=np.float64)
    for index, nodes in enumerate(TETS):
        terms[:, nodes] += abs(expected.element_force[:, index].astype(np.float64))
    errors = {}
    for name, actual, target in zip(fem.BINDING.writes, outputs, expected, strict=True):
        assert actual.shape == target.shape and actual.dtype == np.float32
        target = target.astype(np.float64)
        scale = terms if name == 'nodal_force' else abs(target)
        error = abs(actual - target) / (16 * np.finfo(np.float32).eps * (scale + 1))
        errors[name] = error.max().item()
        assert errors[name] <= 1, (name, errors[name])
    np.testing.assert_array_equal(outputs.volume_ratio[~valid].view(np.uint32), 0)
    np.testing.assert_array_equal(outputs.element_force[~valid].view(np.uint32), 0)
    for field in outputs[1:5]:
        np.testing.assert_array_equal(field[expected.reference_volume == 0], 0)
    np.testing.assert_array_equal(outputs.element_force[expected.pressure[:, REGION] == 0], 0)


@pytest.mark.simulator
@pytest.mark.parametrize('case,count', CASES)
def test_level1(program, case, count):
    current, bulk, valid = _frame(case, count)
    expected = assemble(REFERENCE, TETS, current, REGION, bulk, valid)
    _compare(program.run(current, bulk, valid), expected, valid)


@pytest.mark.compiled
@pytest.mark.parametrize('case,count', CASES)
def test_level2(program, case, count, tmp_path, monkeypatch):
    from neuron_sim.fem.material.fem_region_pressure import kernel as fem

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = compiled.namespace()['compile_trn2']
    current, bulk, valid = _frame(case, count)
    data = SimpleNamespace(nenv=count, current=current, bulk=np.broadcast_to(bulk, (count, len(bulk))), valid=valid)
    expected = assemble(REFERENCE, TETS, current, REGION, bulk, valid)
    batches = []
    for index, args in enumerate(program.batches(data)):
        folder = tmp_path / str(index)
        folder.mkdir()
        neff, outputs = compiler(program.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        batches.append(outputs)
    result = fem.FemRegionPressure(*(np.concatenate(parts).reshape(-1, *target.shape[1:])[:count]
                                     for parts, target in zip(zip(*batches, strict=True), expected, strict=True)))
    _compare(result, expected, valid)


@pytest.mark.simulator
def test_level1_reject_cross_region(monkeypatch):
    from neuron_sim.fem.material.fem_region_pressure import kernel as fem

    scatter = fem.scatter_add_static

    def merged(cx, dst, indices, src):
        scatter(cx, dst, np.zeros_like(indices), src)

    monkeypatch.setattr(fem, 'scatter_add_static', merged)
    current, bulk, valid = _frame('isolate', 129)
    outputs = fem.assemble(REFERENCE, TETS, current, REGION, bulk, valid)
    expected = assemble(REFERENCE, TETS, current, REGION, bulk, valid)
    with pytest.raises(AssertionError, match='reference_volume'):
        _compare(outputs, expected, valid)


@pytest.mark.simulator
def test_level1_degenerate_reference_and_broadcast():
    from neuron_sim.fem.material.fem_region_pressure import kernel as fem

    tets = TETS.copy()
    tets[2, 3] = 0
    current, _, _ = _frame('inverted', 7)
    bulk = np.array([2, 3, 4, 5], np.float32)
    program = fem.build(REFERENCE, tets, REGION, len(bulk), G=2)
    with pytest.raises(ValueError, match='zero active'):
        program.run(current, bulk)
    valid = np.array([True, True, False])
    expected = assemble(REFERENCE, tets, current, REGION, bulk, valid)
    for actual, target in zip(program.run(current, bulk, valid), expected, strict=True):
        np.testing.assert_array_equal(actual, target, strict=True)


@pytest.mark.simulator
def test_level1_empty_mesh():
    from neuron_sim.fem.material.fem_region_pressure import kernel as fem

    current, bulk, _ = _frame('rest', 1)
    args = REFERENCE, TETS[:0], current, REGION[:0], bulk
    for actual, target in zip(fem.assemble(*args), assemble(*args), strict=True):
        np.testing.assert_array_equal(actual, target, strict=True)
