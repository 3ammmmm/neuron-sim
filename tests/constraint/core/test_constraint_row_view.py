"""Independent scalar checks for source attribution and force projection.

Exercise the same source-wise row program in NKI and compiled trn2 simulation.
"""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.constraint.core.constraint_row_view.reference import constraint_row_view
from neuron_sim.constraint.core.constraint_row_view.reference import constraint_row_view as reference
from tests.support import compiled as compiled_support


def _reference_check(actual, expected, scale):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    if actual.dtype == np.float64:
        np.testing.assert_array_equal(actual, expected)
        return 0.0
    error = np.abs(actual.astype(np.float64) - expected)
    ratio = error / (16 * np.finfo(np.float32).eps * (scale + 1))
    assert ratio.max(initial=0) <= 1
    return ratio.max(initial=0)


def _compare(types, ids, lengths, force, jac, sources, capacity, mask=None):
    view = constraint_row_view(types, ids, lengths, force, jac, sources, capacity, efc_active=mask)
    nenv, _, nv = jac.shape
    pairs = np.asarray(sources)
    if pairs.ndim == 2:
        pairs = [pairs] * nenv
    shape = (nenv, len(pairs[0]))
    count = np.zeros(shape, np.int32)
    rows = np.full((*shape, capacity), -1, np.int32)
    values = np.zeros(rows.shape, force.dtype)
    terms = np.zeros((*rows.shape, nv), force.dtype)
    total = np.zeros((*shape, nv), force.dtype)
    magnitude = np.zeros(total.shape, np.float64)
    for env in range(nenv):
        for slot in range(lengths[env]):
            if mask is not None and not mask[env, slot]:
                continue
            for query, pair in enumerate(pairs[env]):
                if tuple(pair) != (types[env, slot], ids[env, slot]):
                    continue
                rank = count[env, query]
                count[env, query] += 1
                if rank < capacity:
                    rows[env, query, rank] = slot
                    values[env, query, rank] = force[env, slot]
                for dof in range(nv):
                    term = force[env, slot] * jac[env, slot, dof]
                    total[env, query, dof] += term
                    magnitude[env, query, dof] += abs(float(term))
                    if rank < capacity:
                        terms[env, query, rank, dof] = term
    for actual, expected in ((view.count, count), (view.overflow, count > capacity),
                             (view.row, rows), (view.efc_force, values)):
        np.testing.assert_array_equal(actual, expected, strict=True)
    _reference_check(view.contribution, terms, np.abs(terms.astype(np.float64)))
    _reference_check(view.qfrc_constraint, total, magnitude)
    return view


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('capacity', [0, 2, 3, 7])
def test_mixed_sources(dtype, capacity):
    types = np.array([[6, 0, 6, 6, 3, 6, 6]])
    ids = np.array([[2, 2, 5, 2, 2, 2, 2]])
    force = np.array([[2, 7, -1, 0, 9, -3, np.nan]], dtype)
    jac = np.array([[[3, -2], [1, 0], [2, 8], [5, 4], [-1, 1], [2, 3], [np.nan, np.nan]]], dtype)
    pairs = [(6, 2), (3, 2), (6, 5), (6, 2), (0, 2), (7, 2)]
    view = _compare(types, ids, [6], force, jac, pairs, capacity)
    np.testing.assert_array_equal(view.qfrc_constraint[0, 0], [0, -13])
    if capacity:
        view.efc_force[0, 0, 0] = 99
        assert view.efc_force[0, 3, 0] == force[0, 0] == 2


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [7, 129])
def test_dynamic_permuted_batch(dtype, nenv):
    rng = np.random.default_rng(75)
    shape = (nenv, 23)
    types = rng.choice([0, 1, 3, 7], shape)
    ids = rng.integers(0, 3, shape)
    lengths = rng.permutation(np.arange(nenv) % 24)
    lengths[:2] = [0, 23]
    mask = rng.random(shape) > 0.25
    force = rng.normal(size=shape).astype(dtype)
    jac = rng.normal(size=(*shape, 5)).astype(dtype)
    force[~mask] = np.nan
    jac[~mask] = np.inf
    pairs = np.stack([rng.permutation([(kind, obj) for kind in (0, 1, 3, 7) for obj in range(3)])
                      for _ in range(nenv)])
    _compare(types, ids, lengths, force, jac, pairs, 2, mask)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('width', 'nv'), [(0, 4), (5, 0)])
def test_reference_empty_axes(dtype, width, nv):
    ids = np.zeros((2, width), np.int32)
    force = np.ones(ids.shape, dtype)
    jac = np.ones((*ids.shape, nv), dtype)
    _compare(ids, ids, [width, 0], force, jac, [(0, 0)], 3)
    empty = constraint_row_view(ids, ids, [width, 0], force, jac, [], 3)
    assert empty.row.shape == (2, 0, 3)
    assert empty.qfrc_constraint.shape == (2, 0, nv)


@pytest.mark.parametrize(('lengths', 'capacity'), [([-1], 1), ([4], 2), ([1.5], 2), ([3], -1), ([3], True)])
def test_invalid_extent(lengths, capacity):
    ids = np.zeros((1, 3), np.int32)
    force = np.ones(ids.shape)
    with pytest.raises(ValueError):
        constraint_row_view(ids, ids, lengths, force, force[..., None], [(0, 0)], capacity)


@pytest.fixture(params=[pytest.param('nki', marks=pytest.mark.simulator),
                        pytest.param('trn2', marks=pytest.mark.compiled)])
def launch(request, tmp_path, monkeypatch):
    from neuron_sim.constraint.core.constraint_row_view import kernel
    from neuron_sim.runtime.conv import CAPACITY
    from tests.support.kernel_contract_checks import simulator_only

    if request.param == 'nki':
        def simulate(*args, **kwargs):
            with simulator_only():
                return kernel.constraint_row_view(*args, **kwargs)

        return simulate

    tools = compiled_support.namespace()
    launches = []

    def compiled(program, *inputs):
        assert 0 < program.sbuf_peak <= CAPACITY
        folder = tmp_path / str(len(launches))
        folder.mkdir()
        neff, outputs = tools['compile_trn2'](program.function, *inputs, artifacts_dir=str(folder),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        counts = tools['instruction_counts'](folder)
        assert counts
        launches.append(program)
        return outputs

    monkeypatch.setattr(kernel.RowKernel, 'simulate_batch', compiled)

    def run(*args, **kwargs):
        before = len(launches)
        actual = kernel.constraint_row_view(*args, **kwargs)
        assert len(launches) - before == (len(args[0]) + 127) // 128
        if 'program' in kwargs:
            assert launches[-1] is kwargs['program']
        return actual

    return run


def _kernel_check(launch, types, ids, lengths, force, jac, sources, capacity, mask=None, **kwargs):
    args = types, ids, lengths, force, jac, sources
    expected = reference(*args, capacity, efc_active=mask)
    full = reference(*args, types.shape[1], efc_active=mask)
    magnitude = np.abs(full.contribution.astype(np.float64)).sum(axis=2)
    actual = launch(*args, capacity, efc_active=mask, **kwargs)
    assert actual._fields == expected._fields
    for name in ('row', 'count', 'overflow', 'efc_force'):
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name), strict=True, err_msg=name)
    for name in ('contribution', 'qfrc_constraint'):
        value, target = getattr(actual, name), getattr(expected, name)
        assert value.shape == target.shape and value.dtype == target.dtype == np.float32
        finite = np.isfinite(target)
        np.testing.assert_array_equal(value[~finite], target[~finite])
        scale = magnitude if name == 'qfrc_constraint' else np.abs(target.astype(np.float64))
        error = np.abs(value[finite].astype(np.float64) - target[finite])
        ratio = error / (16 * np.finfo(np.float32).eps * (scale[finite] + 1))
        assert ratio.max(initial=0) <= 1
    np.testing.assert_array_equal(actual.contribution[expected.row == -1], 0)
    return actual


@pytest.mark.parametrize('capacity', [0, 2, 5])
def test_mixed(launch, capacity):
    types = np.array([[6, 0, 6, 6, 6, 6, 6]])
    ids = np.array([[2, 2, 5, 2, 2, 2, 2]])
    force = np.array([[2, 7, -1, 0, np.nan, -3, np.inf]], np.float32)
    jac = np.array([[[3, -2], [1, 0], [2, 8], [5, 4], [np.inf, np.nan], [2, 3], [np.nan, 0]]], np.float32)
    mask = np.array([[True, True, True, True, False, True, True]])
    pairs = [(6, 2), (6, 5), (0, 2), (6, 2), (7, 2)]
    view = _kernel_check(launch, types, ids, [6], force, jac, pairs, capacity, mask)
    np.testing.assert_array_equal(view.qfrc_constraint[0, 0], [0, -13])


@pytest.mark.parametrize('nenv', [7, 129])
def test_permuted(launch, nenv):
    rng = np.random.default_rng(175)
    shape = nenv, 9
    pairs = np.array([(0, 2), (6, 2), (6, 2**24), (6, 2**24 + 1)], np.int32)
    types, ids = np.moveaxis(pairs[rng.integers(len(pairs), size=shape)], -1, 0)
    sources = np.stack([rng.permutation(pairs) for _ in range(nenv)])
    lengths = rng.integers(0, 10, nenv)
    lengths[[0, -1]] = [0, 9]
    mask = rng.random(shape) > 0.2
    force = rng.normal(size=shape).astype(np.float32)
    jac = rng.normal(size=(*shape, 5)).astype(np.float32)
    invalid = ~mask | (np.arange(9) >= lengths[:, None])
    force[invalid], jac[invalid] = np.nan, np.inf
    _kernel_check(launch, types, ids, lengths, force, jac, sources, 2, mask)


@pytest.mark.simulator
def test_reuse(launch):
    from neuron_sim.constraint.core.constraint_row_view import kernel

    program = kernel.build(width=4, nv=3, queries=2, capacity=1)
    types = np.array([[1, 2, 1, 1]])
    ids = np.array([[8, 8, 5, 8]])
    force = np.array([[2, -3, 4, 9]], np.float32)
    jac = np.arange(12, dtype=np.float32).reshape(1, 4, 3)
    for sources in ([(1, 8), (2, 8)], [(1, 5), (1, 8)]):
        _kernel_check(launch, types, ids, [4], force, jac, sources, 1, program=program)


@pytest.mark.simulator
@pytest.mark.parametrize('extent', [0, 2, 4])
def test_poisoned_padding(launch, monkeypatch, extent):
    from neuron_sim.constraint.core.constraint_row_view import kernel

    batches = kernel.RowKernel.batches

    def poison(program, data):
        for args in batches(program, data):
            for field in args:
                field[1:] = np.nan if field.dtype == np.float32 else 1
            yield args

    monkeypatch.setattr(kernel.RowKernel, 'batches', poison)
    high = 2**31 - 1
    types = np.array([[3, 3, 3, 3]])
    ids = np.array([[high, high - 1, -1, high]])
    force = np.array([[1, -2, np.nan, 7]], np.float32)
    jac = np.arange(12, dtype=np.float32).reshape(1, 4, 3)
    jac[0, 2] = np.inf
    _kernel_check(launch, types, ids, [extent], force, jac, [(3, high), (3, high - 1)], 1)


@pytest.mark.parametrize(('width', 'nv', 'sources'), [(0, 3, [(0, 0)]), (3, 0, [(0, 0)]), (3, 2, [])])
def test_kernel_empty_axes(launch, width, nv, sources):
    ids = np.zeros((2, width), np.int32)
    force = np.ones(ids.shape, np.float32)
    jac = np.ones((*ids.shape, nv), np.float32)
    _kernel_check(launch, ids, ids, [width, 0], force, jac, sources, 2)
