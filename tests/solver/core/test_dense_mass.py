"""Dense inertia tiles and the dense inertia-vector product, simulated and as emitted ops."""

import numpy as np
import pytest

from neuron_sim.primitives.support.reference import full_m
from neuron_sim.runtime import loader
from tests.primitives.test_matvec import compare
from tests.support import fixtures as testing

MODELS = ('humanoid', 'boxstack', 'pendula')


def column_runs(model):
    """Contiguous column runs over every CSR row of M, counted from the CSR arrays."""
    total = 0
    for row in range(model.nv):
        base = int(model.M_rowadr[row])
        columns = np.asarray(model.M_colind[base:base + int(model.M_rownnz[row])])
        if columns.size:
            total += 1 + int(np.count_nonzero(np.diff(columns) != 1))
    return total


def problem(name, count=128):
    """A float32 model and count MuJoCo states after mj_forward, so M holds real inertia."""
    mjm = testing.model(name)
    model = loader.put_model(mjm).cast(np.float32)
    sources = testing.staged(mjm, testing.states(mjm, count), 'mj_forward')
    return model, loader.put_data(mjm, sources, model, np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
def test_inline(name):
    """M is copied into the dense tiles exactly; the dense product agrees with float64 and the sparse product."""
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.primitives import matvec as _matvec
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.core import dense_mass as _dense_mass
    from tests.support import kernel_contract_checks as _testing

    model, data = problem(name)
    nv, entries = model.nv, len(model.M_colind)
    cx = _conv.Context(1)
    mass, vector = cx.temp(entries, 1), cx.temp(nv, 1)
    tiles = _dense_mass.emit_dense_mass(cx, model, mass)
    dense = _dense_mass.emit_mass_product(cx, model, {'M': mass, **tiles}, vector)
    sparse = _dense_mass.emit_mass_product(cx, model, {'M': mass}, vector)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    sources = (mass.slot, vector.slot)
    outputs = (tiles[_dense_mass.FULL].slot, tiles[_dense_mass.LOWER].slot, dense.slot, sparse.slot)

    @nki.jit
    def minimal(mass_arg, vector_arg):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, arg in zip(sources, (mass_arg, vector_arg), strict=True):
            nisa.dma_copy(dst=slots[index], src=arg)
        _matvec.execute_ops(slots, ops)
        results = []
        for index in outputs:
            output = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=slots[index])
            results.append(output)
        return tuple(results)

    rng = np.random.default_rng(311)
    values = rng.normal(size=(data.nenv, 1, nv, 1)).astype(np.float32)
    weights = np.ascontiguousarray(data.M, dtype=np.float32).reshape(data.nenv, 1, entries, 1)
    with _testing.simulator_only():
        full, lower, product, csr = nki.simulate(minimal)(weights, values)
    expected = full_m(model, data)
    np.testing.assert_array_equal(np.asarray(full).reshape(expected.shape), expected)
    np.testing.assert_array_equal(np.asarray(lower).reshape(expected.shape), np.tril(expected))
    exact = expected.astype(np.float64)
    vector64 = values[:, 0].astype(np.float64)
    reference = np.einsum('eij,ejk->eik', exact, vector64).reshape(values.shape)
    scale = np.einsum('eij,ejk->eik', abs(exact), abs(vector64)).reshape(values.shape)
    compare((product, csr), ((reference, scale), (reference, scale)))
    compare((product,), ((np.asarray(csr).astype(np.float64), scale),))


@pytest.mark.simulator
@pytest.mark.parametrize('name', MODELS)
def test_dense_mass_tally(name):
    """Two fills, then per column run one row copy and one column copy of M and one row copy for the lower tile."""
    pytest.importorskip('nki')
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.core import dense_mass as _dense_mass

    model = loader.put_model(testing.model(name))
    runs = column_runs(model)
    cx = _conv.Context(1)
    mass = cx.temp(len(model.M_colind), 1)
    before = dict(cx.instructions)
    tiles = _dense_mass.emit_dense_mass(cx, model, mass)
    after = dict(cx.instructions)
    assert after['Vector'] - before['Vector'] == 2 + 3 * runs
    for engine in ('Tensor', 'Scalar', 'GpSimd', 'DMA'):
        assert after[engine] == before[engine], engine
    names = [op[0] for op in cx.ops]
    assert names.count('fill') == 2 and names.count('copy') == runs and names.count('mv_transpose') == 2 * runs
    assert set(tiles) == {_dense_mass.FULL, _dense_mass.LOWER}
    assert all(tile.shape == (model.nv, model.nv) for tile in tiles.values())


@pytest.mark.simulator
def test_lower_reads_factor_mass():
    """With factor_mass, the lower tile is read from it and the full tile still from M."""
    pytest.importorskip('nki')
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.core import dense_mass as _dense_mass

    model = loader.put_model(testing.model('humanoid'))
    cx = _conv.Context(1)
    mass, factor = (cx.temp(len(model.M_colind), 1) for _ in range(2))
    tiles = _dense_mass.emit_dense_mass(cx, model, mass, factor)
    full, lower = tiles[_dense_mass.FULL].slot, tiles[_dense_mass.LOWER].slot
    reads = {}
    for op, dest, left, _ in cx.ops:
        if op in ('copy', 'mv_transpose'):
            reads.setdefault(dest[0], set()).add(left[0])
    assert reads == {full: {mass.slot}, lower: {factor.slot}}


@pytest.mark.simulator
def test_mass_product_ops():
    """Without the full tile the product emits the sparse ops; with it, one row product and one row sum."""
    pytest.importorskip('nki')
    from neuron_sim.primitives import matvec as _matvec
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.core import dense_mass as _dense_mass

    model = loader.put_model(testing.model('humanoid'))
    contexts = []
    for emit in (lambda cx, mass, vector: _matvec.emit_mp(cx, model, mass, vector),
                 lambda cx, mass, vector: _dense_mass.emit_mass_product(cx, model, {'M': mass}, vector)):
        cx = _conv.Context(1)
        mass, vector = cx.temp(len(model.M_colind), 1), cx.temp(model.nv, 1)
        result = emit(cx, mass, vector)
        contexts.append((cx, result))
    (sparse, first), (routed, second) = contexts
    assert routed.ops == sparse.ops
    assert dict(routed.instructions) == dict(sparse.instructions)
    assert first == second

    cx = _conv.Context(1)
    mass, vector = cx.temp(len(model.M_colind), 1), cx.temp(model.nv, 1)
    fields = {'M': mass, **_dense_mass.emit_dense_mass(cx, model, mass)}
    start, before = len(cx.ops), dict(cx.instructions)
    product = _dense_mass.emit_mass_product(cx, model, fields, vector)
    after = dict(cx.instructions)
    assert [op[0] for op in cx.ops[start:]] == ['mv_rows', 'sum_cols']
    assert after['Vector'] - before['Vector'] == 2
    assert {engine: after[engine] - before[engine] for engine in after if engine != 'Vector'} == dict.fromkeys(
        ('Tensor', 'Scalar', 'GpSimd', 'DMA'), 0)
    assert product.shape == (model.nv, 1)
