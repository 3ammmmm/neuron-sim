"""Jacobian, transposed Jacobian and sparse mass products, simulated and compiled, against dense NumPy products.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.runtime import layout, layout_constraint, loader
from neuron_sim.types import make_data_class
from tests.support import compiled
from tests.support import fixtures as testing


def fixture(dofs, rows):
    columns = [[row - 1, row] if row > 0 else [row] for row in range(dofs)]
    lengths = np.array([len(entry) for entry in columns])
    stored = {('constraint', 'layout'): SimpleNamespace(nefc_max=rows)}

    def cache(key, factory):
        if key not in stored:
            stored[key] = factory()
        return stored[key]

    return SimpleNamespace(nv=dofs, M_rowadr=np.cumsum(lengths) - lengths, M_rownnz=lengths,
                           M_colind=np.concatenate(columns), cache=cache)


def samples(kernel, seed):
    rng = np.random.default_rng(seed)
    return tuple(rng.normal(size=shape).astype(dtype) if dtype == np.float32
                 else rng.integers(0, 2, shape, dtype=dtype)
                 for shape, dtype in zip(kernel.shapes, kernel.dtypes, strict=True))


def reference(model, inputs, dtype=np.float64):
    jacobian, vector, force, diagonal, active, mass = [value.astype(dtype) for value in inputs]
    dense = np.zeros((*jacobian.shape[:2], model.nv, model.nv), dtype=dtype)
    for row, (start, length) in enumerate(zip(model.M_rowadr, model.M_rownnz, strict=True)):
        columns = model.M_colind[start:start + length]
        dense[..., row, columns] = dense[..., columns, row] = mass[..., start:start + length, 0]
    transposed = jacobian.swapaxes(-1, -2)
    pairs = [(jacobian, vector), (transposed, force), (transposed, force * diagonal * active), (dense, vector)]
    return [(np.einsum('...ij,...jk->...ik', matrix, rhs),
             np.einsum('...ij,...jk->...ik', abs(matrix), abs(rhs))) for matrix, rhs in pairs]


def compare(outputs, expected):
    table = json.loads((testing._TEST_ASSETS / 'tolerances.json').read_text())['segments']
    entry = testing._entry(table, 'solve_m', '*', 'solve_m_residual')
    worst = 0.
    for output, (value, scale) in zip(outputs, expected, strict=True):
        assert output.shape == value.shape and output.dtype == np.float32
        difference = abs(output.astype(np.float64) - value)
        relative = difference.max(axis=-2) / (abs(value).max(axis=-2) + entry['floor'])
        error = max(relative.max(), np.max(difference / (scale + entry['floor'])))
        assert error <= entry['kernel']
        worst = max(worst, error)
    return worst


@pytest.mark.simulator
@pytest.mark.parametrize('dofs,rows,group', [(1, 1, 1), (1, 11, 4), (5, 1, 1), (6, 13, 2), (27, 256, 1)])
def test_products(dofs, rows, group):
    import nki

    from neuron_sim.primitives import matvec as _matvec
    from tests.support import kernel_contract_checks as _testing

    model = fixture(dofs, rows)
    direct = _matvec.build(model, group, cache_transpose=False)
    cached = _matvec.build(model, group, cache_transpose=True)
    inputs = samples(direct, 100 + rows)
    expected = reference(model, inputs)
    with _testing.simulator_only():
        first = nki.simulate(direct.function)(*inputs)
        second = nki.simulate(cached.function)(*inputs)
    compare(first, expected)
    compare(second, expected)
    compare(first, reference(model, inputs, np.float32))
    np.testing.assert_array_equal(first[1], second[1])


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 7, 129])
def test_padding(count):
    from neuron_sim.primitives import matvec as _matvec
    from tests.support import kernel_contract_checks as _testing

    model = fixture(4, 9)
    kernel = _matvec.build(model)
    batches = [samples(kernel, 21 + index) for index in range((count + 127) // 128)]
    inputs = tuple(np.concatenate(values)[:count] for values in zip(*batches, strict=True))
    expected = reference(model, inputs)
    fields = dict(zip(kernel.reads, inputs, strict=True))
    fields.update({name: np.zeros_like(value, dtype=np.float32)
                   for name, (value, _) in zip(kernel.writes, expected, strict=True)})
    data = make_data_class(fields)(nenv=count, dtype=np.float32, **fields)
    padded, valid = layout.pad(data, 1)
    for name in kernel.reads:
        getattr(padded, name)[~valid] = 0
    with _testing.simulator_only():
        result = kernel.simulate(data)
        changed = kernel.simulate(padded)
    compare(tuple(getattr(result, name) for name in kernel.writes), expected)
    for name in kernel.writes:
        np.testing.assert_array_equal(getattr(result, name), getattr(changed, name)[valid])


@pytest.mark.simulator
@pytest.mark.parametrize('operation', ['jv', 'jtf', 'mp'])
def test_inline(operation):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.primitives import matvec as _matvec
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    model = fixture(4, 7)
    inputs = samples(_matvec.build(model), 181)
    expected = reference(model, inputs)
    source, rhs, index = {'jv': (0, 1, 0), 'jtf': (0, 2, 1), 'mp': (5, 1, 3)}[operation]
    matrix, vector = inputs[source], inputs[rhs]
    cx = _conv.Context(1)
    left, right = (cx.temp(*value.shape[-2:]) for value in (matrix, vector))
    result = (_matvec.emit_mp(cx, model, left, right) if operation == 'mp' else
              getattr(_matvec, 'emit_' + operation)(cx, left, right))
    assert cx.live == sum(4 * np.prod(tile.shape) for tile in (left, right, result))
    shapes, ops, dest = tuple(cx.shapes), tuple(cx.ops), result.slot

    @nki.jit
    def minimal(matrix_arg, vector_arg):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=matrix_arg)
        nisa.dma_copy(dst=slots[1], src=vector_arg)
        _matvec.execute_ops(slots, ops)
        output = nl.ndarray(shapes[dest], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[dest])
        return output

    with _testing.simulator_only():
        actual = nki.simulate(minimal)(matrix, vector)
    compare((actual,), (expected[index],))


@pytest.mark.simulator
@pytest.mark.parametrize('dofs,rows,working', [(1, 1, 148), (6, 13, 2272), (27, 256, 62920)])
def test_capacity(dofs, rows, working):
    from neuron_sim.primitives import matvec as _matvec
    from neuron_sim.runtime import conv as _conv

    model = fixture(dofs, rows)
    assert layout_constraint.sbuf_bytes(model) == working
    assert layout_constraint.sbuf_bytes(model, 4) == 4 * working
    if 4 * working > _conv.CAPACITY:
        with pytest.raises(_conv.CapacityError, match=r'nv=27, nefc_max=256.*W=251680.*max_contact_points'):
            _matvec.build(model, 4)
    else:
        assert _matvec.build(model, 4).sbuf_peak == 4 * _matvec.build(model).sbuf_peak


@pytest.mark.simulator
def test_auto_select():
    from neuron_sim.primitives import matvec as _matvec
    from neuron_sim.runtime import conv as _conv

    model = fixture(27, 800)
    direct = _matvec.build(model, cache_transpose=False)
    assert _matvec.build(model).instructions == direct.instructions
    with pytest.raises(_conv.CapacityError, match='max_contact_points'):
        _matvec.build(model, cache_transpose=True)


@pytest.mark.simulator
def test_no_constraints():
    import nki

    from neuron_sim.primitives import matvec as _matvec
    from tests.support import kernel_contract_checks as _testing

    model = fixture(4, 0)
    kernel = _matvec.build(model)
    vector, mass = samples(kernel, 37)
    zeros = np.zeros((128, 1, 0, 1), np.float32)
    expected = reference(model, (np.zeros((128, 1, 0, 4)), vector, zeros, zeros, zeros, mass))
    with _testing.simulator_only():
        actual = nki.simulate(kernel.function)(vector, mass)
    assert kernel.output_names == ('jtf', 'weighted_jtf', 'mp')
    compare(actual, expected[1:])


@pytest.mark.simulator
@pytest.mark.compiled
def test_public_build():
    from tests.support import kernel_contract_checks as _testing

    narrow = _testing.check_capacity('_matvec', 'humanoid', 1)
    assert _testing.check_capacity('_matvec', 'humanoid', 4) == 4 * narrow
    assert _testing.check_compiles('_matvec', 'humanoid') > 0


@pytest.mark.compiled
@pytest.mark.parametrize('cached,rows', [(False, 74), (True, 74), (True, 256)])
def test_compiled(cached, rows, tmp_path):
    from neuron_sim.primitives import matvec as _matvec

    model = loader.put_model(testing.model('humanoid')) if rows == 74 else fixture(27, rows)
    kernel = _matvec.build(model, cache_transpose=cached)
    inputs = samples(kernel, 543)
    compiler = compiled.fresh()
    neff, outputs = compiler.compile_trn2(kernel.function, *inputs, artifacts_dir=str(tmp_path),
                                          simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    compare(outputs, reference(model, inputs))
