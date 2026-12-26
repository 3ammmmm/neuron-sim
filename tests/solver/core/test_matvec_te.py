"""Packed Tensor-engine J @ p against dense NumPy products and against the vector matvec, simulated and compiled.
"""

from collections import Counter
from contextlib import ExitStack
from math import prod
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.runtime import layout, loader
from neuron_sim.types import make_data_class
from tests.primitives.test_matvec import compare, fixture, samples
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing


def baseline(dofs, rows, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.primitives import matvec as _matvec
    from neuron_sim.runtime import conv as _conv

    cx = _conv.Context(group)
    matrix, direction = cx.temp(rows, dofs), cx.temp(dofs, 1)
    result = _matvec.emit_jv(cx, matrix, direction)
    shapes, ops, dest = tuple(cx.shapes), tuple(cx.ops), result.slot

    @nki.jit
    def kernel(jacobian, vector):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=jacobian)
        nisa.dma_copy(dst=slots[1], src=vector)
        _matvec.execute_ops(slots, ops)
        output = nl.ndarray(shapes[dest], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[dest])
        return output

    cx.instructions['DMA'] += 3
    return kernel, cx


def expected(matrix, vector):
    operands = tuple(operand.astype(np.float64) for operand in (matrix, vector))
    return (np.einsum('...ij,...jk->...ik', *operands),
            np.einsum('...ij,...jk->...ik', *(abs(operand) for operand in operands)))


@pytest.mark.simulator
@pytest.mark.parametrize('dofs,rows,group,width', [(6, 13, 4, 21), (27, 256, 1, 4), (48, 1, 1, 2)])
def test_products(dofs, rows, group, width):
    import nki

    from neuron_sim.solver.core import matvec_te as _matvec_te
    from tests.support import kernel_contract_checks as _testing

    assert _matvec_te.pack_width(dofs) == width
    packed = _matvec_te.build(fixture(dofs, rows), group)
    vector, _ = baseline(dofs, rows, group)
    args = samples(packed, dofs + rows)
    with _testing.simulator_only():
        first, second = (nki.simulate(kernel)(*args) for kernel in (packed.function, vector))
    value, scale = expected(*args)
    for reference in (value, np.einsum('...ij,...jk->...ik', *args), second):
        compare((first,), ((reference, scale),))


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 7, 129])
def test_padding(count):
    from neuron_sim.solver.core import matvec_te as _matvec_te
    from tests.support import kernel_contract_checks as _testing

    kernel = _matvec_te.build(fixture(6, 9))
    rng = np.random.default_rng(count)
    fields = {key: rng.standard_normal((count, *shape[-2:]), dtype=np.float32)
              for key, shape in zip(kernel.reads, kernel.shapes, strict=True)}
    fields['jv'] = np.zeros((count, 9, 1), np.float32)
    data = make_data_class(fields)(nenv=count, dtype=np.float32, **fields)
    padded, valid = layout.pad(data, 1)
    for key in kernel.reads:
        getattr(padded, key)[~valid] = 0
    with _testing.simulator_only():
        actual, perturbed = (kernel.simulate(batch).jv for batch in (data, padded))
    compare((actual,), (expected(data.efc_J, data.p),))
    np.testing.assert_array_equal(actual, perturbed[valid])


@pytest.mark.simulator
def test_resident_subviews():
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.core import matvec_te as _matvec_te
    from tests.support import kernel_contract_checks as _testing

    cx = _conv.Context(2)
    matrix, vector = cx.temp(5, 8), cx.temp(8, 2)
    result = _matvec_te.emit_jv(cx, matrix.rows(1, 3).cols(2, 6), vector.rows(1, 6).cols(1))
    assert cx.live == 4 * cx.G * sum(prod(tile.shape) for tile in (matrix, vector, result))
    cx.issue('scale', result, result, -1.)
    shapes, ops, dest = tuple(cx.shapes), tuple(cx.ops), result.slot

    @nki.jit
    def fused(jacobian, direction):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=jacobian)
        nisa.dma_copy(dst=slots[1], src=direction)
        _matvec_te.execute_ops(slots, ops)
        output = nl.ndarray(shapes[dest], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[dest])
        return output

    rng = np.random.default_rng(117)
    jacobian, direction = (rng.standard_normal(shape, dtype=np.float32) for shape in shapes[:2])
    value, scale = expected(jacobian[:, :, 1:4, 2:], direction[:, :, 1:7, 1:])
    with _testing.simulator_only():
        actual = nki.simulate(fused)(jacobian, direction)
    compare((actual,), ((-value, scale),))


@pytest.mark.simulator
def test_limits():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.core import matvec_te as _matvec_te
    from tests.support import kernel_contract_checks as _testing

    for dofs, rows in ((129, 1), (1, 513)):
        with pytest.raises(ValueError, match='nv|nefc'):
            _matvec_te.build(fixture(dofs, rows))
    with pytest.raises(_conv.CapacityError, match=r'nv=27, nefc_max=256, G=4: .*212984'):
        _matvec_te.build(fixture(27, 256), 4)
    assert _testing.check_capacity('_matvec_te', 'humanoid', 4) == 4 * _testing.check_capacity(
        '_matvec_te', 'humanoid', 1)
    cx = _conv.Context(1)
    matrix, vector = cx.temp(0, 6), cx.temp(6, 1)
    assert _matvec_te.emit_jv(cx, matrix, vector).shape == (0, 1) and not cx.ops


@pytest.mark.simulator
@pytest.mark.parametrize('dofs,rows', [(0, 7), (0, 0), (6, 0)])
def test_empty(dofs, rows):
    from neuron_sim.solver.core import matvec_te as _matvec_te
    from tests.support import kernel_contract_checks as _testing

    model = fixture(1, rows)
    model.nv = dofs
    kernel = _matvec_te.build(model)
    fields = {'efc_J': np.empty((7, rows, dofs), np.float32), 'p': np.zeros((7, dofs, 1), np.float32),
              'jv': np.full((7, rows, 1), 1., np.float32)}
    data = make_data_class(fields)(nenv=7, dtype=np.float32, **fields)
    with _testing.simulator_only(launch=rows > 0):  # no rows: jv is empty, nothing to launch (Kernel.idle)
        actual = kernel.simulate(data)
    np.testing.assert_array_equal(actual.jv, np.zeros_like(data.jv))


def trace(function, args):
    import nki
    import nki.isa as nisa

    from tests.support import kernel_contract_checks as _testing

    counts = Counter()

    def observe(operation, original):
        def call(*, dst, **kwargs):
            sizes = tuple(prod(kwargs[name].shape) for name in ('stationary', 'moving', 'data', 'data1', 'data2',
                                                               'on_true_tile', 'src')
                          if name in kwargs)
            counts[operation, sizes, prod(dst.shape)] += 1
            return original(dst=dst, **kwargs)
        return call

    with ExitStack() as stack, _testing.simulator_only():
        for name in ('nc_matmul', 'tensor_tensor', 'tensor_reduce', 'affine_select', 'tensor_copy', 'dma_copy'):
            stack.enter_context(patch.object(nisa, name, observe(name, getattr(nisa, name))))
        output = nki.simulate(function)(*args)
    return output, counts


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('stress', [False, True], ids=['humanoid', '256-rows'])
def test_measure_humanoid(stress, tmp_path, capsys):
    from neuron_sim.solver.core import matvec_te as _matvec_te

    model = fixture(27, 256) if stress else loader.put_model(testing.model('humanoid'))
    packed = _matvec_te.build(model)
    args = samples(packed, 118)
    rows, dofs = args[0].shape[-2:]
    vector, vector_cx = baseline(dofs, rows, 1)
    compiler = compiled_support.fresh()
    reference = expected(*args)
    with capsys.disabled():
        for name, function, counts, _peak in (('vector', vector, vector_cx.instructions, vector_cx.peak),
                                             ('packed', packed.function, packed.instructions, packed.sbuf_peak)):
            actual, measured = trace(function, args)
            assert sum(measured.values()) == sum(counts.values())
            compare((actual,), (reference,))
            folder = tmp_path / name
            neff, compiled = compiler.compile_trn2(function, *args, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            compare((compiled,), (reference,))
