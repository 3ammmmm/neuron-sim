"""The Newton Hessian on the matrix engine, measured and checked on trainium.

Three groups of tests:

- Cost model. Small kernels time one instruction kind each: chains of Vector multiplies over 1 to 3,456
  elements per partition, ``nc_transpose`` of a strided ``(128, 74)`` slice, and ``nc_matmul`` with
  ``K = 74, M = 27, N = 27`` (the humanoid's constraint rows and dofs). Each chain runs at two lengths and
  the difference of the median launch times gives the time of one instruction. The Vector times give the
  fixed and per-element cost of a Vector instruction (``c_fixed_ns``, ``c_elem_ns``); ``matmul_us`` and
  ``transpose_us`` are one matrix-engine call each. A separate kernel of 128 such matmuls checks the fp32
  precision of the matrix engine against float64. Times are recorded, never asserted beyond being finite
  and positive.
- The Hessian on the chip. ``solve_newton_iter.build(model, hessian_only=True, matrix_engine_hessian=True)``
  runs on 128 humanoid and boxstack environments; the upper triangle must be exactly zero and the lower
  triangle within the fp32 product bound of the float64 Hessian.
- The ``solve_newton`` segment at the validation point with ``dense_inertia`` or ``matrix_engine_hessian``
  passed to its build, checked against MuJoCo exactly as the plain segment is.
"""

import json
from statistics import median

import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.newton.solve_newton import reference as numpy_ref
from tests.chip.solver import test_solve_newton as plain_segment
from tests.chip.solver.test_solve_newton_iter import _upload
from tests.primitives.test_matvec import compare as compare_products
from tests.primitives.test_prim_recip import program
from tests.solver.newton.test_solve_newton_iter import hessian
from tests.support import segment_chip_measure as chip_measure
from tests.support.chip_probe import Probe, empty_launch, inline
from tests.support.solver.newton_iter_inputs import pack

pytestmark = pytest.mark.chip

ROWS = 128
ELEMENTS = (1, 27, 74, 729, 1998, 3456)
CHAIN = (64, 1088)
LAUNCHES = 200
CONSTRAINT_ROWS = 74
DOFS = 27
SLICES = 4
SEGMENT = 'solve_newton'
MODELS = ('humanoid', 'boxstack')
SWITCHES = ('dense_inertia', 'matrix_engine_hessian')


def matrix_program(name, data_shape, result_shape, body, *, tensor, copies=1):
    """A probe kernel: load one input tile, zero the result tile, run ``body(source, result)``, store result.

    ``body`` issues ``tensor`` matrix-engine calls and ``copies`` Vector copies out of PSUM; the counts go
    into the emitted tallies the probe reports next to the compiled ones.
    """
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv

    context = _conv.Context(1)
    source = context.temp(*data_shape[2:])
    result = context.temp(*result_shape)
    context.instructions['Tensor'] += tensor
    context.instructions['Vector'] += 1 + copies
    context.instructions['DMA'] += 2
    shapes = tuple(context.shapes)
    rows, cols = result_shape

    @nki.jit
    def kernel(data):
        tiles = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=tiles[source.slot], src=data)
        nisa.memset(dst=tiles[result.slot][:, :, 0:rows, 0:cols], value=0., engine=nisa.vector_engine)
        body(tiles[source.slot], tiles[result.slot])
        out = nl.ndarray(shapes[result.slot], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=tiles[result.slot])
        return (out,)

    return inline(name, context, kernel, np.empty(data_shape, np.float32))


def vector_chain(count, elements):
    """``count`` dependent Vector multiplies of ``elements`` values per partition, by exactly one.

    Input row 0 holds the values, row 1 holds ones; the output equals row 0 bit for bit.
    """
    def emit(context, source):
        result = context.temp(1, elements)
        context.issue('copy', result, source.rows(0, 1))
        for _ in range(count):
            context.issue('mul', result, result, source.rows(1, 1))
        return result

    emit.__name__ = f'vector_chain_{count}x{elements}'
    function, context = program(emit, (ROWS, 1, 2, elements))
    return inline(emit.__name__, context, function, np.empty((ROWS, 1, 2, elements), np.float32))


def vector_inputs(elements):
    data = np.ones((ROWS, 1, 2, elements), np.float32)
    data[:, :, 0] = np.random.default_rng(elements).uniform(.5, 2., (ROWS, 1, elements))
    return data


def transpose_chain(count):
    """``count`` transposes of the strided slice ``J[:, 0, 0:74, d]`` (dof ``d = i mod 27``) into PSUM.

    Call ``i`` writes PSUM slice ``i mod 4``; the four slices are copied out once at the end.
    """
    import nki.isa as nisa
    import nki.language as nl

    def body(source, result):
        transposed = nl.ndarray((CONSTRAINT_ROWS, SLICES, ROWS), nl.float32, buffer=nl.psum)
        for index in range(count):
            nisa.nc_transpose(dst=transposed[:, index % SLICES, :],
                              data=source[:, 0, 0:CONSTRAINT_ROWS, index % DOFS])
        nisa.tensor_copy(dst=result[:CONSTRAINT_ROWS, 0, 0:SLICES, :], src=transposed[:, :, :],
                         engine=nisa.vector_engine)

    return matrix_program(f'transpose_chain_{count}', (ROWS, 1, CONSTRAINT_ROWS, DOFS), (SLICES, ROWS), body,
                          tensor=count)


def transpose_expected(data, count):
    """The output of ``transpose_chain(count)``: slice ``j`` holds the last transpose written to it."""
    expected = np.zeros((ROWS, 1, SLICES, ROWS), np.float32)
    for index in range(count - SLICES, count):
        expected[:CONSTRAINT_ROWS, 0, index % SLICES, :] = data[:, 0, :, index % DOFS].T
    return expected


def per_bank():
    from neuron_sim.solver.newton import hessian_matrix_engine

    return hessian_matrix_engine.per_bank(DOFS)


def matmul_chain(count):
    """``count`` matmuls ``A_e^T B_e`` (``e = i mod 128``), each loading its own stationary operand.

    ``A_e`` is ``data[:74, 0, e, :]`` and ``B_e`` is ``data[:74, 0, 128 + e, :]``, constraint rows on
    partitions. Call ``i`` writes slice ``i mod k`` of one PSUM bank (``k`` results of ``27 x 27`` fit a
    bank); the bank is copied out once at the end.
    """
    import nki.isa as nisa
    import nki.language as nl

    k = per_bank()

    def body(source, result):
        bank = nl.ndarray((DOFS, k, DOFS), nl.float32, buffer=nl.psum)
        for index in range(count):
            env = index % ROWS
            nisa.nc_matmul(dst=bank[:, index % k, :], stationary=source[:CONSTRAINT_ROWS, 0, env, :],
                           moving=source[:CONSTRAINT_ROWS, 0, ROWS + env, :], accumulate=False)
        nisa.tensor_copy(dst=result[:DOFS, 0, 0:k, :], src=bank[:, :, :], engine=nisa.vector_engine)

    return matrix_program(f'matmul_chain_{count}', (ROWS, 1, 2 * ROWS, DOFS), (k, DOFS), body, tensor=count)


def matmul_block():
    """128 matmuls ``A_e^T B_e``, one per ``e``, copied out bank by bank as the Hessian lowering does."""
    import nki.isa as nisa
    import nki.language as nl

    k = per_bank()

    def body(source, result):
        for first in range(0, ROWS, k):
            count = min(k, ROWS - first)
            bank = nl.ndarray((DOFS, k, DOFS), nl.float32, buffer=nl.psum)
            for index in range(count):
                env = first + index
                nisa.nc_matmul(dst=bank[:, index, :], stationary=source[:CONSTRAINT_ROWS, 0, env, :],
                               moving=source[:CONSTRAINT_ROWS, 0, ROWS + env, :], accumulate=False)
            nisa.tensor_copy(dst=result[:DOFS, 0, first:first + count, :], src=bank[:, :count, :],
                             engine=nisa.vector_engine)

    return matrix_program('matmul_block', (ROWS, 1, 2 * ROWS, DOFS), (ROWS, DOFS), body, tensor=ROWS,
                          copies=-(-ROWS // k))


def matmul_inputs():
    return np.random.default_rng(74).uniform(-1., 1., (ROWS, 1, 2 * ROWS, DOFS)).astype(np.float32)


def matmul_ratio(got, data, envs):
    """Worst ratio of ``|got - A^T B|`` to the fp32 bound ``(K + 1) 2^-24 |A|^T |B|`` over ``envs``.

    ``got[:27, 0, s, :]`` holds the product of environment ``envs[s]``; the rest of ``got`` must be zero.
    """
    stationary = data[:CONSTRAINT_ROWS, 0, :ROWS].astype(np.float64)[:, envs]
    moving = data[:CONSTRAINT_ROWS, 0, ROWS:].astype(np.float64)[:, envs]
    exact = np.einsum('kem,ken->men', stationary, moving)
    bound = (CONSTRAINT_ROWS + 1) * 2.**-24 * np.einsum('kem,ken->men', abs(stationary), abs(moving))
    product = got[:DOFS, 0, :len(envs)].astype(np.float64)
    assert np.isfinite(product).all() and (bound > 0).all()
    rest = got.copy()
    rest[:DOFS, 0, :len(envs)] = 0.
    np.testing.assert_array_equal(rest, 0.)
    return float(np.max(abs(product - exact) / bound))


def chain_time(build, inputs, check, engine):
    """Microseconds of one chained instruction: the median launch difference between the two CHAIN lengths.

    Each length is compiled, checked once by ``check(count, outputs)`` and launched LAUNCHES times; the
    compiled program must hold at least ``count`` instructions on ``engine``.
    """
    medians = []
    for count in CHAIN:
        probe = Probe(build(count))
        assert probe.stats['instructions'][engine] >= count, probe.stats['instructions']
        check(count, probe.run(*inputs))
        medians.append(median(value for _ in range(LAUNCHES) for value in probe.launch()))
    return (medians[1] - medians[0]) / (CHAIN[1] - CHAIN[0])


def positive(value):
    return bool(np.isfinite(value) and value > 0)


def test_vector_cost(record_property):
    """Fixed and per-element cost of one Vector instruction from chains over six free sizes."""
    floor = empty_launch()
    record_property('empty_launch_us', floor)
    per_instruction = {}
    for elements in ELEMENTS:
        data = vector_inputs(elements)

        def check(count, outputs, data=data):
            got, = outputs
            np.testing.assert_array_equal(got.view(np.uint32), data[:, :, :1].view(np.uint32))

        def build(count, elements=elements):
            return vector_chain(count, elements)

        per_instruction[elements] = 1e3 * chain_time(build, (data,), check, 'Vector')
    record_property('vector_ns', json.dumps(per_instruction))
    slope, intercept = np.polyfit(np.array(ELEMENTS, np.float64), np.array(list(per_instruction.values())), 1)
    record_property('c_fixed_ns', float(intercept))
    record_property('c_elem_ns', float(slope))
    assert all(positive(value) for value in per_instruction.values()), per_instruction
    assert positive(intercept) and positive(slope), (intercept, slope)


def test_transpose_cost(record_property):
    """One ``nc_transpose`` of a strided ``(128, 74)`` slice; the moved values are bit-exact."""
    data = np.random.default_rng(27).uniform(-1., 1., (ROWS, 1, CONSTRAINT_ROWS, DOFS)).astype(np.float32)

    def check(count, outputs):
        got, = outputs
        np.testing.assert_array_equal(got.view(np.uint32), transpose_expected(data, count).view(np.uint32))

    transpose_us = chain_time(transpose_chain, (data,), check, 'Tensor')
    record_property('transpose_us', transpose_us)
    assert positive(transpose_us), transpose_us


def test_matmul_cost(record_property):
    """One fp32 ``nc_matmul`` with ``K = 74, M = 27, N = 27`` and its own stationary operand."""
    data = matmul_inputs()
    k = per_bank()

    def check(count, outputs):
        got, = outputs
        envs = [max(index for index in range(count) if index % k == slot) % ROWS for slot in range(k)]
        assert matmul_ratio(got, data, envs) <= 1.

    matmul_us = chain_time(matmul_chain, (data,), check, 'Tensor')
    record_property('matmul_us', matmul_us)
    assert positive(matmul_us), matmul_us


def test_matmul_precision(record_property):
    """128 fp32 matmuls on seeded inputs stay within ``(K + 1) 2^-24 |A|^T |B|`` of float64."""
    data = matmul_inputs()
    got, = Probe(matmul_block()).run(data)
    worst = matmul_ratio(got, data, list(range(ROWS)))
    record_property('matmul_fp32_worst_ratio', worst)
    assert worst <= 1., worst


def problem(name, variant='training'):
    """Model and data of the ``solve_newton`` reference case of ``name`` at ``variant``, 128 environments."""
    with chip_measure.harness_path():
        case = chip_measure.runner.build_case(chip_measure.segments.get(SEGMENT), name,
                                              chip_measure.mjref.model_files(name)[0],
                                              variant=variant, nenv=ROWS, seed=0)
    model = loader.put_model(case.mjm_e).cast(np.float32)
    return model, loader.put_data(case.mjm_e, case.inputs, model, np.float32)


def launch_hessian(model, data, ctx, **options):
    """Run the ``hessian_only`` Newton build on the chip; return the kernel, ``H`` and the median launch in us.

    Inputs are uploaded as ``tests/chip/solver/test_solve_newton.py::parts`` does.
    """
    from neuron_sim.runtime import device as _device
    from neuron_sim.solver.newton import solve_newton_iter as _solve_newton_iter

    kernel = _solve_newton_iter.build(model, hessian_only=True, **options)
    state = _upload(kernel, pack(data, ctx))
    state.fields['H'] = ((model.nv, model.nv), np.dtype(np.float32))
    state.tensors['H'] = [None]
    launches = []
    for _ in range(LAUNCHES + 1):
        _device._launch(model, state, kernel, launches)
    assert all(event['executed'] == 'chip' and event['nenv'] == ROWS for event in launches)
    return kernel, _device.read_field(state, 'H'), median(event['seconds'] for event in launches[1:]) * 1e6


@pytest.mark.parametrize('name', MODELS)
def test_hessian(name, record_property):
    """The matrix-engine Hessian has a zero upper triangle and a lower triangle within the product bound."""
    model, data = problem(name)
    ctx = numpy_ref.init(model, data)
    expected, scale = hessian(model, data, ctx)
    lower = [(np.tril(expected), np.tril(scale))]
    plain, vector, vector_us = launch_hessian(model, data, ctx)
    kernel, matrix, matrix_us = launch_hessian(model, data, ctx, matrix_engine_hessian=True)
    assert kernel.matrix_engine_hessian is True and kernel.dense_inertia is True
    assert plain.matrix_engine_hessian is False and plain.dense_inertia is False
    for result in (vector, matrix):
        assert result.shape == expected.shape and np.isfinite(result).all()
        np.testing.assert_array_equal(np.triu(result, 1), 0.)
    record_property('vector_hessian_error', compare_products([vector], lower))
    record_property('matrix_hessian_error', compare_products([matrix], lower))
    record_property('vector_hessian_us', vector_us)
    record_property('matrix_hessian_us', matrix_us)
    record_property('vector_hessian_emitted', json.dumps(dict(plain.instructions)))
    record_property('matrix_hessian_emitted', json.dumps(dict(kernel.instructions)))


@pytest.mark.parametrize('switch', SWITCHES)
def test_validation(switch, monkeypatch, record_property):
    """The ``solve_newton`` segment with one switch passes every check of the plain segment's validation test."""
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton

    original = solve_newton.build
    built = []

    def build(m, G=1, **options):
        kernel = original(m, G, **{**options, switch: True})
        built.append(kernel)
        return kernel

    monkeypatch.setattr(solve_newton, 'build', build)
    plain_segment.test_validation()
    assert built, 'the solve_newton build was not reached'
    assert all(kernel.dense_inertia is True for kernel in built)
    if switch == 'matrix_engine_hessian':
        assert all(kernel.matrix_engine_hessian is True for kernel in built)
    record_property(f'{switch}_builds', len(built))
