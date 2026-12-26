"""The batched Newton solve with dense inertia tiles and with the Hessian on the matrix engine."""

from functools import partial
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout_constraint, loader
from neuron_sim.solver.core.solver_common.static import cone_rows
from neuron_sim.solver.newton.solve_newton.static import BINDING
from tests.solver.core.test_dense_mass import column_runs
from tests.solver.newton.test_hessian_matrix_engine import matrix_applies
from tests.solver.newton.test_solve_newton import _case
from tests.solver.newton.test_solve_newton_early_exit import limited, record
from tests.support import fixtures as testing

BLOCK = 128
SWITCHES = ({'dense_inertia': True}, {'matrix_engine_hessian': True})


@pytest.fixture(scope='module')
def training():
    """The humanoid at the training point: a fixed number of Newton rounds."""
    return loader.put_model(_case('humanoid', 'training').mjm_e)


def op_names(ops):
    """Every op name of a stream, loop bodies included."""
    for item in ops:
        yield item[0]
        if item[0] in ('newton', 'island_loop', 'search'):
            yield from op_names(item[2])


def matrix_ops(ops):
    from neuron_sim.solver.newton import hessian_matrix_engine as _te

    return [name for name in op_names(ops) if name in _te.OPS]


def sparse_mass_product(model):
    """Vector instructions of the CSR product M @ v: one per diagonal, four per off-diagonal entry."""
    return sum(1 + 4 * (int(count) - 1) for count in model.M_rownnz)


@pytest.mark.simulator
@pytest.mark.parametrize('switch', SWITCHES, ids=lambda switch: next(iter(switch)))
@pytest.mark.parametrize('name', ['humanoid', 'constraints'])
@pytest.mark.parametrize('point', ['training', 'validation'])
def test_segment(name, point, switch, monkeypatch):
    """The solve with each switch agrees with MuJoCo at the kernel level."""
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton
    from tests.support.mujoco_reference import adapters
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import runner

    case = _case(name, point)
    original = solve_newton.build
    built = []

    def build(m, G=1, **options):
        kernel = original(m, G, **options, **switch)
        built.append(kernel)
        return kernel

    monkeypatch.setattr(solve_newton, 'build', build)
    got, blocked = runner.execute(adapters.EngineAdapter(), case, np.float32, device='sim')
    results = runner.compare(case, got, metrics.Tolerances.load(), 'kernel', 'float32', blocked)
    assert results and all(row.ok for row in results), [row.line() for row in results if not row.ok]
    assert built, 'the solve did not use the patched build'
    model = loader.put_model(case.mjm_e)
    expected = 'matrix_engine_hessian' in switch and matrix_applies(model)
    for kernel in built:
        assert kernel.dense_inertia is True
        assert kernel.matrix_engine_hessian is expected
    if point == 'training':
        np.testing.assert_array_equal(got['solver_niter'], model.opt.iterations)


@pytest.mark.simulator
def test_engine_tally(training):
    """Dense inertia saves Vector work every round; the matrix Hessian adds exactly its Tensor work."""
    pytest.importorskip('nki')
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton

    model = training
    assert matrix_applies(model)
    rounds = int(model.opt.iterations)
    group, nv = 1, model.nv
    blocks = -(-layout_constraint.make_constraint_layout(model).nefc_max // BLOCK)
    plain = solve_newton.build(model).instructions
    dense = solve_newton.build(model, dense_inertia=True).instructions
    matrix = solve_newton.build(model, matrix_engine_hessian=True).instructions
    per_round = sparse_mass_product(model) - 2 + column_runs(model)
    assert plain['Vector'] - dense['Vector'] >= rounds * per_round
    assert dense['Tensor'] == plain['Tensor']
    hessian = group * (blocks + BLOCK * blocks + nv)
    assert matrix['Tensor'] - plain['Tensor'] == group * blocks * nv + (1 + rounds) * hessian


@pytest.mark.simulator
def test_default_stream_unchanged(training, monkeypatch):
    """With both switches off the stream is the default one and has no matrix-engine op."""
    pytest.importorskip('nki')
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton

    streams = record(monkeypatch, solve_newton)
    plain = solve_newton._build(training, 1, None)
    explicit = solve_newton._build(training, 1, None, emitter=partial(
        solve_newton.emit, dense_inertia=False, matrix_engine_hessian=False))
    assert len(streams) == 2
    assert streams[0] == streams[1]
    assert not matrix_ops(streams[0])
    assert plain.instructions == explicit.instructions
    assert (plain.reads, plain.writes, plain.shapes) == (explicit.reads, explicit.writes, explicit.shapes)


@pytest.mark.simulator
def test_matrix_stream(training, monkeypatch):
    """The matrix build emits one Jacobian transpose and one Hessian op per Hessian."""
    pytest.importorskip('nki')
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton

    streams = record(monkeypatch, solve_newton)
    solve_newton._build(training, 1, None, emitter=partial(solve_newton.emit, matrix_engine_hessian=True))
    stream, = streams
    names = matrix_ops(stream)
    assert names.count('te_jacobian_t') == 1
    assert names.count('te_hessian') == 2
    loop, = (item for item in stream if item[0] == 'newton')
    assert matrix_ops(loop[2]) == ['te_hessian']


@pytest.mark.simulator
def test_cache_keys(training):
    """The default key is unchanged; each switch has its own key, and the matrix switch implies dense inertia."""
    pytest.importorskip('nki')
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton

    def missing():
        raise AssertionError('no kernel is cached under this key')

    name = solve_newton.__name__
    plain = solve_newton.build(training)
    dense = solve_newton.build(training, dense_inertia=True)
    matrix = solve_newton.build(training, matrix_engine_hessian=True)
    assert training.cache((name, 1, None), missing) is plain
    assert training.cache((name, 1, None, True, False), missing) is dense
    assert training.cache((name, 1, None, True, True), missing) is matrix
    assert solve_newton.build(training, dense_inertia=True, matrix_engine_hessian=True) is matrix
    assert (plain.dense_inertia, plain.matrix_engine_hessian) == (False, False)
    assert (dense.dense_inertia, dense.matrix_engine_hessian) == (True, False)
    assert (matrix.dense_inertia, matrix.matrix_engine_hessian) == (True, True)


@pytest.mark.simulator
def test_elliptic_keeps_vector_hessian(monkeypatch):
    """With elliptic cones the matrix switch keeps the Hessian on the Vector engine and still uses dense inertia."""
    pytest.importorskip('nki')
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton

    mjm = testing.model('humanoid')
    mjm.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    model = loader.put_model(mjm)
    assert cone_rows(model).slots.size
    streams = record(monkeypatch, solve_newton)
    kernel = solve_newton.build(model, matrix_engine_hessian=True)
    assert kernel.matrix_engine_hessian is False
    assert kernel.dense_inertia is True
    stream, = streams
    assert not matrix_ops(stream)


@pytest.mark.simulator
@pytest.mark.parametrize('keyword', ['dense_inertia', 'matrix_engine_hessian'])
@pytest.mark.parametrize('value', [1, None, 'yes', np.bool_(True)], ids=['int', 'none', 'str', 'numpy_bool'])
def test_switch_must_be_boolean(keyword, value):
    pytest.importorskip('nki')
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton

    model, _ = limited()
    with pytest.raises(TypeError, match=f'{keyword} takes a boolean'):
        solve_newton.build(model, **{keyword: value})


@pytest.mark.compiled
def test_compiles(training, record_property):
    """The training solve with the matrix Hessian compiles for trn2 and fits SBUF."""
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton

    kernel = solve_newton.build(training, matrix_engine_hessian=True)
    assert kernel.matrix_engine_hessian is True
    report = kernel.compile()
    record_property('compiled_opcodes', str(dict(sorted(report['compiled_opcodes'].items()))))
    record_property('sbuf_allocated', kernel.sbuf_allocated)
    assert Path(report['neff']).stat().st_size > 0
    assert 0 < kernel.sbuf_allocated <= _conv.CAPACITY


def humanoid(cone, rounds=5):
    """The humanoid with ``cone`` friction cones and a fixed number of Newton rounds."""
    mjm = testing.model('humanoid')
    if cone == 'elliptic':
        mjm.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    mjm.opt.iterations, mjm.opt.ls_iterations, mjm.opt.tolerance = rounds, 4, 0
    return mjm


def head(stream):
    """The ops of a launch before its Newton loop."""
    return list(stream[:next(index for index, item in enumerate(stream) if item[0] == 'newton')])


@pytest.mark.simulator
@pytest.mark.parametrize('switch', SWITCHES, ids=lambda switch: next(iter(switch)))
@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
def test_chunks_rebuild_prepared_tiles(cone, switch, monkeypatch):
    """Later launches rebuild the prepared tiles from M and efc_J: they take as many inputs as without a switch."""
    pytest.importorskip('nki')
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton

    model = loader.put_model(humanoid(cone))
    assert bool(cone_rows(model).slots.size) is (cone == 'elliptic')
    streams = record(monkeypatch, solve_newton)
    plain = solve_newton.build(model, chunk_size=2)
    count = len(streams)
    kernel = solve_newton.build(model, chunk_size=2, **switch)
    assert len(kernel.launches) == len(plain.launches) == 3
    for (leaf, _), (base, _) in zip(kernel.launches, plain.launches, strict=True):
        assert len(leaf.reads) == len(base.reads) <= solve_newton._LEAF_ARGUMENTS
    assert all(not head(stream) for stream in streams[1:count])
    first, *later = streams[count:]
    assert len(later) == 2
    for stream in later:
        prepare = head(stream)
        assert prepare and list(first[:len(prepare)]) == prepare
    expected = int('matrix_engine_hessian' in switch and cone == 'pyramidal')
    for stream in (first, *later):
        assert matrix_ops(stream).count('te_jacobian_t') == expected


@pytest.mark.simulator
def test_launch_argument_limit(monkeypatch):
    """A launch that needs more inputs than a leaf takes is refused when it is built."""
    pytest.importorskip('nki')
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton

    model, _ = limited()
    monkeypatch.setattr(solve_newton, '_LEAF_ARGUMENTS', 3)
    with pytest.raises(NotImplementedError, match='at most 3 inputs'):
        solve_newton.build(model, chunk_size=1)


@pytest.mark.simulator
def test_identity_counted(training):
    """The matrix build adds the nc_transpose identity to its SBUF bound; the other builds do not."""
    pytest.importorskip('nki')
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton import hessian_matrix_engine as _te
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton

    plain = solve_newton.build(training)
    dense = solve_newton.build(training, dense_inertia=True)
    matrix = solve_newton.build(training, matrix_engine_hessian=True)
    assert plain.sbuf_peak == plain.live_peak
    assert dense.sbuf_peak == dense.live_peak
    assert matrix.sbuf_peak == matrix.live_peak + _te.IDENTITY_BYTES <= _conv.CAPACITY


@pytest.mark.simulator
@pytest.mark.parametrize('switch', SWITCHES, ids=lambda switch: next(iter(switch)))
@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
def test_chunked_matches_whole(cone, switch):
    """A solve split into launches of two rounds gives the same outputs as the whole solve, with each switch."""
    from neuron_sim.solver.newton.solve_newton import kernel as solve_newton

    mjm = humanoid(cone)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, testing.staged(mjm, testing.states(mjm, 4), 'mj_forward'), model, np.float32)
    whole = solve_newton.build(model, **switch).simulate(data)
    split = solve_newton.build(model, chunk_size=2, **switch).simulate(data)
    for name in BINDING.writes:
        np.testing.assert_array_equal(getattr(whole, name), getattr(split, name))
