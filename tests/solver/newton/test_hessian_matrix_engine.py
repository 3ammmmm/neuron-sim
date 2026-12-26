"""The Newton Hessian J^T D J on the matrix engine: where it applies, its emitted ops, and its values."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout_constraint, loader
from neuron_sim.solver.core.solver_common.static import cone_rows
from neuron_sim.solver.newton.solve_newton import reference as solve_newton
from neuron_sim.types import make_data_class
from tests.primitives.test_matvec import compare as compare_products
from tests.solver.core.test_dense_mass import column_runs
from tests.solver.newton.test_solve_newton_iter import hessian
from tests.solver.newton.test_solve_newton_iter import problem as problem  # noqa: F401
from tests.support import fixtures as testing

BLOCK = 128
BANK_FLOATS = 512


def rows_of(model):
    return layout_constraint.make_constraint_layout(model).nefc_max


def matrix_applies(model):
    """Constraint rows, no elliptic cones and at most 128 dofs."""
    return rows_of(model) > 0 and not cone_rows(model).slots.size and model.nv <= BLOCK


def per_bank(nv):
    """fp32 results of nv values that fit one PSUM bank, at most one per partition."""
    return min(BLOCK, BANK_FLOATS // nv)


def ceil(value, divisor):
    return -(-value // divisor)


def hessian_inputs(model, data, state, selection=None):
    """Inputs of a Hessian-only build, optionally re-ordered or repeated by environment."""
    inputs = dict(M=data.M, efc_J=data.efc_J, efc_D=data.efc_D, active=state.active, h=state.h)
    if selection is not None:
        inputs = {key: value[selection] for key, value in inputs.items()}
    count = len(inputs['M'])
    inputs['H'] = np.zeros((count, model.nv, model.nv), np.float32)
    return make_data_class(inputs)(nenv=count, dtype=np.float32, **inputs)


def chain(count):
    """count hinge joints in one chain, each limited, with no contacts."""
    links = ''.join('<body pos="0 0 -.1"><joint type="hinge" axis="0 1 0" limited="true" range="-1 1"/>'
                    '<geom size=".02" contype="0" conaffinity="0"/>' for _ in range(count))
    return mujoco.MjModel.from_xml_string(f'<mujoco><worldbody>{links}{"</body>" * count}</worldbody></mujoco>')


def elliptic(name):
    mjm = testing.model(name)
    mjm.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    return loader.put_model(mjm)


@pytest.mark.simulator
def test_reason():
    """Each model that cannot use the matrix engine says why."""
    pytest.importorskip('nki')
    from neuron_sim.solver.newton import hessian_matrix_engine as _te

    humanoid = loader.put_model(testing.model('humanoid'))
    assert _te.reason(humanoid) is None and _te.applies(humanoid)
    cones = elliptic('humanoid')
    assert cone_rows(cones).slots.size
    assert _te.reason(cones) == 'the model has elliptic cones' and not _te.applies(cones)
    free = loader.put_model(mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><freejoint/><geom size=".1" contype="0" conaffinity="0"/></body>'
        '</worldbody></mujoco>'))
    assert rows_of(free) == 0
    assert _te.reason(free) == 'the model has no constraint rows' and not _te.applies(free)
    long = loader.put_model(chain(129))
    assert long.nv == 129 and rows_of(long) > 0
    assert _te.reason(long) == 'nv=129 is above 128' and not _te.applies(long)


@pytest.mark.simulator
@pytest.mark.parametrize('name', ['humanoid', 'boxstack', 'pendula'])
def test_psum_tiles(name):
    """Every PSUM tile fits one bank and at most 128 partitions."""
    pytest.importorskip('nki')
    from neuron_sim.solver.newton import hessian_matrix_engine as _te

    model = loader.put_model(testing.model(name))
    tiles = _te.psum_tiles(model)
    k = per_bank(model.nv)
    assert tiles == ((min(rows_of(model), BLOCK), BLOCK), (model.nv, k * model.nv), (BLOCK, k * model.nv))
    for partitions, floats in tiles:
        assert 0 <= partitions <= BLOCK and 0 < floats <= _te.PSUM_BANK_FLOATS


@pytest.mark.simulator
def test_matrix_lower_triangle(problem):  # noqa: F811
    """The matrix build gives a lower triangle with zero upper entries within the product bound."""
    from neuron_sim.solver.newton import solve_newton_iter as kernel
    from tests.support import kernel_contract_checks as _testing

    _, _, model, data, ctx = problem
    state = solve_newton.iteration(model, data, ctx)
    expected, scale = hessian(model, data, state)
    built = kernel.build(model, hessian_only=True, matrix_engine_hessian=True)
    assert built.dense_inertia is True
    assert built.matrix_engine_hessian is matrix_applies(model)
    with _testing.simulator_only():
        result = built.simulate(hessian_inputs(model, data, state))
    np.testing.assert_array_equal(np.triu(result.H, 1), 0.)
    compare_products([result.H], [(np.tril(expected), np.tril(scale))])


@pytest.mark.simulator
def test_dense_inertia_hessian_unchanged(problem):  # noqa: F811
    """Starting the Hessian from the dense lower inertia gives the same bytes as the CSR copies."""
    from neuron_sim.solver.newton import solve_newton_iter as kernel
    from tests.support import kernel_contract_checks as _testing

    _, _, model, data, ctx = problem
    state = solve_newton.iteration(model, data, ctx)
    packed = hessian_inputs(model, data, state)
    plain = kernel.build(model, hessian_only=True)
    dense = kernel.build(model, hessian_only=True, dense_inertia=True)
    assert dense.dense_inertia is True and dense.matrix_engine_hessian is False
    assert plain.dense_inertia is False and plain.matrix_engine_hessian is False
    with _testing.simulator_only():
        want = plain.simulate(packed).H
        got = dense.simulate(packed).H
    assert got.dtype == want.dtype and got.tobytes() == want.tobytes()


@pytest.mark.simulator
@pytest.mark.parametrize('problem', [('humanoid', 0)], indirect=True)
def test_lanes_match_one_lane(problem):  # noqa: F811
    """Two and three environments per partition give each environment the bytes of one per partition."""
    from neuron_sim.solver.newton import solve_newton_iter as kernel
    from tests.support import kernel_contract_checks as _testing

    _, _, model, data, ctx = problem
    state = solve_newton.iteration(model, data, ctx)
    selection = np.random.default_rng(5).permutation(384) % data.nenv
    packed = hessian_inputs(model, data, state, selection)
    results = {}
    with _testing.simulator_only():
        for group in (1, 2, 3):
            built = kernel.build(model, group, hessian_only=True, matrix_engine_hessian=True)
            assert built.matrix_engine_hessian is True
            results[group] = built.simulate(packed).H
    for group in (2, 3):
        assert results[group].tobytes() == results[1].tobytes(), group


@pytest.mark.simulator
@pytest.mark.parametrize('name', ['humanoid', 'boxstack'])
@pytest.mark.parametrize('group', [1, 2])
def test_emitted_tally(name, group):
    """emit_prepare and each Hessian add the instructions the layout implies, and one op of each kind."""
    pytest.importorskip('nki')
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton import hessian_matrix_engine as _te
    from neuron_sim.solver.newton import solve_newton_iter as iteration

    model = loader.put_model(testing.model(name))
    assert matrix_applies(model)
    rows, nv = rows_of(model), model.nv
    blocks, k = ceil(rows, BLOCK), per_bank(nv)
    cx = _conv.Context(group)
    fields = dict(M=cx.temp(len(model.M_colind), 1), efc_J=cx.temp(rows, nv), efc_D=cx.temp(rows, 1),
                  active=cx.temp(rows, 1, nl.int32))
    before = dict(cx.instructions)
    prepared = iteration.emit_prepare(cx, model, fields, matrix_engine_hessian=True)
    after = dict(cx.instructions)
    assert set(prepared) == {'mass_full', 'mass_lower', _te.JACOBIAN, _te.MASK}
    assert prepared[_te.JACOBIAN].shape == (blocks * BLOCK, nv) and prepared[_te.MASK].shape == (nv, nv)
    assert after['Tensor'] - before['Tensor'] == group * blocks * nv
    dense = 2 + 3 * column_runs(model)
    assert after['Vector'] - before['Vector'] == dense + group * blocks * nv + nv + 1
    transposes = [op for op in cx.ops if op[0] == 'te_jacobian_t']
    assert transposes == [('te_jacobian_t', prepared[_te.JACOBIAN].ref(), fields['efc_J'].ref(), (rows, nv))]

    solver = {**fields, **prepared}
    tensor = group * (blocks + BLOCK * blocks + nv)
    vector = 2 + group * (blocks + ceil(BLOCK, k) + ceil(nv, k)) + blocks + 2
    for count in (1, 2):
        start, before, live = len(cx.ops), dict(cx.instructions), cx.live
        matrix = iteration.emit_hessian(cx, model, solver)
        after = dict(cx.instructions)
        assert matrix.shape == (nv, nv)
        assert cx.live - live == 4 * group * nv * nv
        assert after['Tensor'] - before['Tensor'] == tensor
        assert after['Vector'] - before['Vector'] == vector
        assert [op[0] for op in cx.ops[start:]] == ['fill', 'copy_if', 'te_hessian', 'mul', 'add']
        assert cx.ops[start + 2][3] == (rows, nv)
        assert sum(op[0] == 'te_hessian' for op in cx.ops) == count
        cx.release(matrix)
    assert sum(op[0] == 'te_jacobian_t' for op in cx.ops) == 1


@pytest.mark.simulator
def test_capacity_message():
    """A build that does not fit names nv, nefc_max and G."""
    pytest.importorskip('nki')
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton import solve_newton_iter as kernel

    model = loader.put_model(testing.model('boxstack'))
    rows = rows_of(model)
    with pytest.raises(_conv.CapacityError) as error:
        kernel.build(model, 8, hessian_only=True, matrix_engine_hessian=True)
    message = str(error.value)
    assert f'nv={model.nv}' in message and f'nefc_max={rows}' in message and 'G=8' in message


@pytest.mark.simulator
@pytest.mark.parametrize('hessian_only', [True, False], ids=['hessian', 'iteration'])
def test_identity_counted(hessian_only):
    """A build with matrix-engine ops adds the nc_transpose identity to its SBUF bound; other builds do not."""
    pytest.importorskip('nki')
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton import hessian_matrix_engine as _te
    from neuron_sim.solver.newton import solve_newton_iter as kernel

    model = loader.put_model(testing.model('humanoid'))
    assert matrix_applies(model)
    plain = kernel.build(model, hessian_only=hessian_only)
    dense = kernel.build(model, hessian_only=hessian_only, dense_inertia=True)
    matrix = kernel.build(model, hessian_only=hessian_only, matrix_engine_hessian=True)
    assert plain.sbuf_peak == plain.live_peak
    assert dense.sbuf_peak == dense.live_peak
    assert _te.IDENTITY_BYTES == 128 * 4
    assert matrix.sbuf_peak == matrix.live_peak + _te.IDENTITY_BYTES <= _conv.CAPACITY


@pytest.mark.simulator
def test_sbuf_bound_refuses_the_identity_overflow():
    """A stream within IDENTITY_BYTES of capacity fits as tiles but not with the identity."""
    pytest.importorskip('nki')
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton import hessian_matrix_engine as _te

    cx = _conv.Context(1)
    cx.peak = _conv.CAPACITY - _te.IDENTITY_BYTES // 2
    assert _te.sbuf_bound(cx) == cx.peak
    cx.ops.append(('te_jacobian_t', None, None, (1, 1)))
    with pytest.raises(_conv.CapacityError, match='identity'):
        _te.sbuf_bound(cx)
