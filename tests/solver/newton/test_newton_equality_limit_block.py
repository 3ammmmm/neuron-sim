import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.newton.newton_equality_curvature.reference import equality_curvature
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.types import make_data_class
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.linesearch.test_newton_shared_column_curvature import shared_column_inputs


def run(model, jac, weights, active, group, level, folder):
    from neuron_sim.solver.newton import newton_equality_limit_block as block
    from tests.support import kernel_contract_checks as _testing

    count = len(jac)
    fields = dict(efc_J=jac, efc_D=weights, active=active, curvature=np.empty((count, model.nv, model.nv), np.float32))
    data = make_data_class(fields)(nenv=count, dtype=np.float32, **fields)
    kernel = block.build(model, group)
    if level == 1:
        with _testing.simulator_only():
            return kernel.simulate(data).curvature
    batch, = kernel.batches(data)
    result, _, _ = compile_program(kernel, batch, folder)
    return result.reshape(-1, model.nv, model.nv)[:count]


def check_block(actual, equality, limit):
    """Each column is the generalized force increment for a unit acceleration increment."""
    expected = equality + limit
    for column in range(expected.shape[-1]):
        testing.assert_fields({'qfrc_smooth': actual[..., column]}, {'qfrc_smooth': expected[..., column]},
                              'acceleration', dtype=np.float32)
    np.testing.assert_array_equal(actual, expected.astype(np.float32), strict=True,
                                  err_msg=f'equality={equality}, limit={limit}')


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', [1, 2])
@pytest.mark.parametrize('position,force,quadratic', [(.18, 0., True), (.18, -400., False), (-.101, 0., True)])
def test_shared_column(position, force, quadratic, level, tmp_path):
    mjm, source = shared_column_inputs(position, force)
    jac = source.efc_J.reshape(source.nefc, mjm.nv)
    mujoco.mj_constraintUpdate(mjm, source, jac @ source.qacc_smooth - source.efc_aref, None)
    state = source.efc_state == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC

    def contribution(family):
        rows = state & (source.efc_type == family)
        return (jac[rows].T @ (source.efc_D[rows, None] * jac[rows]))[None]

    eq = contribution(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
    lim = contribution(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)
    assert eq[0, 0, 0] > 0 and (lim[0, 0, 0] > 0) == quadratic
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, [source], model, np.float32)
    ne = make_constraint_layout(model).ne
    side, = np.flatnonzero(data.efc_active[0, ne:])
    indices = [*range(ne), ne + side]
    active = init_context(model, data, data.qacc_smooth).active[:, indices]
    np.testing.assert_array_equal(active, state[None])
    rows, weights = data.efc_J[:, indices], data.efc_D[:, indices]
    testing.assert_fields({'efc_D': weights}, {'efc_D': source.efc_D[None]}, 'constraint_assemble', dtype=np.float32)
    testing.assert_fields({'efc_J': rows[:, :ne]}, {'efc_J': jac[None, :ne]}, 'constraint_equality_connect',
                          dtype=np.float32)
    actual = run(model, rows, weights, active, 1, level, tmp_path)
    check_block(actual, eq, lim)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('level', [1, 2])
@pytest.mark.parametrize('count,group,disjoint', [(7, 1, True), (129, 2, False)])
def test_row_masks(count, group, disjoint, level, tmp_path):
    mjm, _ = shared_column_inputs(.18)
    model = loader.put_model(mjm)
    jac = np.zeros((count, 4, 2), np.float32)
    jac[:, 0] = [2, 0] if disjoint else [2, -1]
    jac[:, -1] = [0, -3] if disjoint else [-3, 4]
    env = np.arange(count)
    weights = np.ones((count, 4), np.float32)
    weights[:, 0] = 1 + env
    weights[:, -1] = 3 + env % 5
    active = np.zeros((count, 4), bool)
    active[:, 0], active[:, -1] = (env & 1) != 0, (env & 2) != 0
    eq = equality_curvature(np.zeros((count, 2, 2), np.float32), jac[:, :-1], weights[:, :-1], active[:, :-1])
    lim = np.einsum('ni,nj,n->nij', jac[:, -1], jac[:, -1], np.where(active[:, -1], weights[:, -1], 0))
    check_block(run(model, jac, weights, active, group, level, tmp_path), eq, lim)


@pytest.mark.simulator
def test_caller_ownership():
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton import newton_equality_limit_block as block

    cx = _conv.Context(1)
    jac, weights, state = cx.temp(8, 2), cx.temp(8, 1), cx.temp(8, 1, nl.int32)
    borrowed = cx.live
    result = block.emit(cx, jac, weights, state, 3, 6)
    assert result.shape == (2, 2) and cx.instructions['DMA'] == 0
    cx.release(result)
    assert cx.live == borrowed and all(tile.slot not in cx.free for tile in (jac, weights, state))
