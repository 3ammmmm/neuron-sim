import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout, loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.newton.newton_equality_loss_block import equality_loss_block
from neuron_sim.solver.core.solver_common.reference import init_context
from neuron_sim.types import make_data_class
from tests.solver.newton.test_newton_friction_curvature import actual_matrix
from tests.solver.newton import test_newton_equality_loss_block
from tests.support import fixtures as testing

arm = test_newton_equality_loss_block.arm


@pytest.mark.parametrize('arm', [np.float32], indirect=True)
@pytest.mark.parametrize('level', [pytest.param(1, marks=pytest.mark.simulator),
                                   pytest.param(2, marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count,group', [(1, 1), (7, 1), (129, 2)])
def test_shared_block(arm, count, group, level, tmp_path):
    from neuron_sim.solver.newton import newton_eq_friction_block as block

    mjm, sources, model, original = arm
    env = np.arange(count)
    pose = (env // 4) % 2
    data = layout._select(original, pose, count)
    present = data.efc_active.copy()
    present[:, 0] = env % 4 != 3
    fraction = np.array([0, 1.5, -1.5, 0], np.float32)[env % 4, None]
    bound = data.efc_frictionloss[:, 1:] / data.efc_D[:, 1:]
    residual = fraction * bound
    data = data.replace(efc_active=present, efc_aref=np.concatenate((np.zeros_like(residual), -residual), axis=1))
    center = np.zeros_like(data.qacc)
    trial = init_context(model, data, center)
    np.testing.assert_array_equal(trial.active[:, 0], present[:, 0])
    np.testing.assert_array_equal(trial.active[:, 1:], abs(fraction) < 1)

    expected = equality_loss_block(model, data, residual)
    fields = dict(M=data.M, efc_J=data.efc_J, efc_D=data.efc_D, active=trial.active,
                  curvature=np.full_like(expected, np.nan))
    inputs = make_data_class(fields)(nenv=count, dtype=np.float32, **fields)
    actual = actual_matrix(block.build(model, group), inputs, level, tmp_path)
    np.testing.assert_array_equal(actual, expected, strict=True)

    for axis, direction in enumerate(np.eye(model.nv, dtype=np.float32)):
        before, after = (init_context(model, data, center + step * direction) for step in (-1/32, 1/32))
        for endpoint in (before, after):
            np.testing.assert_array_equal(endpoint.active, trial.active)
        delta = after.qfrc_constraint - before.qfrc_constraint
        columns = np.empty((len(sources), model.nv))
        for source, column in zip(sources, columns, strict=True):
            mujoco.mj_mulM(mjm, source, column, direction.astype(np.float64))
        mass = columns[pose]
        assert np.all(mass[:, 1 - axis] != 0)
        action = actual[:, :, axis]
        testing.assert_fields({'qfrc_constraint': (mass.astype(np.float32) - action) / 16},
                              {'qfrc_constraint': delta}, 'solve_newton@training', dtype=np.float32)
        testing.assert_fields({'M': action + 16 * delta}, {'M': mass}, 'crb', dtype=np.float32)
    if count >= 4:
        shared = actual[:4, 0, 1]
        assert shared[0] != shared[1] == shared[2] and shared[0] != shared[3]


@pytest.mark.simulator
@pytest.mark.parametrize('group', [1, 2, 4])
def test_capacity(group):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.newton import newton_eq_friction_block as block

    assert _testing.check_capacity(block.BINDING.segment, 'constraints', group) > 0


@pytest.mark.parametrize('loss', [0, 1])
@pytest.mark.parametrize('level', [pytest.param(1, marks=pytest.mark.simulator),
                                   pytest.param(2, marks=pytest.mark.compiled)])
def test_no_equalities(loss, level, tmp_path):
    from neuron_sim.solver.newton import newton_eq_friction_block as block

    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody><body><joint frictionloss="{loss}"/>
        <geom size=".1"/><body pos="1 0 0"><joint frictionloss="{loss}"/><geom size=".1"/></body>
        </body></worldbody></mujoco>''')
    model = loader.put_model(mjm).cast(np.float32)
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    data = loader.put_data(mjm, [source] * 2, model, np.float32)
    rows = make_constraint_layout(model).nf
    assert rows == 2 * loss
    residual = np.zeros((2, rows), np.float32)
    if rows:
        residual[1, 0] = 2 * data.efc_frictionloss[1, 0] / data.efc_D[1, 0]
    data = data.replace(efc_aref=-residual)
    active = init_context(model, data, np.zeros_like(data.qacc)).active
    expected = equality_loss_block(model, data, residual)
    fields = dict(M=data.M, efc_J=data.efc_J, efc_D=data.efc_D, active=active, curvature=np.full_like(expected, np.nan))
    inputs = make_data_class(fields)(nenv=2, dtype=np.float32, **fields)
    actual = actual_matrix(block.build(model), inputs, level, tmp_path)
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.compiled
def test_compiles():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.newton import newton_eq_friction_block as block

    assert _testing.check_compiles(block.BINDING.segment, 'constraints') > 0


@pytest.mark.simulator
@pytest.mark.parametrize('arm', [np.float32], indirect=True)
def test_caller_ownership(arm):
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.newton import newton_eq_friction_block as block

    _, _, model, _ = arm
    cx = _conv.Context(1)
    matrix, jac, weights, active = cx.temp(model.nC, 1), cx.temp(2, model.nv), cx.temp(2, 1), cx.temp(2, 1, nl.int32)
    borrowed = cx.live
    result = block.emit(cx, model, matrix, jac, weights, active)
    assert result.shape == (model.nv, model.nv) and cx.instructions['DMA'] == 0
    cx.release(result)
    assert cx.live == borrowed and all(tile.slot not in cx.free for tile in (matrix, jac, weights, active))
