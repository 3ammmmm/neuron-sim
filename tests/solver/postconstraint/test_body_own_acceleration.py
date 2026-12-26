"""Acceleration-only body term checked against the reference and MuJoCo C, simulated and compiled.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.loader import put_model
from neuron_sim.rigid.core.postconstraint_dof_acc import postconstraint_dof_acc


def _kernel(model, bodies, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import body_own_acceleration as _body_own_acceleration

    cx = _conv.Context(group)
    cdof = cx.temp(model.nv, 6)
    qacc = cx.temp(model.nv, 1)
    local = cx.temp(len(bodies), 6)
    for row, body in enumerate(bodies):
        dofs = np.flatnonzero(model.dof_bodyid == body)
        result = _body_own_acceleration.emit(cx, dofs, cdof, qacc)
        cx.issue("copy", local.rows(row, 1), result)
        cx.release(result)
    assert cx.live == 4 * group * (7 * model.nv + 6 * len(bodies))
    assert cx.peak <= _conv.CAPACITY
    shapes, ops, dest = tuple(cx.shapes), tuple(cx.ops), local.slot

    @nki.jit
    def kernel(cdof, qacc):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=cdof)
        nisa.dma_copy(dst=slots[1], src=qacc.reshape(shapes[1]))
        _conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[dest], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[dest])
        return output

    return kernel, cx


@pytest.mark.simulator
@pytest.mark.parametrize("compiled", [False, pytest.param(True, marks=pytest.mark.compiled)], ids=["nki", "trn2"])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_own_acceleration(nenv, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model("pendula")
    multiple = next(body for body, count in enumerate(mjm.body_dofnum) if count == 3)
    fixed = next(body for body in range(1, mjm.nbody) if not mjm.body_dofnum[body])
    bodies = [0, multiple - 1, multiple, multiple + 1, fixed]
    states = testing.states(mjm, nenv, seed=141)
    rng = np.random.default_rng(1141)
    for state in states:
        state.qpos[:] = states[0].qpos
        state.qvel[:] = 0
        mujoco.mj_fwdPosition(mjm, state)
        mujoco.mj_fwdVelocity(mjm, state)
        state.cdof[:] = state.cdof.astype(np.float32)
        state.qacc[:] = rng.uniform(0.5, 2., mjm.nv).astype(np.float32) * rng.choice([-1, 1], mjm.nv)
        mujoco.mj_rnePostConstraint(mjm, state)

    def batch(name):
        return np.stack([getattr(state, name) for state in states])

    inputs = [batch(name).astype(np.float32) for name in ("cdof", "cdof_dot", "qvel", "qacc")]
    model = put_model(mjm)
    expected = postconstraint_dof_acc(model, *inputs)[:, bodies]
    cacc = batch("cacc")
    reference = cacc[:, bodies] - cacc[:, mjm.body_parentid[bodies]]
    group = (nenv + 127) // 128
    kernel, cx = _kernel(model, bodies, group)
    lanes = np.arange(128 * group) % nenv
    args = [field[lanes].reshape(128, group, *field.shape[1:]) for field in (inputs[0], inputs[-1])]
    if compiled:
        from tests.support.compiled import fresh

        compiler = fresh()
        neff, output = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            output = nki.simulate(kernel)(*args)
    assert output.shape == (128, group, len(bodies), 6)
    actual = output.reshape(-1, len(bodies), 6)[:nenv]
    _testing.assert_kernel_fields("rne_postconstraint", "pendula", {"cacc": actual}, {"cacc": expected})
    testing.assert_fields({"cacc": actual}, {"cacc": reference}, "rne_postconstraint", "pendula", np.float32)
