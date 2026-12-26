"""User-applied external body wrench checked against MuJoCo C and a NumPy expectation, simulated and compiled.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from tests.runtime.test_postconstraint_applied_wrench import applied_wrench_cases


def _kernel(model, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import post_user_wrench as _post_user_wrench

    cx = _conv.Context(group)
    fields = [cx.temp(model.nbody, width) for width in (6, 3, 3)]
    result = _post_user_wrench.emit(cx, model, *fields).slot
    assert cx.live == 4 * group * model.nbody * 18
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def run(xfrc_applied, xipos, subtree_com):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((xfrc_applied, xipos, subtree_com)):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        out = nl.ndarray(shapes[result], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[result])
        return out

    return run


def _cases(nenv):
    model, data, body, reference = applied_wrench_cases(np.float32)
    mjm = testing.model("pendula")
    state = mujoco.MjData(mjm)
    other = mjm.joint("joint12").bodyid.item()
    assert model.body_rootid[other] != model.body_rootid[body]
    state.qpos[:] = data.qpos[0]
    state.joint("joint12").qpos[:] = .375
    state.xfrc_applied[other] = (3, 1, -4, -1, 2, 6)
    state.xfrc_applied[0] = 8
    inputs = testing.staged(mjm, [state], "mj_forward")
    assert inputs[0].ncon == inputs[0].nefc == mjm.neq == 0
    extra = loader.put_data(mjm, inputs, model, np.float32)
    output, = testing.staged(mjm, inputs, "mj_rnePostConstraint")
    cases = np.arange(nenv) % 4
    if nenv > 1:
        cases[-1] = 3
    fields = [np.concatenate((getattr(data, name), getattr(extra, name)))[cases]
              for name in ("xfrc_applied", "xipos", "subtree_com")]
    want = np.concatenate((reference["cfrc_ext"], output.cfrc_ext[None]))[cases]
    return model, fields, want


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7, 129])
@pytest.mark.parametrize("compiled", [False, pytest.param(True, marks=pytest.mark.compiled)], ids=["nki", "trn2"])
def test_user_wrench(nenv, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    model, fields, want = _cases(nenv)
    group = (nenv + 127) // 128
    run = _kernel(model, group)
    lanes = np.arange(128 * group)
    lanes[nenv:] = 0
    args = [field[lanes].reshape(128, group, *field.shape[1:]) for field in fields]
    if compiled:
        from tests.support.compiled import fresh

        compiler = fresh()
        neff, out = compiler.compile_trn2(run, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            out = nki.simulate(run)(*args)
    assert out.shape == (128, group, model.nbody, 6)
    got = {"cfrc_ext": out.reshape(-1, model.nbody, 6)[:nenv]}
    testing.assert_fields(got, {"cfrc_ext": want}, "rne_postconstraint", "pendula", np.float32)
    applied, xipos, subtree_com = fields
    force, torque = np.split(applied[:, 1:], 2, axis=-1)
    arm = xipos[:, 1:] - subtree_com[:, model.body_rootid[1:]]
    expected = np.zeros_like(applied)
    expected[:, 1:] = np.concatenate((torque + np.cross(arm, force), force), axis=-1)
    _testing.assert_kernel_fields("rne_postconstraint", "pendula", got, {"cfrc_ext": expected})
