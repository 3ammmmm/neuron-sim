import copy
from math import prod
from pathlib import Path

import numpy as np
import pytest

from tests.support import compiled as compiled_support
from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.solver.postconstraint.equality_body_force import equality_body_force
from tests.solver.postconstraint import test_postconstraint_weld_user_torque as reference_cases

weld_cases = reference_cases.weld_cases


def _wrapper(model, group, sizes):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import post_weld_user_torque as _post_weld_user_torque

    cx = _conv.Context(group)
    inputs = [cx.temp(*size) for size in sizes]
    dst = _post_weld_user_torque.emit(cx, model, *inputs).slot
    assert cx.live == 4 * group * (sum(map(prod, sizes)) + model.nbody * 6)
    assert cx.peak <= _conv.CAPACITY and cx.instructions["DMA"] == 0
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(efc_force, xpos, xquat, subtree_com, xfrc_applied, xipos):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((efc_force, xpos, xquat, subtree_com, xfrc_applied, xipos)):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        out = nl.ndarray(shapes[dst], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=slots[dst])
        return out

    return kernel, cx


def _inputs(weld_cases, case, nenv):
    mjm, snapshots, right, reference = weld_cases
    if case in ("weld", "user"):
        index = ("weld", "user").index(case)
        states, want = [snapshots[index]], reference[index:index + 1]
    else:
        changed = copy.copy(snapshots[2])
        if case == "axes":
            changed.efc_force[:] = (0, 0, 0, -4, 0, 0)
            changed.xfrc_applied[right, 3:] = (0, 8, 0)
        else:
            changed.xfrc_applied[right, 5] += 16
        changed_out, = testing.staged(mjm, [changed], "mj_rnePostConstraint")
        states = [snapshots[2]] * (nenv - 1) + [changed]
        want = np.concatenate((np.repeat(reference[2:3], nenv - 1, axis=0), changed_out.cfrc_ext[None]))
    assert all(state.ncon == 0 and state.ne == state.nefc == 6 for state in states)
    model = loader.put_model(mjm).cast(np.float32)
    return model, loader.put_data(mjm, states, model, np.float32), want


@pytest.mark.simulator
@pytest.mark.parametrize("case,nenv", [("weld", 1), ("user", 1), ("axes", 7), ("one_lane", 129)])
@pytest.mark.parametrize("compiled", [False, pytest.param(True, marks=pytest.mark.compiled)], ids=["nki", "trn2"])
def test_body_wrenches(weld_cases, case, nenv, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    model, data, want = _inputs(weld_cases, case, nenv)
    expected = equality_body_force(model, data.efc_force, data.xpos, data.xquat, data.subtree_com)
    expected[:, :, :3] += data.xfrc_applied[:, :, 3:]
    fields = (data.efc_force[..., None], data.xpos, data.xquat, data.subtree_com, data.xfrc_applied, data.xipos)
    group = (nenv + 127) // 128
    kernel, cx = _wrapper(model, group, [field.shape[1:] for field in fields])
    lanes = np.arange(128 * group)
    lanes[nenv:] = 0
    args = [field[lanes].reshape(128, group, *field.shape[1:]) for field in fields]
    if compiled:
        compiler = compiled_support.fresh()
        neff, out = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            out = nki.simulate(kernel)(*args)
    assert out.shape == (128, group, model.nbody, 6)
    actual = out.reshape(-1, model.nbody, 6)[:nenv]
    got = {"cfrc_ext": actual}
    _testing.assert_kernel_fields("rne_postconstraint", "*", got, {"cfrc_ext": expected})
    testing.assert_fields(got, {"cfrc_ext": want}, "rne_postconstraint", dtype=np.float32)
    np.testing.assert_array_equal(actual, want)
