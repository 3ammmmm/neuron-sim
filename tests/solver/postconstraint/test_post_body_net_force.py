"""Per-body net wrench before accumulation checked against the reference and MuJoCo C, simulated and compiled.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.rigid.core.postconstraint_body_wrench import postconstraint_body_wrench
from tests.support import fixtures as testing


def _kernel(group, rows):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import post_body_net_force as _post_body_net_force

    cx = _conv.Context(group)
    fields = [cx.temp(rows, width) for width in (10, 6, 6, 6)]
    result = _post_body_net_force.emit(cx, *fields)
    assert cx.live == 4 * group * rows * (10 + 4 * 6)
    assert cx.instructions['DMA'] == 0
    shapes, ops, dst = tuple(cx.shapes), tuple(cx.ops), result.slot

    @nki.jit
    def kernel(cinert, cvel, cacc, cfrc_ext):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, field in enumerate((cinert, cvel, cacc, cfrc_ext)):
            nisa.dma_copy(dst=slots[index], src=field)
        _conv.execute_ops(slots, ops)
        output = nl.ndarray(shapes[dst], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[dst])
        return output

    return kernel, cx


def _fixture(nenv):
    model = testing.model('pendula')
    model.opt.gravity[:] = 0
    free = model.jnt_bodyid[model.jnt_type == mujoco.mjtJoint.mjJNT_FREE]
    leaf = next(body for body in free if body not in model.body_parentid)
    parent = next(body for body in free if body in model.body_parentid)
    bodies = [leaf, parent]
    rng = np.random.default_rng(135)
    samples = []
    for lane, state in enumerate(testing.states(model, nenv, seed=35)):
        case = ('external', 'acceleration', 'motion', 'zero', 'all')[lane % 5]
        state.qvel[:] = 0
        if case in ('motion', 'all'):
            for body in bodies:
                start = model.body_dofadr[body]
                state.qvel[start + 3:start + 6] = rng.normal(size=3)
        if case not in ('external', 'all'):
            state.xfrc_applied[:] = 0
        mujoco.mj_fwdPosition(model, state)
        mujoco.mj_fwdVelocity(model, state)
        state.qacc[:] = rng.normal(size=model.nv) if case in ('acceleration', 'all') else 0
        mujoco.mj_rnePostConstraint(model, state)
        assert state.cacc[leaf].any() == (case in ('acceleration', 'all'))
        assert state.cvel[leaf].any() == (case in ('motion', 'all'))
        assert state.cfrc_ext[leaf].any() == (case in ('external', 'all'))
        if case == 'motion':
            assert state.cfrc_int[leaf].any()
        samples.append(state)

    def batch(field):
        return np.stack([getattr(state, field)[bodies] for state in samples])

    inputs = [batch(name).astype(np.float32) for name in ('cinert', 'cvel', 'cacc', 'cfrc_ext')]
    return inputs, batch('cfrc_int')[:, 0]


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_body_net_force(nenv, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    inputs, leaf_reference = _fixture(nenv)
    expected = postconstraint_body_wrench(*inputs)
    group = (nenv + 127) // 128
    kernel, cx = _kernel(group, expected.shape[1])
    lanes = np.arange(128 * group)
    lanes[nenv:] = 0
    args = [field[lanes].reshape(128, group, *field.shape[1:]) for field in inputs]
    if compiled:
        from tests.support.compiled import fresh

        compiler = fresh()
        neff, output = compiler.compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            output = nki.simulate(kernel)(*args)
    assert output.shape == (128, group, *expected.shape[1:])
    actual = output.reshape(-1, *expected.shape[1:])[:nenv]
    _testing.assert_kernel_fields('rne_postconstraint', 'pendula', {'cfrc_int': actual}, {'cfrc_int': expected})
    testing.assert_fields({'cfrc_int': actual[:, 0]}, {'cfrc_int': leaf_reference},
                          'rne_postconstraint', 'pendula', np.float32)
