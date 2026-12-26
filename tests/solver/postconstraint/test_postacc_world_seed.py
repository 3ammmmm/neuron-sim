"""World acceleration seed checked against MuJoCo C and the expected gravity row, simulated and compiled.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing


def _kernel(model, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.postconstraint import postacc_world_seed as _postacc_world_seed

    cx = _conv.Context(group)
    prior = cx.temp(1, 6)
    cx.issue('fill', prior, prior, 17.)
    cx.release(prior)
    seed = _postacc_world_seed.emit(cx, model)
    shape, ops = cx.shapes[seed.slot], tuple(cx.ops)
    assert shape == (128, group, 1, 6)
    assert cx.peak == 24 * group <= _conv.CAPACITY
    cx.release(seed)
    assert cx.live == 0

    @nki.jit
    def kernel():
        tile = nl.ndarray(shape, nl.float32, buffer=nl.sbuf)
        _conv.execute_ops([tile], ops)
        output = nl.ndarray(shape, nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=tile)
        return output

    return kernel


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv,gravity,flags', [
    (1, (0., 0., 0.), 0),
    (7, (2.5, -4., -9.25), mujoco.mjtDisableBit.mjDSBL_GRAVITY),
    (129, (2.5, -4., -9.25), mujoco.mjtDisableBit.mjDSBL_CONTACT),
    (129, (-3.125, 0., 7.75), 0),
    (129, (2.5, -4., -9.25), mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_GRAVITY),
    (256, (-0.1, 1.2, 9.8), 0),
], ids=['zero', 'disabled', 'oblique', 'sparse', 'combined-disabled', 'full-tile-rounded'])
def test_world_seed(nenv, gravity, flags, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model('momentum')
    mjm.opt.gravity[:] = gravity
    mjm.opt.disableflags |= flags
    state = mujoco.MjData(mjm)
    mujoco.mj_fwdPosition(mjm, state)
    mujoco.mj_fwdVelocity(mjm, state)
    state.qacc.fill(0)
    state.cacc.fill(np.nan)
    mujoco.mj_rnePostConstraint(mjm, state)
    reference = np.broadcast_to(state.cacc[:1], (nenv, 1, 6))

    group = (nenv + 127) // 128
    kernel = _kernel(loader.put_model(mjm).cast(np.float32), group)
    if compiled:
        from tests.support.compiled import fresh

        compiler = fresh()
        neff, output = compiler.compile_trn2(kernel, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            output = nki.simulate(kernel)()
    assert output.shape == (128, group, 1, 6)
    actual = {'cacc': output.reshape(-1, 1, 6)[:nenv]}
    testing.assert_fields(actual, {'cacc': reference}, 'rne_postconstraint', 'momentum', np.float32)
    expected = np.zeros((nenv, 1, 6), np.float32)
    if not flags & mujoco.mjtDisableBit.mjDSBL_GRAVITY:
        expected[:, 0, 3:] = -np.asarray(gravity, np.float32)
    _testing.assert_kernel_fields('rne_postconstraint', 'momentum', actual, {'cacc': expected})
