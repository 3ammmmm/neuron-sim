from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import compiled as compiled_support
from neuron_sim.rigid.integrators.rk4_finish_act import rk4_finish_act
from tests.rigid.integrators.test_rk4_finish_act import _model, _step


def _wrapper(model, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_commit_activation as _rk4_commit_activation

    cx = _conv.Context(group)
    act, increment = (cx.temp(1, model.na) for _ in range(2))
    result = _rk4_commit_activation.emit(cx, model, act, increment)
    assert result.shape == act.shape and len({act.slot, increment.slot, result.slot}) == 3
    assert cx.live == 3 * 4 * group * model.na and cx.instructions['DMA'] == 0
    shapes, ops, output = tuple(cx.shapes), tuple(cx.ops), result.slot

    @nki.jit
    def kernel(original, delta):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=original)
        nisa.dma_copy(dst=slots[1], src=delta)
        _conv.execute_ops(slots, ops)
        final = nl.ndarray(original.shape, nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=final, src=slots[output])
        return final

    assert cx.peak <= _conv.CAPACITY
    return kernel


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['sim', 'trn2'])
@pytest.mark.parametrize('mode,nenv,group', [
    ('zero', 1, 1), ('mixed', 129, 2), ('group', 7, 1), ('global', 7, 1),
])
def test_writeback(mode, nenv, group, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    mjm = _model()
    if mode == 'group':
        mjm.opt.disableactuator = 1 << 1
    elif mode == 'global':
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    model = loader.put_model(mjm).cast(np.float32)
    rng = np.random.default_rng(417)
    act = rng.uniform(-0.7, 0.7, (nenv, model.na)).astype(np.float32)
    rates = rng.integers(-4, 5, act.shape).astype(np.float32)
    if mode == 'zero':
        rates.fill(0)
    elif mode == 'mixed':
        act[:2, 0], rates[:2, 0] = [-0.65, 0.65], [-4, 4]
    else:
        act[:2, 0] = [-1, 1]
    increment = rates * np.float32(mjm.opt.timestep)
    reference = rk4_finish_act(model, act, increment)
    mujoco_final = np.stack([_step(mjm, old, rate)[1] for old, rate in zip(act, rates, strict=True)])
    kernel = _wrapper(model, group)
    lanes = np.zeros(128 * group, dtype=np.int32)
    lanes[:nenv] = np.arange(nenv)
    args = [field[lanes].reshape(128, group, 1, model.na) for field in (act, increment)]
    if compiled:
        compiler = compiled_support.namespace()
        neff, output = compiler['compile_trn2'](kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            output = nki.simulate(kernel)(*args)
    assert output.shape == args[0].shape
    actual = output.reshape(-1, model.na)[:nenv]
    for expected in (reference, mujoco_final.astype(np.float32)):
        _testing.assert_kernel_fields('integrate_rk4', 'actuator', {'act': actual}, {'act': expected})


@pytest.mark.simulator
def test_empty_activation():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_commit_activation as _rk4_commit_activation

    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    cx = _conv.Context(2)
    result = _rk4_commit_activation.emit(cx, model, cx.temp(1, 0), cx.temp(1, 0))
    assert result.shape == (1, 0) and not cx.ops and cx.peak == 0
