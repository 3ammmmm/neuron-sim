from pathlib import Path

import mujoco
import numpy as np
import pytest

from tests.support import compiled as compiled_support
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.rk4_increment import rk4_increment


def _wrapper(model, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_final_increment as _rk4_final_increment

    cx = _conv.Context(group)
    inputs = [cx.temp(4, width) for width in (model.nv, model.nv, model.na)]
    outputs = _rk4_final_increment.emit(cx, *inputs, model.opt.timestep)
    assert [tile.shape for tile in outputs] == [(1, model.nv), (1, model.nv), (1, model.na)]
    assert cx.live == 4 * group * 5 * (2 * model.nv + model.na)
    assert cx.instructions['DMA'] == 0
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    destinations = tuple(tile.slot for tile in outputs if tile.shape[1])

    @nki.jit
    def kernel(qvel, qacc, act_dot=None):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) if shape[-1] else None for shape in shapes]
        for index, rates in enumerate((qvel, qacc, act_dot)):
            if shapes[index][-1]:
                nisa.dma_copy(dst=slots[index], src=rates)
        _conv.execute_ops(slots, ops)
        result = []
        for index in destinations:
            out = nl.ndarray(shapes[index], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[index])
            result.append(out)
        return tuple(result)

    return kernel, cx.peak


def _final_state(model, initial, increments):
    position, velocity, activation = (field.astype(np.float64) for field in increments)
    qpos = initial['qpos'].copy()
    for coords, tangent in zip(qpos, position, strict=True):
        mujoco.mj_integratePos(model, coords, tangent, 1.)
    return {name: field.astype(np.float32) for name, field in (
        ('qpos', qpos), ('qvel', initial['qvel'] + velocity), ('act', initial['act'] + activation))}


def _case(name, nenv, group, stage, folder=None):
    import nki

    from tests.support import kernel_contract_checks as _testing

    model = testing.model(name, index=1 if name == 'actuator' else 0)
    states = testing.states(model, nenv, seed=79)
    initial = {key: np.stack([getattr(state, key) for state in states]) for key in ('qpos', 'qvel', 'act')}
    rng = np.random.default_rng(246)
    widths = (model.nv, model.nv, model.na)
    rates = [rng.uniform(-4., 4., (nenv, 4, width)).astype(np.float32) for width in widths]
    if stage is not None:
        for field in rates:
            field[:, np.arange(4) != stage] = 0
    expected = _final_state(model, initial, rk4_increment(*rates, model.opt.timestep))
    kernel, peak = _wrapper(model, group)
    lanes = np.arange(128 * group) % nenv
    args = [field[lanes].reshape(128, group, 4, width) for field, width in zip(rates, widths, strict=True) if width]
    if folder is None:
        with _testing.simulator_only():
            outputs = nki.simulate(kernel)(*args)
    else:
        compiler = compiled_support.fresh()
        neff, outputs = compiler.compile_trn2(kernel, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    increments = []
    for out, width in zip(outputs, filter(None, widths), strict=True):
        assert out.shape == (128, group, 1, width) and out.dtype == np.float32
        increments.append(out.reshape(128 * group, width)[:nenv])
    if not model.na:
        increments.append(np.empty((nenv, 0), dtype=np.float32))
    actual = _final_state(model, initial, increments)
    _testing.assert_kernel_fields('integrate_rk4', name, actual, expected)


@pytest.mark.simulator
@pytest.mark.parametrize('stage', range(4))
def test_isolated_weight(stage):
    _case('actuator', 1, 1, stage)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)])
@pytest.mark.parametrize('name,nenv,group', [('actuator', 129, 2), ('pendula', 7, 1)])
def test_combined(name, nenv, group, compiled, tmp_path):
    _case(name, nenv, group, None, tmp_path if compiled else None)
