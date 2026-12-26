"""Midpoint witnesses; C reference: MuJoCo 4.1.0 mj_integratePos."""

from pathlib import Path

import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.integrators.rk4_stage_state import reference as numpy_ref
from tests.rigid.integrators.test_rk4_stage3_position_reference import _half_step
from tests.support import compiled as compiled_support


def _wrapper(model, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_stage3_position as _rk4_stage3_position

    cx = _conv.Context(group)
    state = [cx.temp(1, width) for width in (model.nq, model.nv, model.na, 1)]
    rates = [cx.temp(2, width) for width in (model.nv, model.nv, model.na)]
    live = cx.live
    positions = _rk4_stage3_position.emit(cx, model, *state, *rates)
    assert cx.live == live + 2 * group * model.nq * 4
    assert cx.instructions['DMA'] == 0 and cx.peak <= _conv.CAPACITY
    inputs = tuple(tile.slot for tile in (*state, *rates) if tile.shape[1])
    outputs = tuple(tile.slot for tile in positions)
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(qpos, qvel, time, position_rates, qacc):
        args = (qpos, qvel, time, position_rates, qacc)
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) if shape[-1] else None for shape in shapes]
        for index, slot in enumerate(inputs):
            nisa.dma_copy(dst=slots[slot], src=args[index])
        _conv.execute_ops(slots, ops)
        result = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    return kernel, cx


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('motion,nenv,group', [('translation', 1, 1), ('rotation', 7, 1), ('translation', 129, 2)])
def test_midpoint_positions(motion, nenv, group, compiled, tmp_path, record_property):
    import nki

    from tests.support import kernel_contract_checks as _testing

    mjm = testing.model('pendula')
    mjm.opt.timestep = 0.125
    model = loader.put_model(mjm).cast(np.float32)
    states = testing.states(mjm, nenv, seed=158)
    axis = 0 if motion == 'translation' else 3
    for index, state in enumerate(states):
        state.qpos[:7] = [1 + index / 128, -0.5, 0.25, 0.5, 0.5, 0.5, 0.5]
        state.qvel[:] = 0
        state.qvel[axis] = 2 + index / 128
    initial = loader.put_data(mjm, states, model, dtype=np.float32)
    second = np.zeros_like(initial.qvel)
    second[:, axis + 1] = -3 - np.arange(nenv) / 128
    derivatives = [(rate, initial.qacc, initial.act_dot) for rate in (initial.qvel, second)]
    expected = [_half_step(mjm, initial.qpos, rate) for rate, _, _ in derivatives]
    wrong = _half_step(mjm, expected[0], second) if motion == 'translation' else expected[0]

    def compare(actual, reference):
        testing.assert_fields({'qpos': actual}, {'qpos': reference}, 'integrate_rk4', 'pendula', np.float32)

    with pytest.raises(AssertionError, match='qpos:'):
        compare(wrong.astype(np.float32), expected[1])

    arrays = [getattr(initial, name).reshape(nenv, 1, -1) for name in ('qpos', 'qvel', 'time')]
    arrays.extend(np.stack(pair, axis=1) for pair in zip(*derivatives, strict=True) if pair[0].size)
    lanes = np.arange(128 * group) % nenv
    inputs = [array[lanes].reshape(128, group, *array.shape[1:]) for array in arrays]
    kernel, cx = _wrapper(model, group)
    if compiled:
        compiler = compiled_support.fresh()
        neff, outputs = compiler.compile_trn2(kernel, *inputs, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            outputs = nki.simulate(kernel)(*inputs)
    record_property('sbuf_bytes', cx.peak)
    for stage, (out, reference) in enumerate(zip(outputs, expected, strict=True), start=1):
        assert out.shape == (128, group, 1, model.nq) and out.dtype == np.float32
        actual = out.reshape(128 * group, model.nq)[:nenv]
        compare(actual, reference)
        compare(actual, numpy_ref.run(model, initial, derivatives, stage).qpos)
        record_property(f'stage{stage + 1}_max_abs', float(np.max(abs(actual - reference))))
