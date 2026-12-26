"""Trace the resident derivative's actual inputs on the spring fixture."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.constraint.core.test_efc_jac import compile_program
from tests.rigid.integrators.test_rk4_stage_refresh_fixture import XML

FIELDS = ('qpos', 'qvel', 'time')


def _wrapper(model, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.integrators import rk4_final_increment as _rk4_final_increment, rk4_stage_calls as _rk4_stage_calls

    cx = _conv.Context(group)
    inputs = tuple(cx.temp(1, 1) for _ in FIELDS)
    qpos, qvel, time = inputs
    act = cx.temp(1, model.na)
    trace = tuple(cx.temp(4, 1) for _ in FIELDS)
    calls = iter(range(4))
    spring = -float(model.jnt_stiffness[0]) / float(model.body_mass[1])

    def derivative(context, position, velocity, activation, clock, rate, acc, act_dot):
        assert not activation.shape[1] and not act_dot.shape[1]
        stage = next(calls)
        for dest, source in zip(trace, (position, velocity, clock), strict=True):
            context.issue('copy', dest.rows(stage, 1), source)
        context.issue('copy', rate, velocity)
        context.issue('scale', acc, position, spring)

    rates = _rk4_stage_calls.emit(cx, model, qpos, qvel, act, time, derivative)
    assert next(calls, None) is None
    delta_pos, delta_vel, _ = _rk4_final_increment.emit(cx, *rates, model.opt.timestep)
    assert cx.instructions['DMA'] == 0
    sources = tuple(tile.slot for tile in inputs)
    outputs = tuple(tile.slot for tile in (*trace, delta_pos, delta_vel))
    ops, shapes = tuple(cx.ops), tuple(cx.shapes)
    cx.instructions['DMA'] += len(sources) + len(outputs)

    @nki.jit
    def kernel(qpos, qvel, time):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) if shape[-1] else None for shape in shapes]
        for index, arg in enumerate((qpos, qvel, time)):
            nisa.dma_copy(dst=slots[sources[index]], src=arg)
        _conv.execute_ops(slots, ops)
        result = []
        for slot in outputs:
            out = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=slots[slot])
            result.append(out)
        return tuple(result)

    return _conv.Kernel('spring_trace', FIELDS, (*FIELDS, 'delta_pos', 'delta_vel'), group,
                        cx.instructions, cx.peak, kernel, tuple(shapes[slot] for slot in sources))


def _reference(model, initial):
    data = mujoco.MjData(model)
    qpos, qvel, time = map(float, initial)
    data.qpos[0], data.qvel[0], data.time = qpos, qvel, time
    trace = []
    for weight in (0.5, 0.5, 1.0, None):
        trace.append((data.qpos[0], data.qvel[0], data.time))
        mujoco.mj_forward(model, data)
        if weight is not None:
            step = weight * model.opt.timestep
            data.qpos[0], data.qvel[0] = qpos + step * data.qvel[0], qvel + step * data.qacc[0]
            data.time = time + step
    mujoco.mj_resetData(model, data)
    data.qpos[0], data.qvel[0], data.time = qpos, qvel, time
    mujoco.mj_step(model, data)
    return (*np.asarray(trace).T, [data.qpos[0] - qpos], [data.qvel[0] - qvel])


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('nenv,qpos,qvel', [(1, 0.4, 0.), (7, 0., 1.), (129, 0.4, 1.)],
                         ids=['displaced', 'moving', 'mixed'])
def test_stage_reads_and_increment(nenv, qpos, qvel, level, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    mjm = mujoco.MjModel.from_xml_string(XML)
    group = (nenv + 127) // 128
    kernel = _wrapper(loader.put_model(mjm), group)
    lane = np.arange(nenv, dtype=np.float32)
    initial = (qpos * (1 - lane / 64), qvel * (1 - lane / 64), (lane + 1) / 8)
    args = tuple(np.pad(field, (0, 128 * group - nenv), constant_values=field[0]).reshape(128, group, 1, 1)
                 for field in initial)
    if level == 'nki':
        with _testing.simulator_only():
            actual = kernel.simulate_batch(*args)
    else:
        actual, _, _ = compile_program(kernel, args, tmp_path)
    refs = zip(*(_reference(mjm, row) for row in zip(*initial, strict=True)), strict=True)
    for name, rows, out, ref in zip((*FIELDS, 'qpos', 'qvel'), (4, 4, 4, 1, 1), actual, refs, strict=True):
        assert out.shape == (128, group, rows, 1)
        got = out.reshape(-1, rows)[:nenv]
        _testing.assert_kernel_fields('integrate_rk4', '*', {name: got}, {name: np.asarray(ref, np.float32)})
