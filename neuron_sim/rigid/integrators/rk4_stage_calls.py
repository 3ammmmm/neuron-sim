"""Emit the four RK4 derivative calls into a single resident context."""

from neuron_sim.ops.operator import Operator
from neuron_sim.rigid.integrators.rk4_stage_state import kernel as _rk4_stage_state
from neuron_sim.rigid.integrators.rk4_stage_time import kernel as _rk4_stage_time

OPERATOR = Operator(
    name="rk4_stage_calls",
    summary="Emit the four RK4 derivative calls and collect their rate rows in one resident context.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, model, qpos, qvel, act, time, derivative):
    """Return caller-owned four-row (position_rate, qacc, act_dot) tiles.

    derivative(cx, qpos, qvel, act, time, position_rate, qacc, act_dot)
    borrows the current stage inputs read-only and writes its three output
    rows in place. The position rate is in tangent coordinates.
    """
    rates = tuple(cx.temp(4, width) for width in (model.nv, model.nv, model.na))
    timestep = model.opt.timestep
    state = (qpos, qvel, act)
    for stage in range(4):
        clock = _rk4_stage_time.emit(cx, time, timestep, stage)
        rows = tuple(rate.rows(stage, 1) for rate in rates)
        derivative(cx, *state, clock, *rows)
        cx.release(clock)
        if stage:
            for tile in state:
                cx.release(tile)
        if stage < 3:
            step = timestep * (0.5 if stage < 2 else 1.0)
            position, velocity, activation, unused_time = _rk4_stage_state.emit(
                cx, model, qpos, qvel, act, time, *rows, step)
            cx.release(unused_time)
            state = (position, velocity, activation)
    return rates
