"""Emit the two RK4 midpoint positions without advancing the step-start state."""

from neuron_sim.ops.operator import Operator
from neuron_sim.rigid.integrators.rk4_stage_state import kernel as _rk4_stage_state

OPERATOR = Operator(
    name="rk4_stage3_position",
    summary="Emit the two RK4 midpoint positions from step-start state and position rates.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=True,
)


def emit(cx, model, qpos, qvel, act, time, position_rates, qacc, act_dot):
    """Return resident X[1].qpos and X[2].qpos; derivative row j belongs to X[j].

    The caller supplies step-start state and already rotation-corrected position
    rates, retains all inputs and owns both returned tiles.
    """
    positions = []
    for stage in (1, 2):
        rates = (bank.rows(stage - 1, 1) for bank in (position_rates, qacc, act_dot))
        position, velocity, activation, clock = _rk4_stage_state.emit(
            cx, model, qpos, qvel, act, time, *rates, model.opt.timestep * 0.5)
        positions.append(position)
        for unused in (velocity, activation, clock):
            cx.release(unused)
    return tuple(positions)
