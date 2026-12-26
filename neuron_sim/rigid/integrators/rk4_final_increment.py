"""Caller-context RK4 reduction of four already evaluated derivative stages."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="rk4_final_increment",
    summary="Reduce four evaluated RK4 derivative stages to timestep-scaled increments.",
    reference=(),
    kernel=("emit",),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


def _reduce(cx, rates, timestep):
    width = rates.shape[1]
    result = cx.temp(1, width)
    if width:
        cx.issue("scale", result, rates.rows(0, 1), 1 / 6)
        term = cx.temp(1, width)
        for stage, weight in enumerate((1 / 3, 1 / 3, 1 / 6), start=1):
            cx.issue("scale", term, rates.rows(stage, 1), weight)
            cx.issue("add", result, result, term)
        cx.release(term)
        cx.issue("scale", result, result, timestep)
    return result


def emit(cx, qvel, qacc, act_dot, timestep):
    """Return three caller-owned [128,G,1,width] tiles, including the timestep.

    Inputs have four stage rows and widths nv, nv, na. qvel contains tangent
    rates after any rotational correction; the position increment has width nv.
    An empty field is a zero-width logical tile and emits no instructions.
    """
    if qvel.shape[0] != 4 or qacc.shape != qvel.shape or act_dot.shape[0] != 4:
        raise ValueError("expected four stage rows with matching qvel/qacc widths")
    return tuple(_reduce(cx, rates, float(timestep)) for rates in (qvel, qacc, act_dot))
