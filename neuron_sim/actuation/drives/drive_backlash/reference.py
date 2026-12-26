"""Two-flank transmission backlash in actuator coordinates."""

from typing import NamedTuple

import numpy as np


class BacklashResult(NamedTuple):
    travel: np.ndarray
    deflection: np.ndarray
    side: np.ndarray
    actuator_force: np.ndarray
    input_force: np.ndarray
    qfrc_actuator: np.ndarray


def advance(input_pos, output_pos, input_vel, output_vel, side, gap, stiffness, damping,
            forcerange, actuator_moment, *, reset=False) -> BacklashResult:
    """Sample a frame and return side for the next frame, without mutating inputs.

    Positions and velocities are (nenv, nu) in the same transmission frame.
    gap is the half-width of free travel. gap, stiffness and damping are (nu,);
    forcerange (nu, 2) contains zero. All real arrays share float32 or float64.
    The output receives actuator_force; actuator_moment (nenv, nu, nv) maps
    output rates from qvel and its transpose sums forces on shared loads.

    Integer side (nenv, nu) records geometric engagement (-1, 0, +1), even
    when unloading clips the force to zero. At exact touch, approach engages,
    separation releases and rest retains only matching history. Boolean reset
    (scalar or per environment) clears history before sampling. A zero gap is
    a bilateral spring-damper; at coincidence velocity selects the flank,
    then history at rest.
    """
    dtype = input_pos.dtype
    nenv, nu = input_pos.shape
    if dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64')
    for field in (input_pos, output_pos, input_vel, output_vel):
        if field.shape != (nenv, nu) or field.dtype != dtype or not np.isfinite(field).all():
            raise ValueError('expected finite matching position and velocity arrays')
    if (actuator_moment.ndim != 3 or actuator_moment.shape[:2] != (nenv, nu)
            or actuator_moment.dtype != dtype or not np.isfinite(actuator_moment).all()):
        raise ValueError('expected finite (nenv, nu, nv) actuator_moment in input precision')
    for parameter in (gap, stiffness, damping):
        if (parameter.shape != (nu,) or parameter.dtype != dtype or not np.isfinite(parameter).all()
                or np.any(parameter < 0)):
            raise ValueError('expected finite nonnegative (nu,) parameters in input precision')
    if (forcerange.shape != (nu, 2) or forcerange.dtype != dtype or not np.isfinite(forcerange).all()
            or np.any(forcerange[:, 0] > 0) or np.any(forcerange[:, 1] < 0)):
        raise ValueError('expected finite (nu, 2) force ranges containing zero in input precision')
    if (side.shape != (nenv, nu) or not np.issubdtype(side.dtype, np.integer)
            or np.any((side < -1) | (side > 1))):
        raise ValueError('expected integer engagement sides -1, 0, 1')
    reset = np.broadcast_to(reset, (nenv,))
    if reset.dtype != np.bool_:
        raise ValueError('expected boolean reset')

    previous = np.where(reset[:, None], 0, side)
    offset = input_pos - output_pos
    rate = input_vel - output_vel
    travel = np.clip(offset, -gap, gap)
    deflection = offset - travel
    flank = np.sign(offset)
    touching = (flank * rate > 0) | ((rate == 0) & (previous == flank))
    engaged = (np.abs(offset) > gap) | ((np.abs(offset) == gap) & touching)
    coincident = (gap == 0) & (offset == 0)
    next_side = np.where(coincident, np.where(rate == 0, previous, np.sign(rate)),
                         np.where(engaged, flank, 0)).astype(np.int8)

    effort = stiffness * deflection + damping * rate
    transmitted = np.where((gap == 0) | (next_side * effort > 0), effort, 0)
    force = np.clip(transmitted, *forcerange.T)
    load = (actuator_moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    return BacklashResult(travel, deflection, next_side, force, -force, load)
