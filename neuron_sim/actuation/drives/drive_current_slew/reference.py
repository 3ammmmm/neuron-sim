"""DC motor winding response with asymmetric current slew limits."""

import numpy as np

from neuron_sim.actuation.drives.drive_slew import reference as drive_slew
from neuron_sim.actuation.drives.motor_current import reference as motor_current


def run(actuator_moment, qvel, voltage, previous, timestep, resistance, inductance,
        torque_constant, voltage_limit, current_limit, rise, fall, *, enabled=True,
        reset=False) -> motor_current.MotorCurrentResult:
    """Advance from the last actual current, with motor_current units and shapes.

    rise and fall are nonnegative A/s magnitudes broadcastable to (nenv, nu).
    enabled is a boolean per slot; reset is a boolean per environment. Both
    accept scalars. Disabled slots retain history but produce no output.
    Active reset clears history instead of advancing. Feed history back as
    previous. Zero timestep holds even an algebraic (zero inductance) winding.
    Clipping to the current range then the reachable interval projects onto
    their intersection since both contain the in-range previous current.
    """
    if previous.ndim != 2 or actuator_moment.shape[:-1] != previous.shape or voltage.shape != previous.shape:
        raise ValueError('inconsistent moment or voltage shape')
    enabled = np.broadcast_to(enabled, previous.shape)
    reset = np.broadcast_to(reset, (len(previous),))
    if enabled.dtype != np.bool_ or reset.dtype != np.bool_:
        raise ValueError('expected boolean enabled and reset')
    active = enabled & ~reset[:, None]
    moment = np.where(active[..., None], actuator_moment, 0)
    circuit = motor_current.run(moment, qvel, np.where(active, voltage, 0), np.where(active, previous, 0),
                                timestep, resistance, inductance, torque_constant, voltage_limit, current_limit)
    step = drive_slew.run(previous, circuit.current, timestep, rise, fall, -current_limit, current_limit,
                          enabled=enabled, reset=reset)
    current = np.where(active, step.ctrl, 0)
    force = torque_constant * current
    load = (moment.swapaxes(1, 2) @ force[..., None])[..., 0]
    return motor_current.MotorCurrentResult(circuit.actuator_velocity, circuit.voltage, current, force, load,
                                            circuit.voltage * current, resistance * current**2, step.history)
