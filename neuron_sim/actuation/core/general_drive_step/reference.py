"""Evaluate current forces and commit drive history once, without stepping mechanics."""

import numpy as np

from neuron_sim.actuation.core.actuation.static import tables
from neuron_sim.actuation.core.general_drive_step.static import BINDING as BINDING
from neuron_sim.actuation.core.general_drive_step.static import scalar_view
from neuron_sim.actuation.core.actuation import reference as actuation
from neuron_sim.actuation.drives.dual_chamber_drive import reference as dual_chamber_drive
from neuron_sim.rigid.integrators.rk4_finish_act import rk4_finish_act
from neuron_sim.types import Data, DisableBit, Model


def run(m: Model, d: Data) -> Data:
    """Feed returned act into the next frame. Pressure act_dot is the mean rate over this frame."""
    m = m.cast(d.dtype)
    mixed = hasattr(m, 'chamber_id')
    scalar = scalar_view(m) if mixed else m
    current = actuation.run(scalar, d)
    if not m.na or m.opt.disableflags & DisableBit.ACTUATION:
        return current.replace(act=d.act.copy())

    timestep = d.dtype.type(m.opt.timestep)
    rate = current.act_dot
    if mixed:
        ids = m.chamber_id
        start = m.actuator_actadr[ids]
        pairs = start[:, None] + np.arange(2)
        out = m.actuator_outadr[ids]
        pressure = d.act[:, pairs]
        chamber = dual_chamber_drive.run(
            pressure, rate[:, start], m.chamber_supply, m.chamber_return,
            d.actuator_length[:, out], d.actuator_velocity[:, out], d.actuator_moment[:, out],
            m.chamber_area, m.chamber_volume0, m.chamber_bulk, m.chamber_valve, m.chamber_leak,
            m.chamber_bounds, timestep, m.chamber_substeps, enabled=~tables(scalar)['disabled'][ids])
        force_input = d.act.copy()
        force_input[:, start] = chamber.actuator_force
        current = actuation.run(scalar, d.replace(act=force_input))
        rate[:, pairs] = 0

    history = rk4_finish_act(scalar, d.act, timestep * rate)
    if mixed:
        history[:, pairs] = chamber.pressure
        rate[:, pairs] = (chamber.pressure - pressure) / timestep
    return current.replace(act=history, act_dot=rate)
