"""Joint end-state feedback and one force submission, without integration."""

import numpy as np

from neuron_sim.actuation.core.actuation.static import tables
from neuron_sim.actuation.pd.implicit_pd_loaded_step.static import BINDING as BINDING
from neuron_sim.actuation.pd.implicit_pd_loaded_step.static import fields
from neuron_sim.actuation.pd.implicit_pd_step.static import orientation
from neuron_sim.actuation.pd.implicit_orientation_pd import reference as implicit_orientation_pd
from neuron_sim.actuation.drives.motor_envelope import reference as motor_envelope
from neuron_sim.actuation.pd.task_position_pd import reference as task_position_pd
from neuron_sim.types import Data, DisableBit, Model


def run(m: Model, d: Data) -> Data:
    """Replace selected drives. Unselected forces are held loads, not old PD targets.

    qfrc_applied affects only the free velocity prediction. Dynamics adds it
    once alongside qfrc_actuator. The motor envelope uses actual shaft speed,
    not the predicted velocity.
    """
    m = m.cast(d.dtype)
    for name, (shape, dtype) in fields(m).items():
        value = getattr(d, name)
        if value.shape != (d.nenv, *shape) or value.dtype != dtype:
            raise ValueError(f"Invalid shape or dtype for {name}")
    groups = tables(m)
    disabled = np.zeros(m.nout, bool)
    disabled[m.actuator_outadr[groups["disabled"]]] = True
    if m.opt.disableflags & DisableBit.ACTUATION:
        disabled[:] = True
    selected = d.pd_selected
    active = selected & d.pd_enabled & ~disabled
    held = np.where(~selected & ~disabled, d.actuator_force, 0)
    mobile = d.mass_response.diagonal(axis1=1, axis2=2) > 0
    used = active | (held != 0)
    moment = np.where(mobile[:, None, :] & used[..., None], d.actuator_moment, 0)
    jac = np.where(active[..., None], moment, 0)
    error = d.pd_target_length - d.actuator_length
    for task, slots in enumerate(orientation(m)):
        error[:, slots] = implicit_orientation_pd._world_error(d.pd_xquat[:, task], d.pd_target_xquat[:, task])

    def project(force):
        return (moment.swapaxes(1, 2) @ force[..., None])[..., 0]

    free_load = project(held) + d.qfrc_applied
    velocity = d.qvel + m.opt.timestep * (d.mass_response @ free_load[..., None])[..., 0]
    padding = -m.nout % 3
    count = (m.nout + padding) // 3

    def triples(value):
        padded = np.pad(np.where(active, value, 0), ((0, 0), (0, padding)))
        return padded.reshape(d.nenv, count, 3)

    rows = np.pad(jac, ((0, 0), (0, padding), (0, 0))).reshape(d.nenv, count, 3, m.nv)
    raw, _, _, _, valid = task_position_pd.step(
        0, rows.swapaxes(2, 3), velocity, d.mass_response, triples(error), triples(d.pd_target_velocity),
        triples(d.pd_kp), triples(d.pd_kd), m.opt.timestep,
    )
    valid = valid.reshape(d.nenv, count * 3)[:, :m.nout]
    force = raw.reshape(d.nenv, count * 3)[:, :m.nout].copy()
    limited = groups["force_limit"]
    slots = m.actuator_outadr[limited]
    force[:, slots] = np.clip(force[:, slots], *m.actuator_forcerange[limited].T)
    curves = ("pd_speed", "pd_drive", "pd_brake")
    if any(name in m.arrays for name in curves):
        if not all(name in m.arrays for name in curves):
            raise ValueError("Expected pd_speed, pd_drive and pd_brake together")
        force = motor_envelope.run(jac, d.qvel, force, m.pd_speed, m.pd_drive, m.pd_brake, valid).actuator_force
    force = np.where(valid, force, held)
    total = project(force)
    joints = groups["joint_limit"]
    dofs = m.jnt_dofadr[joints]
    driven = np.any((moment[:, :, dofs] != 0) & (valid | (held != 0))[..., None], axis=1)
    total[:, dofs] = np.where(driven, np.clip(total[:, dofs], *m.jnt_actfrcrange[joints].T), 0)
    return d.replace(actuator_force=force, qfrc_actuator=np.where(mobile, total, 0), pd_valid=valid,
                     pd_last_error=np.where(valid, error, d.pd_last_error),
                     pd_last_target_velocity=np.where(valid, d.pd_target_velocity, d.pd_last_target_velocity),
                     pd_last_force=np.where(valid, force, d.pd_last_force))
