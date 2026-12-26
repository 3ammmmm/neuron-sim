"""One scalar drive per actuator output; all dynamic fields are environment first.

Optional Model.pd_orientation maps each world XYZ rotation task to three
distinct output slots. Their moment rows are the world angular Jacobian.
Optional pd_speed, pd_drive, pd_brake tables are (nout, nk) in output order.
"""

import numpy as np

from neuron_sim.types import Binding

STAGES = ("mj_fwdPosition", "mj_fwdVelocity")
HISTORY = ("pd_last_error", "pd_last_target_velocity", "pd_last_force")
BINDING = Binding(
    "implicit_pd_step",
    reads=("qvel", "actuator_length", "actuator_moment", "mass_response", "pd_xquat", "pd_target_xquat",
           "pd_target_length", "pd_target_velocity", "pd_kp", "pd_kd", "pd_selected", "pd_enabled",
           "actuator_force", *HISTORY),
    writes=("actuator_force", "qfrc_actuator", "pd_valid", *HISTORY),
)


def orientation(m):
    slots = m.arrays.get("pd_orientation", np.empty((0, 3), dtype=np.int32))
    if (slots.ndim != 2 or slots.shape[1] != 3 or slots.dtype.kind not in "iu"
            or np.any(slots < 0) or np.any(slots >= m.nout) or np.unique(slots).size != slots.size):
        raise ValueError("pd_orientation requires disjoint XYZ output triples")
    return slots


def fields(m):
    """Return (tail shape, dtype) for each port, excluding the environment axis."""
    quat = (len(orientation(m)), 4)
    shapes = dict(qvel=(m.nv,), qfrc_actuator=(m.nv,), actuator_moment=(m.nout, m.nv),
                  mass_response=(m.nv, m.nv), pd_xquat=quat, pd_target_xquat=quat)
    masks = ("pd_selected", "pd_enabled", "pd_valid")
    return {name: (shapes.get(name, (m.nout,)), np.bool_ if name in masks else m.dtype)
            for name in dict.fromkeys(BINDING.reads + BINDING.writes)}
