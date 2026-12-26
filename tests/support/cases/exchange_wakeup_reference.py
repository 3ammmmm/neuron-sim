"""Sample flexible loads at the old pose; only sleep_step commits rigid history."""

from typing import NamedTuple

import numpy as np

from neuron_sim.runtime.layout import field_shapes
from neuron_sim.solver.sleep.sleep_step.static import FIELDS
from neuron_sim.coupling.cable_rigid.cable_rigid_coupling import reference as cable_rigid_coupling
from neuron_sim.solver.sleep.sleep_step import reference as sleep_step
from neuron_sim.coupling.fem_rigid.fem_rigid_attachment.reference import fem_rigid_attachment
from neuron_sim.types import make_data_class

Batch = make_data_class(field.name for field in FIELDS)


class Nodes(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray


def empty_history(model, nenv, dtype):
    kinds = {'real': dtype, 'bool': bool, 'int': np.int32}
    fields = {field.name: np.full((nenv, *field_shapes(field, model)[0]), field.zero,
                                  kinds[field.kind]) for field in FIELDS}
    return Batch(nenv, dtype, **fields)


def exchange_step(model, data, nodes, kind, body, enabled):
    """Unit-mass nodes, mass-two bodies with isotropic inertia four, no gravity."""
    dtype = data.dtype
    velocity = np.where(data.sleeping[..., None], 0, data.qvel)
    zero = np.zeros_like(data.xpos)
    rigid = dict(xpos=data.xpos, xquat=data.xquat, body_velocity=velocity[..., :3],
                 omega=velocity[..., 3:], mass=dtype.type(2), inertia=4 * np.eye(3, dtype=dtype),
                 force=zero, torque=zero, body_fixed=True, dt=model.dt)
    flexible = dict(position=nodes.position, velocity=nodes.velocity, inv_mass=1,
                    external_force=np.zeros_like(nodes.position), stiffness=2, damping=0)
    if kind == 'cable':
        result = cable_rigid_coupling.run(
            **flexible, **rigid, edges=np.array([[0, 1]], np.int32), rest_length=1,
            rest_position=nodes.position, bending_stiffness=0, body_id=np.array([body, -1]),
            anchor=0, gravity=0, edge_valid=enabled[:, None])
        updated = result.cable
    elif kind == 'fem':
        reference = np.vstack((np.zeros(3, dtype), np.eye(3, dtype=dtype)))
        result = fem_rigid_attachment(
            **flexible, **rigid, reference=reference, tets=np.array([[0, 1, 2, 3]], np.int32),
            points=reference.mean(axis=0, keepdims=True), candidates=np.array([0]),
            body_id=np.array([body]), local_anchor=np.array([[0, .5, 0]], dtype),
            element_force=np.zeros((data.nenv, 1, 4, 3), dtype), valid=True, fixed=False,
            active=enabled[:, None])
        updated = result.nodal
    else:
        raise ValueError(kind)

    wrench = np.concatenate((result.body_force, result.body_torque), axis=-1)
    out = sleep_step.run(model, data.replace(xfrc_applied=wrench))
    if kind == 'cable':
        updated.position[:, 0] = out.xpos[:, body]
        updated.velocity[:, 0] = np.where(out.sleeping[:, body, None], 0, out.qvel[:, body, :3])
    return out, Nodes(updated.position, updated.velocity), wrench
