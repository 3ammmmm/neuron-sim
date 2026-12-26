"""Substep traces for compliant tetrahedron-to-rigid links, in world coordinates."""

from typing import NamedTuple

import numpy as np

from neuron_sim.coupling.fem_rigid.fem_rigid_exchange.static import ExchangeData
from neuron_sim.primitives.vector_math import reference as _math
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import reference as fem_rigid_exchange
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.fem.core.fem_elastic_step.reference import fem_elastic_step
from neuron_sim.fem.core.fem_nodal_step.reference import fem_nodal_step


class Dynamics(NamedTuple):
    reference: np.ndarray
    material: tuple
    acceleration: np.ndarray
    mass: np.ndarray
    inertia: np.ndarray
    force: np.ndarray
    torque: np.ndarray


class Transfer(NamedTuple):
    node_work: np.ndarray
    anchor_work: np.ndarray
    node_impulse: np.ndarray
    body_impulse: np.ndarray
    angular_impulse: np.ndarray


class Sample(NamedTuple):
    frame: int
    time: float
    dt: float
    entry: ExchangeData
    end: ExchangeData
    increment: Transfer
    cumulative: Transfer


def _advance(model, entry, dynamics, dt):
    base = fem_elastic_step(dynamics.reference, model.tets, entry.position, entry.velocity, *dynamics.material,
                            dynamics.acceleration, True, entry.fixed, dt)
    nodes = fem_nodal_step(model.tets, base.elastic_force + base.viscous.element_force, True,
                           base.mass_load.nodal_load + entry.node_force, base.mass_load.inv_mass,
                           entry.fixed, entry.position, entry.velocity, dt)
    rigid = maximal_free_motion.run(entry.xpos, entry.xquat, entry.body_velocity, entry.omega,
                                    dynamics.mass, dynamics.inertia, dynamics.force + entry.body_force,
                                    dynamics.torque + entry.body_torque, 0, dt, entry.body_fixed)
    return entry.replace(position=nodes.position, velocity=nodes.velocity, xpos=rigid.xpos, xquat=rigid.xquat,
                         body_velocity=rigid.velocity, omega=rigid.omega)


def _transfer(model, entry, end, dt):
    bodies = model.body_id
    anchor = end.xpos[:, bodies] + _math.rotate(model.local_anchor, end.xquat[:, bodies])
    return Transfer((entry.node_force * (end.position - entry.position)).sum(axis=-1),
                    (-entry.point_force * (anchor - entry.anchor_position)).sum(axis=-1),
                    entry.node_force * dt, entry.body_force * dt, entry.body_torque * dt)


def interface_trajectory(model, initial, dynamics, frames):
    """Yield left-sampled loads and cumulative transfers for frames of (dt, active) pairs.

    Only the motion fields of end are advanced. Exchange outputs belong to entry;
    neither the material predictor nor any previous force is committed twice.
    """
    state = initial
    time = 0.0
    total = None
    for frame, steps in enumerate(frames):
        for duration, active in steps:
            dt = np.dtype(model.dtype).type(duration)
            entry = fem_rigid_exchange.run(model, state.replace(active=active))
            end = _advance(model, entry, dynamics, dt)
            increment = _transfer(model, entry, end, dt)
            total = increment if total is None else Transfer(*(old + new for old, new in zip(
                total, increment, strict=True)))
            yield Sample(frame, time, dt, entry, end, increment, total)
            time += float(dt)
            state = end
