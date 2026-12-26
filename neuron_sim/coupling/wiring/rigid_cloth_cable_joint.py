"""Velocity joints of model bodies, cloth triangles and cable segments before each step of the joined cloth-cable link.

A row of ``bindings`` (joint, 6) names one model body, three cloth node slots (as the cloth state lays them out)
and two flat cable node slots (cable * capacity + node) that bound one cable segment; ``local_anchor`` is the
joint's offset from the body's centre of mass in the body frame. The bodies are taken as the coming step starts
(see ``_rigid``), the cloth from its current state and the cable from the committed snapshot. The operator's
impulses become loads of the coming step: on the cloth through ``cloth_applied_force``, on the cable through the
nodal loads of its bound frame and on the bodies through ``xfrc_applied`` (the term's contribution of the
previous step, kept as the link's ``cloth_cable_joint_load``, is replaced), each over the model timestep. The
cloth inverse masses come from the cloth ``mass``, the cable ones from the bound frame; fixed nodes, empty slots
and massless nodes take no impulse.

The bodies are taken as the rigid_fem_cable_joint term takes them (``rigid_fem_cable_joint._bodies``): the anchors
are measured from the model's centre of mass (``body_ipos``), so under a centre-of-mass pass (any
``ns.randomize.Options``, ``ns.rigid.Options(body_override=True)``) the operator sees the velocity of the model's
centre of mass on each body and its moments are carried back to the record centre of mass before they go into
``xfrc_applied``; with body records the body inverse masses and world inverse inertias are each environment's
records and the constants ``body_inv_mass`` and ``inv_inertia`` are not used.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined, _rigid, rigid_fem_cable_joint
from neuron_sim.runtime.layout import FieldSpec

LOAD = 'cloth_cable_joint_load'


def state(sim, constants):
    """The body load the term keeps between steps."""
    return (FieldSpec(LOAD, (sim._model.nbody, 6), 'real', 'coupling', LOAD),), \
        {LOAD: np.zeros((sim._data.nenv, sim._model.nbody, 6), sim._data.dtype)}


def entry(sim, xfrc_applied, previous, device, *, bindings, local_anchor, weights, coordinate, body_inv_mass,
          inv_inertia, compliance=0, iterations=1):
    snapshot = _joined.committed(sim)
    bindings = np.asarray(bindings)
    if bindings.ndim != 2 or bindings.shape[1] != 6:
        raise ValueError('rigid_cloth_cable_joint: expected (joint, 6) bindings')
    _joined.check_slots('rigid_cloth_cable_joint', snapshot, bindings[:, 4:])
    bad = _joined.diverged(sim)
    cloth = sim.solver('cloth').read('velocity', 'mass', 'fixed', 'count', 'position')
    applied = _joined.cloth_force(sim, 'rigid_cloth_cable_joint')
    dtype = cloth['velocity'].dtype
    dt = dtype.type(sim._model.opt.timestep)
    if bad.all():
        # every cable diverged: the term's load of the previous step is taken out and none is added
        none = np.zeros((*xfrc_applied.shape[:-1], 3), dtype)
        total, load = _rigid.applied(xfrc_applied, np.asarray(previous, xfrc_applied.dtype), none, none, dt)
        return {'xfrc_applied': total, 'load': load, 'result': None}
    fed = _joined.stand_in(snapshot, bad)
    body, arm = rigid_fem_cable_joint._bodies(sim, body_inv_mass, inv_inertia, dtype)
    body_mass, body_inertia = body.inv_mass, body.inv_inertia
    inverse = _joined.flat(_joined.inverse_mass(sim, fed)).astype(dtype)
    cable_fixed = _joined.flat(fed['fixed']) | ~_joined.live(fed) | (inverse <= 0) | bad[:, None]
    cloth_fixed = cloth['fixed'] | ~_joined.cloth_present(cloth) | (cloth['mass'] <= 0)
    cloth_inverse = np.where(cloth_fixed, 0, 1 / np.where(cloth_fixed, 1, cloth['mass'])).astype(dtype)
    result = ops.run('rigid_cloth_cable_joint', np.asarray(body.velocity, dtype), np.asarray(body.omega, dtype),
                     np.asarray(body.xquat, dtype), body_mass, body_inertia, cloth['velocity'], cloth_inverse,
                     _joined.flat(fed['velocity']).astype(dtype), np.where(cable_fixed, 0, inverse).astype(dtype),
                     bindings, np.asarray(local_anchor, dtype), np.asarray(weights, dtype),
                     np.asarray(coordinate, dtype), compliance=compliance, iterations=iterations, device=device)
    cloth_force = np.where(cloth_fixed[..., None], 0, np.asarray(result.cloth_impulse, dtype) / dt)
    sim.solver('cloth').write(cloth_applied_force=applied + _joined.keep(cloth_force, 0, bad).astype(applied.dtype))
    force = np.where(cable_fixed[..., None], 0, np.asarray(result.cable_impulse, dtype) / dt)
    _joined.load(sim, snapshot, force.reshape(snapshot['position'].shape))
    # an environment whose cable diverged puts no load on its bodies
    impulse = _joined.keep(result.body_impulse, 0, bad)
    angular = _joined.keep(np.asarray(result.angular_impulse, dtype), 0, bad)
    if arm is not None:
        # The moments are about the model's centre of mass; xfrc_applied acts at the record one (xipos).
        angular = angular + np.cross(arm, np.asarray(impulse, dtype))
    total, load = _rigid.applied(xfrc_applied, np.asarray(previous, xfrc_applied.dtype), impulse, angular, dt)
    return {'xfrc_applied': total, 'load': load, 'result': result}
