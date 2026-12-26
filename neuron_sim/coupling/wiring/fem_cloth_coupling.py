"""Ties between FEM and cloth material points before each step of the fem-cloth link.

The ties update the velocities of both meshes; the link's two advances then move them. The operator wants the
current world normal of every tie: it is the normal of the tie's cloth triangle (cloth_nodes) at the current
cloth positions, taken on every step, so the normal and tangent split follows the meshes as they turn. The
cloth inverse masses come from the link's own ``cloth_mass`` (zero for fixed nodes and empty slots).

An environment that holds a non-finite position or velocity on a FEM or cloth node of one of its active ties (a
row one of the advances let diverge) is not tied: the operator sees a finite stand-in for the row, and both
meshes of the row keep their velocities. The other environments are tied as usual; when every environment is
such a row the term does not run.
"""

import numpy as np

from neuron_sim import ops
from neuron_sim.coupling.wiring import _joined


def normals(cloth_position, cloth_nodes):
    """(env, tie, 3) normals of the cloth triangles named by ``cloth_nodes`` (tie, 3), not unit length."""
    corners = cloth_position[:, np.asarray(cloth_nodes)]
    return np.cross(corners[:, :, 1] - corners[:, :, 0], corners[:, :, 2] - corners[:, :, 0])


def inverse_mass(mass, fixed):
    """(env, node) inverse masses: zero where the node is fixed or has no mass."""
    free = ~fixed & (mass > 0)
    return np.where(free, 1 / np.where(free, mass, 1), 0).astype(mass.dtype)


def diverged(fem_position, fem_velocity, cloth_position, cloth_velocity, fem_nodes, cloth_nodes, active=True):
    """(env,) bool: the rows with a non-finite position or velocity on a FEM node of ``fem_nodes`` (tie, 3 or 4) or a
    cloth node of ``cloth_nodes`` (tie, 3) of a tie that ``active`` (broadcast to (env, tie)) switches on."""
    fem_nodes, cloth_nodes = np.asarray(fem_nodes), np.asarray(cloth_nodes)
    nenv = len(fem_position)
    active = np.broadcast_to(np.asarray(active, bool), (nenv, len(fem_nodes)))

    def finite(position, velocity, nodes):
        good = np.isfinite(position).all(axis=-1) & np.isfinite(velocity).all(axis=-1)
        corners = good[:, nodes.clip(0, good.shape[1] - 1)].all(axis=-1)
        return (corners | ~active).all(axis=1)

    return ~(finite(fem_position, fem_velocity, fem_nodes) & finite(cloth_position, cloth_velocity, cloth_nodes))


def entry(fem_position, fem_velocity, fem_inv_mass, fem_fixed, cloth_position, cloth_velocity, cloth_mass,
          cloth_fixed, sim, device, *, cloth_nodes, **constants):
    from neuron_sim.coupling.deformable import step_fem_cloth

    dt = fem_position.dtype.type(sim._model.opt.timestep)
    bad = diverged(fem_position, fem_velocity, cloth_position, cloth_velocity, constants['fem_nodes'], cloth_nodes,
                   constants.get('active', True))
    if bad.all():
        return None

    def fed(value):
        return _joined.stand_in(value, bad)

    cloth_fed = fed(cloth_position)
    result = ops.run('fem_cloth_coupling', fem_position=fed(fem_position), fem_velocity=fed(fem_velocity),
                     cloth_position=cloth_fed, cloth_velocity=fed(cloth_velocity), fem_inv_mass=fem_inv_mass,
                     cloth_inv_mass=inverse_mass(cloth_mass, cloth_fixed), cloth_nodes=cloth_nodes,
                     normal=normals(cloth_fed, cloth_nodes), dt=dt, fem_fixed=fem_fixed,
                     cloth_fixed=cloth_fixed, device=device, **constants)
    # a held row is given back exactly as it is, which set_load accepts even where it is not finite
    step_fem_cloth.set_load(sim, 'fem', velocity=_joined.keep(np.asarray(result.fem.velocity), fem_velocity, bad))
    step_fem_cloth.set_load(sim, 'cloth',
                            velocity=_joined.keep(np.asarray(result.cloth.velocity), cloth_velocity, bad))
    return result
