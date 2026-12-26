"""Linear cross-section temperature profiles on directed cable chains."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cable.core.cable_anisotropic_bending import reference as cable_anisotropic_bending
from neuron_sim.cable.core.cable_bending_geometry.reference import _normalize


class CableThermalBend(NamedTuple):
    thermal_strain: np.ndarray
    gradient: np.ndarray
    thermal_curvature: np.ndarray
    reference_curvature: np.ndarray
    reference_change: np.ndarray
    curvature: np.ndarray
    moment: np.ndarray
    energy: np.ndarray
    node_force: np.ndarray
    frame_moment: np.ndarray
    node_moment: np.ndarray
    reaction_moment: np.ndarray
    hinge_valid: np.ndarray


def run(position, edges, frame, stiffness, reference_length, expansion, temperature_gradient,
        temperature_change=0, rest_curvature=0, previous_reference=None, fixed=False) -> CableThermalBend:
    """Evaluate a prescribed configuration, without axial loads or integration.

    Positions (m) are (nenv,nnode,3), edges static directed (nedge,2). Broadcast
    fields by node: two current orthogonal transverse world axes (2,3), world
    temperature gradient (3,) in K/m, principal EI (2,) in N m², cold and prior
    material curvatures (2,) in 1/m. Reference dual length (m), expansion (1/K),
    mean temperature rise (K) and rotational restraint are scalars per node.

    Fibre strain = centre strain - curvature dot offset. Mean heating therefore
    only changes axial strain. Reference fields persist even at inactive slots;
    pass the last reference_curvature for increments, never as the cold rest.
    Actual curvature is the two-axis bending tangent jump divided by reference length.
    moment is conjugate to the integrated principal curvatures (N m).

    Two equivalent load descriptions, not additive: node_force with the couple
    frame_moment on each rotating section, or pure node_moment (each outer
    force paired with its opposite at the hinge). reaction_moment balances the
    latter at fixed nodes. Forces use frozen frame axes as in two-axis bending.
    """
    edges = np.asarray(edges)
    shape = position.shape[:2]
    dtype = position.dtype

    def field(value, *tail):
        data = np.broadcast_to(np.asarray(value, dtype=dtype), (*shape, *tail))
        if not np.isfinite(data).all():
            raise ValueError('expected finite section data')
        return data

    length = field(reference_length)[..., None]
    if np.any(length <= 0):
        raise ValueError('expected positive reference length')
    fixed = np.broadcast_to(fixed, shape)
    if fixed.dtype != np.bool_:
        raise ValueError('expected boolean fixed mask')
    axes_input = field(frame, 2, 3)
    _, axes = _normalize(axes_input)
    gradient = np.sum(axes * field(temperature_gradient, 3)[..., None, :], axis=-1)
    alpha = field(expansion)
    strain = alpha * field(temperature_change)
    thermal = -alpha[..., None] * gradient
    cold = field(rest_curvature, 2)
    reference = cold + thermal
    previous = cold if previous_reference is None else field(previous_reference, 2)
    spring = field(stiffness, 2) / length
    natural = reference * length
    bend = cable_anisotropic_bending.assemble(position, edges, axes_input, spring, natural)
    moment = np.where(bend.hinge_valid[..., None], spring * (bend.curvature - natural), 0)

    start, end = edges.T
    arm = position[:, end] - position[:, start]
    incoming = np.cross(-arm, bend.force_start[:, end])
    outgoing = np.cross(arm, bend.force_end[:, start])
    frame_moment = np.zeros_like(position)
    frame_moment[:, end] -= incoming
    frame_moment[:, start] -= outgoing
    node_moment = frame_moment.copy()
    node_moment[:, start] += incoming
    node_moment[:, end] += outgoing
    reaction = np.where(fixed[..., None], -node_moment, 0)
    return CableThermalBend(strain, gradient, thermal, reference, reference - previous,
                            bend.curvature / length, moment, bend.energy, bend.node_force,
                            frame_moment, node_moment, reaction, bend.hinge_valid)
