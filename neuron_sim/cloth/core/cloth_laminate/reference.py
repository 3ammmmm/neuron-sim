"""Layered orthotropic triangles with integrated edge curvature."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.core.cloth_crease_history.reference import _geometry as _hinge_geometry
from neuron_sim.cloth.core.cloth_hinge_bending.reference import _principal
from neuron_sim.cloth.core.surface_green_strain import surface_green_strain
from neuron_sim.cloth.core.surface_triangle_deformation.reference import surface_triangle_deformation


class Laminate(NamedTuple):
    membrane: np.ndarray
    coupling: np.ndarray
    bending: np.ndarray
    layer_force: np.ndarray
    layer_moment: np.ndarray
    layer_energy: np.ndarray


class ClothLaminate(NamedTuple):
    strain: np.ndarray
    curvature: np.ndarray
    response: Laminate
    energy: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    valid: np.ndarray


def laminate_response(strain, curvature, thickness, offset, angle, warp, weft, shear, active=True):
    """Integrate E + z K, both in engineering order (11,22,2*12), per reference area.

    Strain and curvature have shape (...,3). Layer parameters broadcast to
    (...,layers), including a final singleton for a per-face single layer.
    Offset is the signed layer centre along the oriented face normal. Order
    is arbitrary: reversing the physical stack negates offsets, not angles.
    Warp turns from axis 1 toward axis 2 by angle radians; weft is +pi/2
    from warp. Moduli act on warp, weft and engineering shear independently.
    Returns summed A,B,D matrices and individual N,M,energy in input order.
    """
    if strain.shape != curvature.shape or strain.shape[-1:] != (3,):
        raise ValueError('expected matching engineering vectors (..., 3)')
    if strain.dtype not in (np.float32, np.float64) or strain.dtype != curvature.dtype:
        raise TypeError('expected matching float32 or float64 strains')
    if np.asarray(active).dtype != np.bool_:
        raise TypeError('expected boolean layer activity')
    values = [np.asarray(value, dtype=strain.dtype) for value in (thickness, offset, angle, warp, weft, shear)]
    base = strain.shape[:-1]
    shape = np.broadcast_shapes(base + (1,), np.shape(active), *(value.shape for value in values))
    if shape[:-1] != base:
        raise ValueError('unexpected layer dimensions')
    enabled = np.broadcast_to(active, shape)
    depth, centre, radians, along, across, twist = (np.where(enabled, value, 0) for value in values)
    moduli = np.stack((along, across, twist), axis=-1)
    if np.any(depth < 0) or np.any(moduli < 0):
        raise ValueError('expected nonnegative thickness and moduli')
    cosine, sine = np.cos(radians), np.sin(radians)
    product = cosine * sine
    rotation = np.stack((cosine**2, sine**2, product, sine**2, cosine**2, -product,
                         -2 * product, 2 * product, cosine**2 - sine**2), axis=-1).reshape(*shape, 3, 3)
    membrane = rotation.swapaxes(-1, -2) @ ((depth[..., None] * moduli)[..., None] * rotation)
    coupling = centre[..., None, None] * membrane
    bending = (centre**2 + depth**2 / 12)[..., None, None] * membrane
    mid = strain[..., None, :, None]
    bend = curvature[..., None, :, None]
    force = (membrane @ mid + coupling @ bend)[..., 0]
    moment = (coupling @ mid + bending @ bend)[..., 0]
    energy = 0.5 * np.sum(force * mid[..., 0] + moment * bend[..., 0], axis=-1)
    return Laminate(membrane.sum(-3), coupling.sum(-3), bending.sum(-3), force, moment, energy)


def _interior_edges(faces):
    owners = {}
    hinges, pairs = [], []
    for index, face in enumerate(faces.tolist()):
        if len(set(face)) != 3:
            continue
        for corner in range(3):
            start, end, tip = face[corner:] + face[:corner]
            key = tuple(sorted((start, end)))
            if key not in owners:
                owners[key] = (index, start, tip)
                continue
            other, origin, opposite = owners[key]
            if origin != end:
                raise ValueError('expected consistently oriented manifold edges')
            hinges.append((end, start, opposite, tip))
            pairs.append((other, index))
            owners[key] = (other, None, opposite)
    return np.asarray(hinges, dtype=int).reshape(-1, 4), np.asarray(pairs, dtype=int).reshape(-1, 2)


def cloth_laminate(reference, current, faces, thickness, offset, angle, warp, weft, shear, active=True, fixed=False):
    """Evaluate a consistently wound mesh (V,3), (E,V,3), (F,3).

    The reference frame follows edge 01 and points toward vertex 2.
    Each interior edge contributes L * wrapped(angle - rest) / (2 area)
    times the transverse unit dyad to each face. Positive angle rotates
    the first normal to the second about the first face's directed edge.
    Boundary and collapsed hinges contribute no curvature. A collapsed
    current face retains its Green strain; invalid reference faces give zero.
    Layer data broadcast to (E,F,L); fixed broadcasts to (E,V). Node force
    excludes support reactions. Energy is per face, including reference area.
    """
    if current.ndim != 3 or current.shape[-1] != 3 or reference.shape != current.shape[1:]:
        raise ValueError('expected reference (V,3) and current (E,V,3)')
    faces = np.asarray(faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('expected integer faces (F,3)')
    if np.any(faces < 0) or np.any(faces >= len(reference)):
        raise IndexError('face vertex out of bounds')
    fixed = np.broadcast_to(fixed, current.shape[:2])
    if fixed.dtype != np.bool_:
        raise TypeError('expected boolean fixed nodes')
    rest = reference[faces]
    mapping = surface_triangle_deformation(rest, current[:, faces])
    green = surface_green_strain(mapping.gradient, mapping.valid)
    strain = np.stack((green[..., 0, 0], green[..., 1, 1], 2 * green[..., 0, 1]), axis=-1)
    basis = surface_triangle_deformation(rest, rest)
    area = np.where(basis.valid, basis.reference_area, 0)
    hinges, pairs = _interior_edges(faces)
    initial, _, rest_valid = _hinge_geometry(reference[None, hinges])
    moved, derivative, valid = _hinge_geometry(current[:, hinges])
    valid &= rest_valid & basis.valid[pairs].all(axis=-1)
    change = np.where(valid, _principal(moved - initial), 0)
    edge = reference[hinges[:, 1]] - reference[hinges[:, 0]]
    length = np.linalg.norm(edge, axis=-1)
    unit = edge / np.where(rest_valid[0], length, 1)[:, None]
    first, second = np.moveaxis((unit[:, None, None, :] @ basis.gradient[pairs])[..., 0, :], -1, 0)
    dyad = np.stack((second**2, first**2, -2 * first * second), axis=-1)
    weight = length[:, None] / (2 * np.where(basis.valid, area, 1)[pairs])
    mode = weight[..., None] * dyad
    curvature = np.zeros_like(strain)
    np.add.at(curvature, (slice(None), pairs), change[..., None, None] * mode)
    response = laminate_response(strain, curvature, thickness, offset, angle, warp, weft, shear, active)
    energy = area * response.layer_energy.sum(axis=-1)
    stress = area[:, None] * response.layer_force.sum(axis=-2)
    tensor = stress[..., [0, 2, 2, 1]].reshape(*strain.shape[:-1], 2, 2)
    shape_grad = surface_triangle_deformation(rest, np.broadcast_to(np.eye(3, dtype=current.dtype), rest.shape))
    face_force = -shape_grad.gradient @ (mapping.gradient @ tensor).swapaxes(-1, -2)
    moment = area[:, None] * response.layer_moment.sum(axis=-2)
    torque = np.sum(moment[:, pairs] * mode, axis=(-2, -1))
    hinge_force = -np.where(valid, torque, 0)[..., None, None] * derivative
    node_force = np.zeros_like(current)
    np.add.at(node_force, (slice(None), faces), face_force)
    np.add.at(node_force, (slice(None), hinges), hinge_force)
    reaction = np.where(fixed[..., None], -node_force, 0)
    return ClothLaminate(strain, curvature, response, energy, node_force, reaction, mapping.valid)
