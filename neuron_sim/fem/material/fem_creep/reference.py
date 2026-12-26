"""Small-strain isotropic elasticity with linear deviatoric creep."""

from typing import NamedTuple

import numpy as np

from neuron_sim.fem.material.fem_element_force.reference import fem_element_force
from neuron_sim.fem.core.fem_tet_deformation import run as tet_gradients


class FemCreep(NamedTuple):
    creep_strain: np.ndarray
    elastic_strain: np.ndarray
    stress: np.ndarray
    dissipation: np.ndarray
    element_force: np.ndarray
    nodal_force: np.ndarray


def _dev(tensor):
    diagonal = np.diagonal(tensor, axis1=-2, axis2=-1)
    mean = diagonal.mean(axis=-1)
    spherical = np.all(diagonal == diagonal[..., :1], axis=-1)
    mean = np.where(spherical, diagonal[..., 0], mean)
    return tensor - mean[..., None, None] * np.eye(3, dtype=tensor.dtype)


def fem_creep(reference, tets, current, creep_strain, bulk, shear, mobility, dt, substeps, valid=True) -> FemCreep:
    """Advance one frame at fixed strain sym(grad_X(current - reference)).

    Pass the returned symmetric traceless creep_strain (env, tet, 3, 3)
    to the next frame. Bulk modulus, shear modulus and creep mobility are
    nonnegative (tet,) arrays in the coordinates' precision. Each explicit
    Euler substep advances C by (dt/substeps) mobility dev(stress), where
    stress = bulk tr(E) I + 2 shear dev(E), E = strain - C. Choose steps
    with 2 shear mobility dt/substeps <= 1 for monotonic relaxation.

    Dissipation (env, tet) sums V0 dev(stress):dC using pre-update stress.
    Strain, stress and forces use the final history. In small strain the
    stress acts directly on reference shape gradients. False valid slots
    freeze history and return zero response; zero mobility retains elasticity.
    """
    if current.ndim != 3 or current.shape[1:] != reference.shape or current.dtype != reference.dtype:
        raise ValueError('expected current (env, node, 3) matching reference coordinates')
    shape = (len(current), len(tets))
    if creep_strain.shape != (*shape, 3, 3):
        raise ValueError('expected creep strain (env, tet, 3, 3)')
    valid = np.broadcast_to(valid, shape)
    if valid.dtype != np.bool_:
        raise TypeError('expected boolean validity')
    if not isinstance(substeps, (int, np.integer)) or isinstance(substeps, bool) or substeps < 1:
        raise ValueError('expected positive integer substeps')
    if not np.isscalar(dt) or not np.isfinite(dt) or dt < 0:
        raise ValueError('expected finite nonnegative dt')
    used = valid.any(axis=0)
    for field in (bulk, shear, mobility):
        if field.shape != (len(tets),):
            raise ValueError('expected material parameters (tet,)')
        if field.dtype != current.dtype or creep_strain.dtype != current.dtype:
            raise TypeError('history and materials must match coordinate dtype')
        if not np.all(np.isfinite(field[used]) & (field[used] >= 0)):
            raise ValueError('expected finite nonnegative material parameters')

    gradient, volume, _ = tet_gradients(reference, tets, current - reference)
    env, elem = np.nonzero(valid)
    gradient = gradient[env, elem]
    strain = (gradient + gradient.swapaxes(-1, -2)) * 0.5
    history = creep_strain[env, elem]
    step = current.dtype.type(dt / substeps) * mobility[elem, None, None]
    stiffness = 2 * shear[elem, None, None]
    work = np.zeros(len(elem), dtype=current.dtype)
    for _ in range(substeps):
        driving = stiffness * _dev(strain - history)
        increment = step * driving
        work += np.sum(driving * increment, axis=(-2, -1))
        moving = np.any(increment != 0, axis=(-2, -1))
        history[moving] = _dev(history[moving] + increment[moving])

    updated = creep_strain.copy()
    updated[env, elem] = history
    elastic = np.zeros_like(updated)
    elastic[env, elem] = strain - history
    pressure = bulk[elem] * np.trace(elastic[env, elem], axis1=-2, axis2=-1)
    stress = np.zeros_like(updated)
    stress[env, elem] = stiffness * _dev(elastic[env, elem]) + pressure[:, None, None] * np.eye(3, dtype=current.dtype)
    dissipation = np.zeros(shape, dtype=current.dtype)
    dissipation[env, elem] = volume[elem] * work
    local = fem_element_force(reference, tets, stress, valid)
    nodal = np.zeros_like(current)
    np.add.at(nodal, (slice(None), tets), local)
    return FemCreep(updated, elastic, stress, dissipation, local, nodal)
