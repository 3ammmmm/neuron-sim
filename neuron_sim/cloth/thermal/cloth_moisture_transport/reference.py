"""Conservative face water exchange with dry-basis orthotropic swelling."""

from typing import NamedTuple

import numpy as np

from neuron_sim.cloth.thermal.cloth_moisture_transport.static import BINDING as BINDING
from neuron_sim.cloth.thermal.cloth_hygrostrain.reference import cloth_hygrostrain
from neuron_sim.cloth.seams.cloth_tear_topology.reference import _pairs


class ClothMoistureTransport(NamedTuple):
    transfer: np.ndarray
    water: np.ndarray
    absorbed: np.ndarray
    released: np.ndarray
    unused_supply: np.ndarray
    unmet_drain: np.ndarray
    moisture: np.ndarray
    stretch: np.ndarray
    reference_metric: np.ndarray
    strain: np.ndarray
    stress: np.ndarray
    energy: np.ndarray
    face_force: np.ndarray
    node_force: np.ndarray
    reaction: np.ndarray
    valid: np.ndarray


def _limit(budget, demand):
    return np.divide(budget, demand, out=np.ones_like(budget), where=demand > budget)


def cloth_moisture_transport(
    reference, position, faces, water, capacity, dry_mass, conductance, dt, *, supply=0., drain=0.,
    alpha_warp=0., alpha_weft=0., warp=0., weft=0., shear=0., fixed=False, enabled=True,
    current_faces=None, face_id=None, boundary=False,
) -> ClothMoistureTransport:
    """Advance (E,F) water masses without changing the inputs.

    Material triangles (F,3) define dry UV corners and sorted interior edges
    as in cloth_tear_topology. Only current_faces and boundary use face slots
    (E,F,3), mapped to material IDs by face_id (E,F). Positions (E,V,3),
    fixed and nodal loads use current vertex slots. All face fields including
    water and results use material order. dt is a scalar time interval.

    Positive transfer goes from lower to higher face ID. Request mass is
    dt * conductance * current edge length * difference in saturation.
    Supply and drain are nonnegative mass rates per face; their actual and
    unused amounts are masses. Each request shares old donor water and old
    receiver space proportionally, without recycling or a second pass.
    Boundary, split and zero-length edges are sealed. Disabled, initially
    hygro-invalid or zero-capacity faces retain water and take no part.
    Final mechanics use updated water / dry_mass and cloth_hygrostrain validity.
    """
    if position.ndim != 3 or position.shape[-1] != 3 or water.ndim != 2:
        raise ValueError('expected batched positions and water')
    dtype = position.dtype
    if dtype not in (np.float32, np.float64) or reference.dtype != dtype or water.dtype != dtype:
        raise TypeError('expected matching floating point arrays')
    envs, vertices = position.shape[:2]
    faces = np.asarray(faces)
    shape = (envs, len(faces))
    if water.shape != shape or faces.shape != (shape[1], 3) or faces.dtype.kind not in 'iu':
        raise ValueError('expected one water mass per material triangle')
    if np.any(faces < 0) or np.any(faces >= vertices):
        raise IndexError('material vertex out of bounds')
    if reference.ndim == 2 and reference.shape[1] == 2:
        reference = reference[faces]
    if reference.shape != (*faces.shape, 2):
        raise ValueError('expected dry UVs per vertex or material corner')
    _, sides = _pairs(faces)
    batch = np.arange(envs)[:, None]
    ids = np.arange(len(faces))
    if face_id is not None:
        ids = np.asarray(face_id)
        if ids.shape != shape or ids.dtype.kind not in 'iu' or np.any(np.sort(ids) != np.arange(len(faces))):
            raise ValueError('face_id must permute material faces in each environment')
        if current_faces is None:
            raise ValueError('face slots require current_faces')
    order = np.argsort(ids)
    slots = np.broadcast_to(faces if current_faces is None else current_faces, (*shape, 3))[batch, order]
    if slots.dtype.kind not in 'iu' or np.any(slots < 0) or np.any(slots >= vertices):
        raise IndexError('invalid current vertex')
    boundary = np.broadcast_to(boundary, slots.shape)[batch, order]
    enabled = np.broadcast_to(enabled, shape)
    if boundary.dtype != np.bool_ or enabled.dtype != np.bool_:
        raise TypeError('expected boolean face and boundary masks')

    def field(value, size=shape):
        return np.broadcast_to(np.asarray(value, dtype=dtype), size)

    capacity, dry_mass = field(capacity), field(dry_mass)
    supply, drain = field(supply), field(drain)
    conductance = field(conductance, (envs, len(sides)))
    dt = field(dt, ())
    for value in (water, capacity, dry_mass, supply, drain, conductance, dt):
        if not np.all(np.isfinite(value) & (value >= 0)):
            raise ValueError('expected finite nonnegative masses, rates, conductance and time')
    if np.any(water > capacity) or np.any(dry_mass == 0):
        raise ValueError('expected water within capacity and positive dry mass')

    corners = np.broadcast_to(reference, (envs, *reference.shape)).reshape(-1, 3, 2)
    triangles = (slots.astype(int) + vertices * batch[..., None]).reshape(-1, 3)
    material = [field(value).reshape(1, -1) for value in (alpha_warp, alpha_weft, warp, weft, shear)]
    pins = np.broadcast_to(fixed, position.shape[:2]).reshape(1, -1)

    def mechanics(moisture, mask):
        return cloth_hygrostrain(corners, position.reshape(1, -1, 3), triangles, moisture.reshape(1, -1),
                                 *material, pins, mask.reshape(1, -1))

    active = mechanics(water / dry_mass, enabled & (capacity > 0)).valid.reshape(shape)
    saturation = np.divide(water, capacity, out=np.zeros_like(water), where=active)
    (left, first), (right, second) = sides.transpose(1, 2, 0)
    start, end = slots[:, left, first], slots[:, left, (first + 1) % 3]
    shared = (start == slots[:, right, (second + 1) % 3]) & (end == slots[:, right, second])
    shared &= ~boundary[:, left, first] & ~boundary[:, right, second] & active[:, left] & active[:, right]
    delta = (np.where(shared[..., None], position[batch, end], 0)
             - np.where(shared[..., None], position[batch, start], 0))
    request = dt * conductance * np.linalg.norm(delta, axis=-1) * (saturation[:, left] - saturation[:, right])
    donor = (batch, np.where(request >= 0, left, right))
    receiver = (batch, np.where(request >= 0, right, left))
    incoming, outgoing = dt * supply, dt * drain
    np.add.at(incoming, receiver, abs(request))
    np.add.at(outgoing, donor, abs(request))
    give = np.where(active, _limit(water, outgoing), 0)
    take = np.where(active, _limit(capacity - water, incoming), 0)
    transfer = request * np.minimum(give[donor], take[receiver])
    absorbed, released = dt * supply * take, dt * drain * give
    change = absorbed - released
    np.add.at(change, (batch, left), -transfer)
    np.add.at(change, (batch, right), transfer)
    updated = np.clip(water + change, 0, capacity)
    moisture = updated / dry_mass
    result = mechanics(moisture, active)
    fields = (value.reshape(envs, vertices if name in ('node_force', 'reaction') else len(faces), *value.shape[2:])
              for name, value in result._asdict().items())
    return ClothMoistureTransport(transfer, updated, absorbed, released, dt * supply - absorbed,
                                  dt * drain - released, moisture, *fields)
