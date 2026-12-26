"""Material-order, double precision reference for a four-triangle strip."""

from dataclasses import dataclass

import numpy as np

FLAT = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 2, 0], [1, 2, 0]])
FACES = np.array([[0, 1, 2], [2, 1, 3], [2, 3, 4], [4, 3, 5]])
SIDES = np.array([[[1, 1], [3, 2]], [[1, 2], [2, 0]]])
COORD = np.array([[0.5, 0.75], [0.25, 0.25]])
DT = 1 / 64
LAM = np.array([0.5, 0.75, 1., 0.375])
MU = np.array([0.75, 0.5, 0.625, 1.])
LIMIT = np.array([0.125, 0.1875, 0.25])
SPRING = np.array([0.25, 0.5, 0.375])
STITCH = np.array([1., 0.625])
STRENGTH = np.array([0.5, 0.25])
RATE = np.array([11.75, 4.])


@dataclass
class Strip:
    position: np.ndarray
    velocity: np.ndarray
    mass: np.ndarray
    fixed: np.ndarray
    rest: np.ndarray
    damage: np.ndarray

    def split(self):
        for name in ('position', 'velocity', 'fixed', 'mass'):
            field = getattr(self, name)
            setattr(self, name, np.concatenate((field, field[:, 2:4]), axis=1))
        self.mass[:, [2, 3, 6, 7]] *= np.array([2, 1, 1, 2]) / 3
        self.rest[:, 1] = 0


def _triangle(material, current, lam, mu):
    """Differentiate the energy in the nonorthogonal reference edge metric."""
    base = material[1:] - material[0]
    metric = base @ base.T
    inverse = np.linalg.inv(metric)
    edges = current[:, 1:] - current[:, :1]
    change = (edges @ edges.swapaxes(1, 2) - metric) / 2
    mixed = inverse @ change
    stress = (2 * mu * mixed + lam * mixed.trace(axis1=1, axis2=2)[:, None, None] * np.eye(2)) @ inverse
    ends = -0.5 * np.sqrt(np.linalg.det(metric)) * (stress @ edges)
    return np.concatenate((-ends.sum(axis=1, keepdims=True), ends), axis=1)


def _dot(first, second):
    return np.sum(first * second, axis=-1, keepdims=True)


def _fold(points):
    """Relative spin of two projected tip rays under unit virtual displacements."""
    edge = points[:, 1] - points[:, 0]
    axis = edge / np.linalg.norm(edge, axis=1, keepdims=True)
    basis = np.eye(4)
    rays, spins = [], []
    for tip in (2, 3):
        offset = points[:, tip] - points[:, 0]
        fraction = _dot(offset, edge) / _dot(edge, edge)
        ray = offset - fraction * edge
        relative = basis[tip] - basis[0] - fraction * (basis[1] - basis[0])
        spins.append(relative[:, :, None] * (np.cross(axis, ray) / _dot(ray, ray))[:, None])
        rays.append(ray)
    left, right = rays
    angle = np.arctan2(_dot(axis, np.cross(right, left)), -_dot(left, right))
    return angle[:, 0], spins[1] - spins[0]


def strip_frame(state, face_live, stitched):
    """Advance only reference history and geometry, never reading a NumPy reference result."""
    position, velocity = state.position, state.velocity
    split = position.shape[1] == 8
    faces = FACES.copy()
    if split:
        faces[2:] = [[6, 7, 4], [4, 7, 5]]
    hinges = np.array([[1, 2, 0, 3], [3, 2, 1, 4], [3, 4, 2, 5]])
    if split:
        hinges[1:] = [[0, 0, 0, 0], [7, 4, 6, 5]]
    edges = np.array([[[1, 3], [5, 4]], [[3, 2], [6, 7] if split else [2, 3]]])
    forces = {name: np.zeros_like(position) for name in ('membrane', 'bend', 'seam')}
    scales = {name: np.zeros_like(position) for name in forces}

    def add(name, nodes, values):
        forces[name][:, nodes] += values
        scales[name][:, nodes] += abs(values)

    for index in np.flatnonzero(face_live):
        nodes = faces[index]
        add('membrane', nodes, _triangle(FLAT[FACES[index]], position[:, nodes], LAM[index], MU[index]))

    angles = np.zeros_like(state.rest)
    increments = np.zeros_like(state.rest)
    live = face_live[:-1] & face_live[1:]
    live[1] &= not split
    for index in np.flatnonzero(live):
        nodes = hinges[index]
        angle, gradient = _fold(position[:, nodes])
        angles[:, index] = angle
        trial = angle - state.rest[:, index]
        assert np.all(abs(trial) < np.pi)
        elastic = np.clip(trial, -LIMIT[index], LIMIT[index])
        increments[:, index] = trial - elastic
        state.rest[:, index] += trial - elastic
        speed = (velocity[:, nodes] * gradient).sum(axis=(1, 2))
        moment = SPRING[index] * elastic + speed / 16
        add('bend', nodes, -moment[:, None, None] * gradient)

    trial_force = np.zeros((*state.damage.shape, 3))
    point_force = np.zeros_like(trial_force)
    thresholds = 0
    for index, nodes in enumerate(edges):
        weights = COORD[index]
        coefficients = np.array([weights[0] - 1, -weights[0], 1 - weights[1], weights[1]])
        ends = nodes.ravel()
        trial = STITCH[index] * (coefficients @ position[:, ends]) + (coefficients @ velocity[:, ends]) / 8
        active = stitched & (state.damage[:, index] < 1)
        trial[~active] = 0
        trial_force[:, index] = trial
        overload = np.maximum(0, np.linalg.norm(trial, axis=1) / STRENGTH[index] - 1)
        candidate = state.damage[:, index] + DT * RATE[index] * overload
        thresholds += np.count_nonzero(abs(candidate[active] - 1) < 32 * np.finfo(np.float32).eps)
        state.damage[:, index] = np.minimum(1, candidate)
        pair = trial * (1 - state.damage[:, index, None])
        point_force[:, index] = pair
        for node, weight in zip(ends, coefficients, strict=True):
            add('seam', node, -weight * pair)

    total = sum(forces.values())
    reaction = np.where(state.fixed[..., None], -total, 0)
    state.velocity = np.where(state.fixed[..., None], 0, velocity + DT * total / state.mass[..., None])
    state.position = position + DT * state.velocity
    return dict(**forces, scales=scales, total=total, reaction=reaction, angles=angles, increments=increments,
                trial=trial_force, pair=point_force, faces=faces, hinges=hinges, edges=edges, live=live,
                thresholds=thresholds)
