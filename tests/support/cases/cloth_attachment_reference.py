"""Moving split triangles: material-key reference for stitch and anchor loads."""

import mujoco
import numpy as np

from neuron_sim.cloth.core import cloth_step_state as state
from neuron_sim.cloth.core.cloth_batch_state import reference as cloth

FACES = np.array([[0, 1, 2], [1, 0, 3]])
SIDES = np.array([[[0, 1], [1, 1]]])
COORDINATE = np.array([[.25, .625]])
DT = 1 / 32


def _reorder(data):
    order = np.roll(np.arange(data.position.shape[1]), 2)
    slot = np.argsort(order)
    nodes = {name: getattr(data, name)[:, order] for name in ('node_id', 'position', 'velocity', 'mass', 'fixed')}
    return data.replace(**nodes, face_id=data.face_id[:, ::-1], faces=slot[data.faces[:, ::-1]].astype(np.int32),
                        seam_edges=slot[data.seam_edges].astype(np.int32))


def trajectory(nenv, dtype, link_first):
    """Yield snapshots and inputs under prescribed node and body motion."""
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, -1, 0]], dtype)
    binding = cloth.bind(points, points / 8, FACES, .5, 1, 6, seam_sides=SIDES, coordinate=COORDINATE)
    model = state.bind(binding)
    env = np.arange(nenv)
    data = state.pack(model, cloth.create(binding, env, release=True))
    data.position[:, :, 2] = data.node_id[:, :, 1] / 4 + env[:, None] / 1024
    data.velocity[:, :, 2] = (data.node_id[:, :, 0] - 2 * data.node_id[:, :, 1]) / 16

    def rows(values, kind=dtype):
        return np.repeat(np.array(values, kind)[None], nenv, axis=0)

    links = dict(attachment_id=rows([41, 13, 72], int), attachment_seam=rows([-1, -1, 0], int),
                 body=rows([0, 1, 1], int), weights=rows([[.5, .375, .125], [.25, .25, .5], [.125, .625, .25]]),
                 local_offset=rows([[.25, -.125, .25], [-.375, .25, .125], [.125, .25, -.25]]),
                 stiffness=rows([1.25, .75, .5]), damping=rows([.25, .5, .125]),
                 body_velocity=rows([[.125, 0, -.25], [0, -.125, .25]]), omega=rows([[0, 0, .5], [0, 0, -.25]]))
    xpos = rows([[.25, -.5, .75], [.625, .25, -.375]])
    xpos[:, 0, 0] += env / 512
    first_link = (env % 3 == 2) ^ link_first
    face = rows([0, 1, 0], int)
    active = rows([True, True, True], bool)
    for tick in range(8):
        early, late = tick == 1, tick in (3, 4)
        released = np.where(first_link, early, late) | (tick == 6)
        broken = np.where(first_link, late, early) | (tick == 6)
        if tick in (2, 5, 7):
            face = face.copy()
            face[~active[:, 0], 0] ^= 1
            data = _reorder(data)
        active = active.copy()
        active[:, 0] = ~released
        data = data.replace(seam_active=~broken[:, None])
        angle = .375 + tick * DT * links['omega'][:, :, 2] / 2
        quat = rows([[0] * 4] * 2)
        quat[:, :, 0], quat[:, :, 3] = np.cos(angle), np.sin(angle)
        inputs = {name: getattr(data, name) for name in (
            'position', 'velocity', 'count', 'faces', 'face_id', 'seam_id', 'seam_active')}
        yield data, dict(inputs, **links, face_active=np.ones_like(data.face_id, bool), active=active,
                         attachment_face=face, xpos=xpos, xquat=quat)
        data = data.replace(position=data.position + DT * data.velocity)
        xpos = xpos + DT * links['body_velocity']


def reference(data, inputs):
    """Resolve fully split fans without reading the current triangle or edge slots."""
    fields = {name: value.astype(float) if value.dtype.kind == 'f' else value for name, value in inputs.items()}
    position, velocity = fields['position'], fields['velocity']
    expected = {name: np.zeros_like(fields['weights']) for name in (
        'point_position', 'point_velocity', 'target_position', 'target_velocity', 'point_force')}
    expected.update(active_id=np.full_like(fields['attachment_id'], -1), node_force=np.zeros_like(position),
                    body_force=np.zeros_like(fields['xpos']), body_torque=np.zeros_like(fields['xpos']))
    internal = np.zeros_like(position)
    couple = np.zeros((data.nenv, 3))
    for env in range(data.nenv):
        slots = {tuple(key): slot for slot, key in enumerate(data.node_id[env, :data.count[env]])}
        triangles = [[slots[vertex, face] for vertex in vertices] for face, vertices in enumerate(FACES)]
        seams = set(data.seam_id[env, data.seam_active[env]])
        if 0 in seams:
            sides = []
            for (face, corner), fraction in zip(SIDES[0], COORDINATE[0], strict=True):
                edge = [triangles[face][index % 3] for index in (corner, corner + 1)]
                weights = np.array([1 - fraction, fraction])
                sides.append((edge, weights, weights @ position[env, edge]))
            tension = 1.5 * (sides[1][2] - sides[0][2])
            for sign, (edge, weights, _) in zip((1, -1), sides, strict=True):
                internal[env, edge] += np.outer(weights, sign * tension)

        faces = set(data.face_id[env, fields['face_active'][env]])
        for link in np.flatnonzero(fields['active'][env]):
            key = env, link
            face, seam = fields['attachment_face'][key], fields['attachment_seam'][key]
            if face not in faces or (seam != -1 and seam not in seams):
                continue
            expected['active_id'][key] = fields['attachment_id'][key]
            nodes, weights = triangles[face], fields['weights'][key]
            point = weights @ position[env, nodes]
            speed = weights @ velocity[env, nodes]
            body = env, fields['body'][key]
            arm = np.empty(3)
            mujoco.mju_rotVecQuat(arm, fields['local_offset'][key], fields['xquat'][body])
            anchor = fields['xpos'][body] + arm
            motion = fields['body_velocity'][body] + np.cross(fields['omega'][body], arm)
            drag = fields['damping'][key] * (motion - speed)
            force = fields['stiffness'][key] * (anchor - point) + drag
            expected['point_position'][key] = point
            expected['point_velocity'][key] = speed
            expected['target_position'][key] = anchor
            expected['target_velocity'][key] = motion
            expected['point_force'][key] = force
            expected['node_force'][env, nodes] += np.outer(weights, force)
            expected['body_force'][body] -= force
            expected['body_torque'][body] += np.cross(force, arm)
            couple[env] += np.cross(point - anchor, drag)
    return expected, internal, couple
