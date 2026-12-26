"""Scripted contact frames; public step inputs and optional material ports are separate."""

from dataclasses import dataclass
from functools import partial

import mujoco
import numpy as np

from tests.support.cases.material_step_reference import material_case, metrics, mjref

RULES = ('min', 'max', 'mean', 'product')


@dataclass(frozen=True)
class Frame:
    name: str
    source: mujoco.MjModel
    inputs: dict
    geom_material: np.ndarray
    rules: np.ndarray
    reverse: bool


def sequence(nenv, seed=0, dtype=np.float32, cone='elliptic'):
    """Keep geom IDs fixed across prescribed impacts, including an empty frame."""
    rng = np.random.default_rng(seed)
    rules = np.asarray(RULES)[rng.permutation(nenv) % len(RULES)]
    table = np.empty((nenv, 2, 2), dtype)
    table[:, 0] = [.25, .125]
    table[:, 1, 0] = rng.integers(10, 15, nenv) / 16
    table[:, 1, 1] = .25
    scale = rng.integers(8, 13, nenv) / 8
    near = .125 - 1 / 16384
    for name, height, speed in [('impact', near, -2), ('change', near, -2), ('slow', near, -.125),
                                ('rest', near, 0), ('separate', near, 1), ('absent', .25, -1),
                                ('return', near, -3), ('reverse', near, -3), ('swap', near, -3)]:
        if name == 'change':
            table[:, 0] = [.5, .375]
        if name == 'swap':
            table = table[:, ::-1].copy()
        source, _ = material_case(dtype, cone, priorities=(1, 1))
        if name != 'impact':
            source.geom_friction[0, 0] = 1.125
            source.geom_solref[0] = [.03125, .5]
        if name == 'swap':
            for field in (source.geom_friction, source.geom_solref, source.geom_solimp):
                field[:] = field[::-1].copy()
        qpos = np.tile(np.array([0, height], dtype), (nenv, 1))
        qvel = np.column_stack((np.full(nenv, .375), speed * scale)).astype(dtype)
        yield Frame(name, source, dict(qpos=qpos, qvel=qvel), table.copy(), rules.copy(), name == 'reverse')


def states(source, inputs):
    for position, velocity in zip(inputs['qpos'], inputs['qvel'], strict=True):
        state = mujoco.MjData(source)
        state.qpos[:] = position
        state.qvel[:] = velocity
        mujoco.mj_forward(source, state)
        assert not state.warning.number.any()
        yield state


def reference(frame):
    """C soft inputs and closed-form normal speed floor, in original environment order."""
    source = frame.source
    pyramid = source.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
    width = 4 if pyramid else 3
    size = len(frame.rules)
    geom = np.full((size, 2), -1, np.int32)
    soft = np.zeros((size, width))
    enabled = np.zeros_like(soft)
    values = np.zeros((size, 4))
    records = []
    rows = []
    replay = []
    for env, state in enumerate(states(source, frame.inputs)):
        record = mjref.contacts(source, state)
        records.append(record)
        rows.append(mjref.efc(source, state, carried=True))
        replay.append(metrics.replay32_source(source, state.geom_xpos, state.geom_xmat, record))
        if not state.ncon:
            continue
        assert state.ncon == 1 and state.nefc == width
        pair = state.contact[0].geom
        geom[env] = pair[::-1] if frame.reverse else pair
        left, right = frame.geom_material[env, pair].astype(float)
        first, second = left[0], right[0]
        coefficient = {'min': min(first, second), 'max': max(first, second),
                       'mean': (first + second) / 2, 'product': first * second}[frame.rules[env]]
        threshold = max(left[1], right[1])
        velocity = state.qvel[1]
        target = -velocity * coefficient if velocity < -threshold else 0.
        values[env] = coefficient, threshold, velocity, target
        soft[env] = state.efc_aref
        enabled[env] = soft[env]
        if target > 0:
            floor = (target - velocity) / source.opt.timestep
            if pyramid:
                edges = enabled[env].reshape(-1, 2)
                edges += np.maximum(0, floor - edges.mean(axis=1, keepdims=True))
            else:
                enabled[env, 0] = max(floor, soft[env, 0])
    sides = {field: getattr(source, 'geom_' + field).copy() for field in ('friction', 'solref', 'solimp')}
    sides['material'] = frame.geom_material.copy()
    return dict(contacts=records, rows=rows, replay=replay, sides=sides, contact_geom=geom,
                soft_aref=soft, enabled_aref=enabled, restitution=values[:, 0], threshold=values[:, 1],
                normal_velocity=values[:, 2], restitution_target=values[:, 3])


def _public_reference(source, inputs):
    size = len(inputs['qpos'])
    expected = dict(ncon=np.zeros(size, np.int32), contact_geom=np.empty((size, 1, 2), np.int32),
                    contact_dist=np.empty((size, 1), np.float32), efc_aref=np.empty((size, 3), np.float32))
    for env, state in enumerate(states(source, inputs)):
        if state.ncon != 1:
            raise ValueError('public impact case requires one contact per environment')
        expected['ncon'][env] = state.ncon
        expected['contact_geom'][env] = state.contact.geom
        expected['contact_dist'][env] = state.contact.dist
        expected['efc_aref'][env] = state.efc_aref
    return expected, {key: dict(kind='float' if value.dtype.kind == 'f' else 'exact')
                      for key, value in expected.items()}


def cases(capability, seed):
    """The case runner can run the default impact; the full trace needs explicit row adaptation."""
    for size in (128, 129):
        frames = tuple(sequence(size, seed))
        impact = frames[0]
        segments = ('contact_assemble', 'constraint_assemble')
        yield dict(name=f'material_sequence_{size}', capability=capability, nenv=size,
                   source=impact.source, inputs=impact.inputs, segments=segments,
                   models=dict.fromkeys(segments, 'primitives'),
                   outputs=('ncon', 'contact_geom', 'contact_dist', 'efc_aref'),
                   reference=partial(_public_reference, impact.source), frames=frames, material_reference=reference)
