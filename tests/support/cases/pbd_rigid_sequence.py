"""Continuous host reference for the PBD/rigid capability, not a chip executor."""

import numpy as np

from neuron_sim.coupling.exchange.coupling_point_motion import reference as coupling_point_motion
from neuron_sim.coupling.exchange.coupling_wrench_merge import reference as coupling_wrench_merge
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange import reference as pbd_rigid_exchange
from neuron_sim.pbd.scheduling.pbd_frame_history.reference import pbd_frame_history
from tests.support.cases.pbd_reaction_reference import arm_at, quaternion, yaw

ORDER = ((0, 1), (1, 0), (1, 0), (0, 1), (0, 1), (1, 0))
ROUNDS = 2
STATE = ('position', 'velocity', 'xpos', 'xquat', 'body_velocity', 'omega')
OUTPUTS = STATE + (
    'distance_id', 'distance_slot', 'distance_seed', 'distance_multiplier', 'distance_valid',
    'link_id', 'node_id', 'rigid_id', 'weights', 'local_anchor', 'compliance', 'generation',
    'active', 'source_id', 'source_valid', 'claimed_slot', 'previous_multiplier', 'multiplier', 'multiplier_history',
    'delta_multiplier', 'material_anchor', 'point_position', 'point_velocity', 'link_impulse',
    'link_angular_impulse', 'body_impulse', 'angular_impulse', 'xfrc_applied',
)
SOURCE = '''<mujoco><option timestep="0.5" gravity="0 0 0"/><worldbody>
<body name="carrier"><freejoint/><geom type="sphere" size="0.1" mass="2"/></body>
</worldbody></mujoco>'''


def inputs(nenv, seed):
    rng = np.random.default_rng(seed)

    def batch(values):
        return np.repeat(np.asarray(values, np.float32)[None], nenv, axis=0)

    env = np.arange(nenv)
    selected = np.ones((nenv, len(ORDER)), np.float32)
    selected[env % 4 == 1, 2] = 0
    selected[env % 4 == 2, 4] = 0
    reset = np.zeros_like(selected)
    reset[env % 3 == 0, 4] = 1
    selected[reset == 1] = 1
    enabled = np.ones((*selected.shape, 2), np.float32)
    enabled[env % 4 == 0, 2, 1] = 0
    enabled[env % 4 == 3, 2] = 0
    generation = np.zeros_like(enabled)
    generation[:, 3:, 1] = (env % 4 == 0)[:, None]
    generation[:, 3:, 0] = (env % 4 == 2)[:, None]
    return dict(position=batch([[.1, .25, .1], [.7, -.1, .2], [-.45, .4, -.1]]),
                velocity=rng.uniform(-.06, .06, (nenv, 3, 3)).astype(np.float32),
                acceleration=rng.uniform(-.08, .08, (*selected.shape, 3, 3)).astype(np.float32),
                xpos=batch([[.125, .125, 0]]), xquat=batch([[1, 0, 0, 0]]),
                body_velocity=batch([[.04, -.03, .02]]), omega=batch([[0, 0, .125]]),
                selected=selected, reset=reset, enabled=enabled, generation=generation,
                inv_mass=batch([1, .75, .5]), weights=batch([[.625, .375], [.75, .25]]),
                local_anchor=batch([[.25, -.125, .125], [-.25, .25, -.125]]),
                compliance=batch([.125, .1875]), rest_length=batch([.625, .5]))


def topology(data, frame):
    order = list(ORDER[frame])
    pairs = np.array([[0, 1], [0, 2]])[order]
    weights = data['weights'][:, order]
    if order[0]:
        pairs, weights = pairs[:, ::-1], weights[:, :, ::-1]
    common = dict(timestep=np.float32(.5), iterations=ROUNDS, inv_mass=data['inv_mass'],
                  valid=np.ones_like(data['inv_mass'], bool),
                  constraint_valid=data['enabled'][:, frame, order].astype(bool))
    edges = dict(common, endpoints=pairs, constraint_id=np.array([73, 37])[order],
                 rest_length=data['rest_length'][:, order], acceleration=data['acceleration'][:, frame],
                 compliance=data['compliance'][:, order] * np.float32(1 + frame / 8))
    nenv = len(weights)
    joint = dict(common, bindings=pairs, weights=weights, node_id=np.array([41, 13, 29]),
                 link_id=np.array([83, 59])[order], generation=data['generation'][:, frame, order].astype(int),
                 rigid_id=np.array([67]), body_id=np.zeros(2, int), body_valid=np.ones((nenv, 1), bool),
                 body_inv_mass=np.full((nenv, 1), .5, np.float32),
                 inv_inertia=np.tile(np.diag([0., 0., .75]).astype(np.float32), (nenv, 1, 1, 1)),
                 local_anchor=data['local_anchor'][:, order], compliance=data['compliance'][:, order])
    return edges, joint


def _reaction(joint, result):
    step = joint['timestep']
    center = joint['predicted_xpos'][:, 0].copy()
    angle = yaw(joint['predicted_xquat'][:, 0])
    points = np.empty_like(result.delta_multiplier)
    for sweep in range(ROUNDS):
        for slot in range(len(joint['bindings'])):
            points[:, sweep, slot] = center + arm_at(joint['local_anchor'][:, slot], angle)
            center += result.translation[:, sweep, slot]
            angle += result.rotation[:, sweep, slot, 2]
    ids = joint['link_id'] + (joint['link_id'].max() + 1) * joint['generation']
    bodies = np.broadcast_to(joint['body_id'], ids.shape)
    motion = coupling_point_motion.run(result.xpos, result.xquat, np.zeros_like(center[:, None]),
                                       result.body_velocity, result.omega, bodies, joint['local_anchor'],
                                       result.active, result.active)
    source = coupling_wrench_merge.from_exchange('pbd', result, ids, bodies, result.active, 0, step, point=points)
    merged = coupling_wrench_merge.run(joint['xpos'], ~joint['body_valid'], 0, step, [source])
    torque = np.cross(source.point - joint['xpos'], source.reaction) + source.moment
    return dict(source_id=ids, source_valid=merged.source_valid,
                point_position=motion.point_position, point_velocity=motion.point_velocity,
                link_impulse=source.reaction / step, link_angular_impulse=torque / step,
                body_impulse=merged.body_impulse, angular_impulse=merged.angular_impulse,
                xfrc_applied=merged.xfrc_applied)


def _retain(new, old, hold, fields):
    if hold.any():
        for name in fields:
            new[name][hold] = old[name][hold]


def free_pose(row, step):
    """Body pose after one free Euler step of the SOURCE body: constant velocity, rotation about z only."""
    angle = yaw(row['xquat']) + step * row['omega'][..., 2]
    return dict(xpos=(row['xpos'] + step * row['body_velocity']).astype(np.float32),
                xquat=quaternion(angle).astype(np.float32))


def frames(data, free_hold=False, drop_paused_links=False):
    """Yield committed snapshots. Pauses occur only on unchanged topology tables.

    With ``free_hold`` the body of a paused row moves on by one free Euler step before the next frame, as in the
    integrated resident step; its committed exchange state is still held. With ``drop_paused_links`` a paused row
    drops its link history, as a disabled row does in the integrated step on every device: it resumes with no link
    matched (its PBD distance history is kept).
    """
    previous = carried = distance = history = None
    for frame in range(len(ORDER)):
        edges, joint = topology(data, frame)
        reset = data['reset'][:, frame].astype(bool)
        hold = ~data['selected'][:, frame].astype(bool)
        if hold.any() and (not frame or ORDER[frame] != ORDER[frame - 1] or reset[hold].any()):
            raise ValueError('paused rows require unchanged shared tables and no reset')
        state = {name: data[name].copy() for name in STATE}
        if previous is not None:
            _retain(state, carried, ~reset, STATE)
            distance = distance._replace(valid=distance.valid & ~reset[:, None])
            history = history._replace(valid=history.valid & ~reset[:, None])
        projected = pbd_frame_history(**edges, position=state['position'], velocity=state['velocity'],
                                      history=distance, warm_start=True)
        step = joint['timestep']
        angle = yaw(state['xquat']) + step * state['omega'][..., 2]
        joint.update(position=state['position'], predicted_position=projected.position, xpos=state['xpos'],
                     xquat=state['xquat'], predicted_xpos=state['xpos'] + step * state['body_velocity'],
                     predicted_xquat=quaternion(angle).astype(np.float32))
        result = pbd_rigid_exchange.run(**joint, history=history)
        current = result.history
        edge = projected.history
        output = dict(_reaction(joint, result), distance_id=edge.constraint_id.copy(),
                      distance_slot=projected.claimed_slot, distance_seed=projected.initial_multiplier,
                      distance_multiplier=edge.multiplier, distance_valid=edge.valid)
        for name in ('link_id', 'rigid_id', 'node_id'):
            value = getattr(current, name)
            output[name] = np.broadcast_to(value, (len(hold), *value.shape)).copy()
        for name in ('generation', 'weights', 'local_anchor', 'compliance'):
            output[name] = getattr(current, name)
        output.update({name: getattr(result, name) for name in OUTPUTS if name not in output})
        if previous is not None:
            _retain(output, previous, hold, OUTPUTS)
            _retain(edge._asdict(), distance._asdict(), hold, ('rest_length', 'compliance', 'valid', 'multiplier'))
            if drop_paused_links:
                current = current._replace(valid=current.valid & ~hold[:, None],
                                           multiplier=np.where(hold[:, None, None], 0, current.multiplier)
                                           .astype(current.multiplier.dtype))
            else:
                _retain(current._asdict(), history._asdict(), hold, ('valid', 'multiplier'))
        distance, history, previous = edge, current, output
        carried = previous
        if free_hold and hold.any():
            carried = dict(previous)
            for name, value in free_pose(previous, step).items():
                carried[name] = np.where(hold[:, None, None], value, previous[name])
        yield output


def reference(data):
    trajectory = list(frames(data))
    values = {name: np.stack([row[name] for row in trajectory], axis=1) for name in OUTPUTS}
    rules = {name: dict(kind='float' if value.dtype.kind == 'f' else 'exact') for name, value in values.items()}
    for name in ('weights', 'local_anchor', 'compliance'):
        rules[name] = dict(kind='exact')
    rules['multiplier'] = dict(kind='sum', terms=np.moveaxis(values['delta_multiplier'], 2, 0), rounds=ROUNDS)
    for name, links in (('body_impulse', 'link_impulse'), ('angular_impulse', 'link_angular_impulse')):
        rules[name] = dict(kind='sum', terms=np.moveaxis(values[links], 2, 0)[..., None, :], rounds=1)
    loads = np.concatenate((rules['body_impulse']['terms'], rules['angular_impulse']['terms']), axis=-1)
    rules['xfrc_applied'] = dict(kind='sum', terms=loads / np.float32(.5), rounds=1)
    return values, rules


def cases(capability, seed):
    for nenv in (128, 129):
        yield dict(name=f'shared_endpoint_{nenv}', capability=capability, nenv=nenv, source=SOURCE,
                   segments=('pbd_frame_history', 'pbd_rigid_exchange', 'coupling_point_motion',
                             'coupling_wrench_merge'), models={}, inputs=inputs(nenv, seed),
                   outputs=OUTPUTS, reference=reference)
