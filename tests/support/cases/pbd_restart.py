"""Multi-step components, not a single Sim.step case.

Save after frame 1. Reorder stored rows, not the Gauss-Seidel schedule:
each branch consumes the same new declarations in their given order.
"""

from io import BytesIO
from typing import NamedTuple

import numpy as np

from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange.static import History
from neuron_sim.pbd.scheduling.pbd_frame_history.reference import FrameHistory, FrameStep
from tests.support.cases import pbd_reaction_reference as reaction
from tests.support.cases.pbd_cycle_reference import distance_frame
from tests.coupling.pbd_rigid.test_pbd_reaction_reference import Errors, _balance, _body_input, _exact

STEPS = (.5, .625, .375, .5, .625)
BREAK = 2
MOTION = ('position', 'velocity', 'xpos', 'xquat', 'body_velocity', 'omega')


class State(NamedTuple):
    motion: dict
    distance: FrameHistory | None = None
    links: History | None = None


def initial(nenv, seed=0, dtype=np.float32):
    def batch(values):
        return np.repeat(np.array(values, dtype)[None], nenv, axis=0)

    position = batch([[.25, .125, 0], [1, .25, -.125], [-.5, 1, .25], [-.75, -.5, 0]])
    position[:, 0] += np.random.default_rng(seed).uniform(-.0625, .0625, (nenv, 3)).astype(dtype)
    return State(dict(position=position, velocity=batch([[.125, 0, 0], [0, -.125, 0], [0]*3, [0]*3]),
                      xpos=batch([[.125, .25, 0]]), xquat=batch([[1, 0, 0, 0]]),
                      body_velocity=batch([[.125, 0, -.125]]), omega=batch([[0, 0, .25]])))


def inputs(state, frame):
    """Return distance-history arguments and exchange declarations before distance projection."""
    position = state.motion['position']
    count, dtype = len(position), position.dtype.type

    def batch(values):
        return np.repeat(np.array(values, dtype)[None], count, axis=0)

    order = np.array(((0, 1, 2), (2, 0, 1), (1, 2, 0), (0, 2, 1), (2, 1, 0))[frame])
    pairs = np.array([[0, 1], [0, 2], [0, 3]])[order]
    weights = batch([[.625, .375], [.75, .25], [.5, .5]])[:, order]
    if frame % 2:
        pairs, weights = pairs[:, ::-1].copy(), weights[:, :, ::-1].copy()
    enabled = np.ones((count, 3), bool)
    generation = np.zeros((count, 3), np.int64)
    if frame == BREAK:
        enabled[::2, 1] = False
    if frame > BREAK:
        generation[:, 1] = 1
    replaced = frame >= BREAK
    common = dict(timestep=dtype(STEPS[frame]), valid=np.ones((count, 4), bool),
                  inv_mass=batch([.75, 1.25, 0, 0]), constraint_valid=enabled[:, order], iterations=3)
    edges = dict(common, position=position, velocity=state.motion['velocity'],
                 acceleration=np.full_like(position, -.0625),
                 endpoints=pairs, rest_length=batch([.875, .75, .9375])[:, order],
                 compliance=batch([.125, .1875, .25])[:, order] * dtype(1 + frame / 4),
                 constraint_id=np.array([71, 23, 97 if replaced else 37])[order],
                 history=state.distance, warm_start=True)
    links = dict(common, bindings=pairs, weights=weights, node_id=np.array([43, 17, 31, 7]),
                 rigid_id=np.array([61]), body_id=np.zeros(3, int), body_valid=np.ones((count, 1), bool),
                 body_inv_mass=batch([.5]), inv_inertia=batch([np.diag([0, 0, .75])]),
                 local_anchor=batch([[.375, -.25, .125], [-.25, .5, -.125], [-.375, -.25, .25]])[:, order],
                 compliance=batch([.125, .25, .1875])[:, order], generation=generation[:, order],
                 link_id=np.array([89, 53, 101 if replaced else 29])[order], history=state.links)
    return edges, links


def joint_input(state, links, projected):
    return _body_input(links, state.motion, projected)


def checkpoint(state):
    fields = dict(state.motion)
    for prefix, history in [('distance', state.distance), ('links', state.links)]:
        fields.update({f'{prefix}_{key}': value for key, value in history._asdict().items()})
    buffer = BytesIO()
    np.savez(buffer, **fields)
    return buffer.getvalue()


def restore(blob, *, reorder=True):
    with np.load(BytesIO(blob), allow_pickle=False) as archive:
        def load(prefix, schema, shared):
            values = {}
            for key in schema._fields:
                value = archive[f'{prefix}_{key}']
                if not value.ndim:
                    value = value[()]
                elif reorder:
                    value = np.roll(value, -1, axis=0 if key in shared else 1)
                values[key] = value
            return schema(**values)

        return State({name: archive[name] for name in MOTION}, load('distance', FrameHistory, {'endpoints'}),
                     load('links', History, {'link_id', 'node_id', 'rigid_id'}))


def distance_reference(data):
    old = data['history']
    records = [{} for _ in data['position']]
    if old is not None:
        for env, slot in zip(*np.nonzero(old.valid), strict=True):
            soft = old.compliance[env, slot]
            key = old.constraint_id[env, slot], frozenset(old.endpoints[slot]), old.rest_length[env, slot], soft > 0
            records[env][key] = slot, old.timestep, soft, old.multiplier[env, slot]
    family = tuple(data[key] for key in ('endpoints', 'rest_length', 'compliance', 'constraint_valid'))
    ids = np.broadcast_to(data['constraint_id'], data['constraint_valid'].shape).copy()
    result = distance_frame(data['timestep'], data['position'], data['velocity'], data['acceleration'],
                            data['inv_mass'], data['valid'], family, ids, data['iterations'], records)
    history = FrameHistory(data['timestep'], ids, *(field.copy() for field in family[:3]), result.valid,
                           result.multiplier)
    return FrameStep(*result[:5], history)


def _identity(history, env, slot):
    return (history.link_id[slot], history.generation[env, slot], history.rigid_id[slot],
            tuple(zip(history.node_id[slot], history.weights[env, slot], strict=True)),
            tuple(history.local_anchor[env, slot]), history.compliance[env, slot])


def joint_reference(data):
    """Planar reaction reference; previous multipliers are reports, never seeds."""
    target = reaction.exchange(data)
    target['node_impulse'] = -target['impulse'][..., None, :] * data['weights'][:, None, :, :, None]
    nodes = data['node_id'][data['bindings']]
    weights = np.take_along_axis(data['weights'], nodes.argsort(1)[None], axis=2)
    current = History(data['link_id'].copy(), data['generation'].copy(), np.sort(nodes, axis=1),
                      data['rigid_id'][data['body_id']], weights, data['local_anchor'].copy(),
                      data['compliance'].copy(), target['solved'], target['multiplier'].astype(weights.dtype))
    claimed = np.full(current.valid.shape, -1, np.intp)
    previous = np.zeros_like(current.multiplier)
    old = data['history']
    if old is not None:
        for env, active in enumerate(current.valid):
            lookup = {_identity(old, env, slot): slot for slot in np.flatnonzero(old.valid[env])}
            for slot in np.flatnonzero(active):
                source = lookup.get(_identity(current, env, slot))
                if source is not None:
                    claimed[env, slot] = source
                    previous[env, slot] = old.multiplier[env, source]
    target.update(history=current, claimed_slot=claimed, previous_multiplier=previous,
                  active=data['constraint_valid'], no_response=np.broadcast_to(
                      ~current.valid[:, None], target['delta_multiplier'].shape[:-1]))
    return target


def reference(state, frame):
    edges, links = inputs(state, frame)
    distance = distance_reference(edges)
    target = joint_reference(joint_input(state, links, distance.position))
    motion = {key: target[key].astype(distance.position.dtype) for key in MOTION}
    return State(motion, distance.history, target['history']), distance, target


def check(state, frame, distance, joint):
    """Check native FrameStep/Exchange outputs against each stage's actual entry."""
    edges, links = inputs(state, frame)
    expected = distance_reference(edges)
    errors = Errors(state.motion['position'].dtype)
    _exact(distance.claimed_slot, expected.claimed_slot, 'distance claimed_slot')
    for key in expected.history._fields[:-1]:
        _exact(getattr(distance.history, key), getattr(expected.history, key), 'distance history ' + key)
    fixed = edges['inv_mass'] == 0
    for key in ('predicted_position', 'position', 'velocity'):
        actual, wanted = getattr(distance, key), getattr(expected, key)
        _exact(actual[fixed], wanted[fixed], 'fixed distance ' + key)
        errors.check('distance ' + key, actual, wanted)
    for key, actual, wanted, cold in (
        ('initial_multiplier', distance.initial_multiplier, expected.initial_multiplier, expected.claimed_slot < 0),
        ('multiplier', distance.history.multiplier, expected.history.multiplier, ~expected.history.valid),
    ):
        _exact(actual[cold], wanted[cold], 'cold ' + key)
        errors.check('distance ' + key, actual, wanted)
    data = joint_input(state, links, distance.position)
    target = joint_reference(data)
    for key in ('active', 'no_response', 'claimed_slot', 'previous_multiplier'):
        _exact(getattr(joint, key), target[key], key)
    for key in History._fields[:-1]:
        _exact(getattr(joint.history, key), getattr(target['history'], key), 'link history ' + key)
    _exact(joint.history.multiplier, joint.multiplier, 'committed multiplier')
    for key in ('material_anchor', 'rigid_anchor', 'multiplier', 'response', 'delta_multiplier', 'correction',
                'translation', 'rotation', 'multiplier_history'):
        value = getattr(joint, key)
        mask = ~target['solved'] if value.ndim == 3 else target['no_response']
        _exact(value[mask], np.zeros_like(value[mask]), 'inactive ' + key)
        errors.check(key, value, target[key])
    _exact(joint.position[fixed], data['position'][fixed], 'fixed position')
    _exact(joint.velocity[fixed], np.zeros_like(joint.velocity[fixed]), 'fixed velocity')
    for key in MOTION:
        errors.check(key, getattr(joint, key), target[key])
    solved = ~target['no_response']
    errors.solve(target['system'][solved], target['rhs'][solved], joint.delta_multiplier[solved],
                 target['delta_multiplier'][solved])
    mobility = data['inv_mass'][:, data['bindings']][:, None, :, :, None]
    errors.check('node reaction', joint.correction, float(data['timestep']) * mobility * target['node_impulse'])
    _balance(data, joint, target, errors)
    return errors.peaks
