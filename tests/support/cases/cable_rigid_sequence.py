"""Prescribed dual-reel and rotating support trajectories for the exchange reference.

Sequence arrays start with (environment, frame). Link slots may change order;
body and segment slots do not. A fixed support still receives its reaction.
This is a reference component, not a public Sim.write or TRN adapter.
"""

import numpy as np

from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import reference as cable_rigid_exchange

FIELDS = ('active', 'left', 'right', 'fraction', 'material', 'point', 'point_velocity',
          'anchor_position', 'anchor_velocity', 'tension', 'node_impulse', 'body_impulse',
          'angular_impulse', 'committed', 'history_id', 'history_impulse')
OUTPUTS = (*FIELDS, 'arc', 'body_id', 'segment_tension')


def inputs(nenv, fixed, seed):
    rng = np.random.default_rng(seed)

    def batch(values, dtype=np.float32):
        return np.repeat(np.array(values, dtype)[None], nenv, axis=0)

    reel = batch([-.25, -.5, -.5, -.5, -.5, -.5, -.25, .25, .5, .5, .5, .5, .5,
                  -1, -1, -.9375, -.0625, 1, 1, 1])
    spin = batch([.6, -.45])
    linear = batch([[.015, -.025, .01], [-.01, .02, -.015]])
    if fixed:
        spin[:, 1] = 0
        linear[:, 1] = 0
    return dict(reel=reel, half_length=batch(4), dt=batch(.125), fixed=batch([False, fixed], bool),
                coordinate=batch([-.79, .83]) + rng.uniform(-.012, .012, (nenv, 2)).astype(np.float32),
                connection_id=batch([37, 81], np.int32), phase=rng.uniform(-.1, .1, (nenv, 2)).astype(np.float32),
                center=batch([[-1.95, .04, -.07], [2, -.06, .04]]), body_velocity=linear, spin=spin,
                anchor=batch([[.08, .23, .12], [-.06, -.18, .09]]), rest_length=batch([.79, .84]),
                stiffness=batch([3, 4]), damping=batch([.12, .16]),
                velocity=rng.uniform(-.03, .03, (nenv, 1, 9, 3)).astype(np.float32))


def frames(data):
    """Yield exchange entries excluding the three caller-owned ledger fields."""
    nenv = len(data['dt'])
    if np.any(data['spin'][data['fixed']]) or np.any(data['body_velocity'][data['fixed']]):
        raise ValueError('fixed support cannot move')
    half = data['half_length'].copy()
    grid = np.linspace(-1, 1, 9, dtype=np.float32)
    nodes = np.broadcast_to(np.arange(9, dtype=np.int32), (nenv, 1, 9))
    initial = np.zeros_like(data['velocity'])
    initial[..., 0] = 2 * grid
    initial[..., 1] = .1 * grid**2
    omega = np.zeros_like(data['center'])
    omega[..., 2] = data['spin']
    for index, travel in enumerate(data['reel'].T):
        half += travel
        if not np.all(half > 0):
            raise ValueError('nonpositive deployed length')
        time = data['dt'] * index
        angle = (data['phase'] + time[:, None] * data['spin']) / 2
        quat = np.zeros((*angle.shape, 4), np.float32)
        quat[..., 0], quat[..., 3] = np.cos(angle), np.sin(angle)
        order = [1, 0] if index % 2 else [0, 1]
        links = {name: data[name][:, order] for name in
                 ('connection_id', 'coordinate', 'anchor', 'rest_length', 'stiffness', 'damping')}
        stamp = np.full(nenv, index, np.int32)
        yield dict(**links, cable_id=np.full((nenv, 1), 5, np.int32), reverse=np.zeros((nenv, 1), bool),
                   node_id=nodes, arc=half[:, None, None] * grid,
                   position=initial + time[:, None, None, None] * data['velocity'], velocity=data['velocity'],
                   target_cable=np.full((nenv, 2), 5, np.int32), target_node=np.full((nenv, 2), -1, np.int32),
                   body_id=np.broadcast_to(np.array(order, np.int32), (nenv, 2)),
                   xpos=data['center'] + time[:, None, None] * data['body_velocity'], xquat=quat,
                   body_velocity=data['body_velocity'], omega=omega, dt=data['dt'], frame=stamp, arc_frame=stamp)


def reference(data):
    nenv = len(data['dt'])
    ledger = dict(committed=np.full(nenv, -1, np.int32), history_id=np.full_like(data['connection_id'], -1),
                  history_impulse=np.zeros_like(data['anchor']))
    records = []
    tension_terms = []
    history_terms = []
    for entry in frames(data):
        result = cable_rigid_exchange.run(**entry, **ledger)
        match = (result.history_id[..., None] == ledger['history_id'][:, None]) & result.active[..., None]
        previous = match.astype(np.float32) @ ledger['history_impulse']
        history_terms.append(np.stack((previous, result.point_force * entry['dt'][:, None, None])))
        ledger = {key: getattr(result, key) for key in ledger}
        record = {name: getattr(result, name) for name in FIELDS}
        record['arc'] = entry['arc']
        record['body_id'] = np.where(result.active, entry['body_id'], -1)
        segments = np.zeros((nenv, 8), np.float32)
        rows, links = np.nonzero(result.active)
        np.add.at(segments, (rows, result.left[rows, links]), result.tension[rows, links])
        record['segment_tension'] = segments
        records.append(record)
        delta = result.anchor_position.astype(float) - result.point
        length = np.linalg.norm(delta, axis=-1)
        relative = result.anchor_velocity.astype(float) - result.point_velocity
        rate = np.divide((delta * relative).sum(-1), length, out=np.zeros_like(length), where=length > 0)
        tension_terms.append(np.stack([entry['stiffness'] * (length - entry['rest_length']), entry['damping'] * rate]))
    outputs = {name: np.stack([record[name] for record in records], axis=1) for name in OUTPUTS}
    rules = {name: dict(kind='float' if value.dtype.kind == 'f' else 'exact') for name, value in outputs.items()}
    rules['tension'] = dict(kind='sum', terms=np.stack(tension_terms, axis=2), rounds=1)
    rules['history_impulse'] = dict(kind='sum', terms=np.stack(history_terms, axis=2), rounds=1)
    contributions = np.where(outputs['left'][..., None] == np.arange(8), outputs['tension'][..., None], 0)
    rules['segment_tension'] = dict(kind='sum', terms=np.moveaxis(contributions, 2, 0), rounds=1)
    return outputs, rules


def cases(capability, seed):
    for nenv in (128, 129):
        for fixed in (False, True):
            mode = 'fixed' if fixed else 'dual'
            yield dict(name=f'cable_rigid_{mode}_{nenv}', capability=capability, nenv=nenv,
                       inputs=inputs(nenv, fixed, seed), segments=('cable_rigid_exchange',),
                       outputs=OUTPUTS, reference=reference)
