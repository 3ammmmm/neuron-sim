"""Offline FEM/rigid cases. Substep fields use (env, window, sample, ...)."""

import numpy as np

from neuron_sim.coupling.fem_rigid.fem_rigid_exchange.static import BINDING, make_data
from neuron_sim.coupling.exchange.coupling_point_motion import reference as coupling_point_motion
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import reference as fem_rigid_exchange
from neuron_sim.constraint.maximal.maximal_free_motion import reference as maximal_free_motion
from neuron_sim.fem.core.fem_elastic_step.reference import fem_elastic_step
from neuron_sim.fem.core.fem_nodal_step.reference import fem_nodal_step

REST = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, -1, 0], [0, 0, -1]], np.float32)
TETS = np.array([[0, 1, 2, 3], [0, 1, 4, 5]])
POINTS = np.array([[.25, .125, .25], [.125, -.375, -.25]], np.float32)
LOCAL = np.array([[.375, -.25, .125], [-.125, .25, .5]], np.float32)
MATERIAL = np.array([[2, 3], [3, 2], [.25, .125], [.125, .25], [24, 36]], np.float32)
WINDOW = 1 / 16
SAMPLES = ('start', 'end', 'active_id', 'node_force', 'internal_force', 'total_force', 'reaction',
           'anchor_position', 'anchor_velocity', 'anchor_force', 'position', 'velocity')
FRAMES = ('body_impulse', 'angular_impulse', 'xpos', 'xquat', 'body_velocity', 'omega',
          'next_anchor_position', 'next_anchor_velocity')


def _inputs(rng, nenv, widths):
    position = np.broadcast_to(REST, (nenv, *REST.shape)).copy()
    fixed = np.zeros(position.shape[:2], bool)
    fixed[:, 0] = True
    fixed[1::3, 5] = True
    position += np.where(fixed[..., None], 0, rng.uniform(-.04, .04, position.shape)).astype(np.float32)
    velocity = rng.uniform(-.15, .15, position.shape).astype(np.float32)
    velocity[fixed] = 0
    edges = np.arange(4)[:, None] * WINDOW + np.cumsum([0, *widths]) / 128
    times = np.broadcast_to(edges, (nenv, *edges.shape)).astype(np.float32)
    active = np.ones((nenv, 4, len(widths), 2), bool)
    active[np.arange(nenv), 1, 1:, np.arange(nenv) % 2] = False
    active[:, 2] = False
    active[::2, 3, :, 0] = False
    active[0] = False

    def batch(values):
        return np.tile(np.array(values, np.float32), (nenv, 1, 1))

    xpos = batch([.25, -.125, .125])
    xpos[:, 0] += rng.uniform(-.1, .1, (nenv, 3)).astype(np.float32)
    return dict(position=position, velocity=velocity, fixed=fixed, xpos=xpos, xquat=batch([.5, -.5, .5, .5]),
                body_velocity=batch([.25, -.125, .375]), omega=batch([.5, -1, .75]),
                body_fixed=np.zeros((nenv, 1), bool), stiffness=np.tile([1.5, .75], (nenv, 1)).astype(np.float32),
                damping=np.tile([.375, .25], (nenv, 1)).astype(np.float32), active=active,
                start=times[:, :, :-1].copy(), end=times[:, :, 1:].copy())


def _stack(records):
    return {name: np.stack([record[name] for record in records], axis=1) for name in records[0]}


def settle(samples, xpos, frame):
    """Integrate disjoint left samples about the held window-entry COM."""
    start, end = samples['start'], samples['end']
    if not (np.all(start[:, 0] == frame * WINDOW) and np.all(end[:, -1] == (frame + 1) * WINDOW)
            and np.all(end > start) and np.array_equal(end[:, :-1], start[:, 1:])):
        raise ValueError('expected an exact partition of the rigid window')
    impulse = (end - start)[..., None, None] * samples['anchor_force']
    angular = np.cross(samples['anchor_position'] - xpos[:, None], impulse)
    return tuple(terms.sum(axis=(1, 2))[:, None] for terms in (impulse, angular))


def reference(inputs):
    """Hold rigid state during each FEM window, then commit its integrated wrench once."""
    nenv, count, nstep, _ = inputs['active'].shape
    model = fem_rigid_exchange.bind(REST, TETS, POINTS, np.array([[0], [1]]), np.zeros(2, int), LOCAL, 1)
    state = make_data(model, nenv).replace(**{key: inputs[key] for key in BINDING.reads if key != 'active'})
    frames = []
    for frame in range(count):
        records = []
        for index in range(nstep):
            start, end = (inputs[key][:, frame, index] for key in ('start', 'end'))
            duration = (end - start)[:, None]
            entry = fem_rigid_exchange.run(model, state.replace(active=inputs['active'][:, frame, index]))
            base = fem_elastic_step(REST, TETS, entry.position, entry.velocity, *MATERIAL,
                                    np.zeros_like(entry.position), True, entry.fixed, duration)
            nodes = fem_nodal_step(TETS, base.elastic_force + base.viscous.element_force, True, entry.node_force,
                                   base.mass_load.inv_mass, entry.fixed, entry.position, entry.velocity, duration)
            records.append(dict(start=start, end=end, active_id=entry.active_id, node_force=entry.node_force,
                                internal_force=nodes.internal_force, total_force=nodes.total_force,
                                reaction=np.where(entry.fixed[..., None], -nodes.total_force, 0),
                                anchor_position=entry.anchor_position, anchor_velocity=entry.anchor_velocity,
                                anchor_force=-entry.point_force, position=nodes.position, velocity=nodes.velocity))
            state = state.replace(position=nodes.position, velocity=nodes.velocity)
        samples = _stack(records)
        linear, angular = settle(samples, state.xpos, frame)
        rigid = maximal_free_motion.run(state.xpos, state.xquat, state.body_velocity, state.omega,
                                        np.array(2, np.float32), np.eye(3, dtype=np.float32),
                                        linear / WINDOW, angular / WINDOW, 0, WINDOW, state.body_fixed)
        state = state.replace(xpos=rigid.xpos, xquat=rigid.xquat, body_velocity=rigid.velocity, omega=rigid.omega)
        motion = coupling_point_motion.run(state.xpos, state.xquat, np.zeros_like(state.xpos), state.body_velocity,
                                           state.omega, np.broadcast_to(model.body_id, state.active.shape),
                                           LOCAL, True, True)
        frames.append(dict(**samples, body_impulse=linear, angular_impulse=angular, xpos=state.xpos,
                           xquat=state.xquat, body_velocity=state.body_velocity, omega=state.omega,
                           next_anchor_position=motion.point_position, next_anchor_velocity=motion.point_velocity))
    result = _stack(frames)
    rules = {key: dict(kind='exact' if key in ('start', 'end', 'active_id') else 'float') for key in result}
    rules['total_force'] = dict(kind='sum', terms=[result['internal_force'], result['node_force']], rounds=1)
    return result, rules


def cases(capability, seed):
    """Reference components for a future resident step, not a StepExtension."""
    rng = np.random.default_rng(seed)
    for nenv in (128, 129):
        for widths in ((4, 4), (1, 2, 5)):
            yield dict(name=f'fem_rigid_{nenv}_{len(widths)}', capability=capability, nenv=nenv,
                       inputs=_inputs(rng, nenv, widths), outputs=SAMPLES + FRAMES, reference=reference,
                       segments=('fem_rigid_exchange', 'fem_elastic_step', 'fem_nodal_step',
                                 'maximal_free_motion', 'coupling_point_motion'), models={})
