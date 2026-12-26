"""Dense SPH/rigid case components, not a public Sim or StepExtension binding."""

from functools import partial
from itertools import product

import numpy as np

from tests.support.cases.sph_cycle_reference import State, sph_cycle_reference
from tests.support.cases.sph_exchange_reference import STATE, Segment, reference_step

SCENES = dict(fixed=4, translation=6, rotation=11, empty=3, multi=5)
OUTPUTS = (*STATE, 'neighbors', 'fluid_density', 'internal_force', 'inside', 'boundary_pos', 'boundary_vel',
           'boundary_density', 'density', 'pressure', 'pressure_force', 'viscosity_force', 'force', 'reaction',
           'body_force', 'body_torque', 'pair_impulse', 'particle_impulse', 'particle_angular', 'sample_impulse',
           'sample_angular', 'body_impulse', 'body_angular')


def scene(name, nenv, seed):
    """Full local candidate product; wall and body slots deliberately differ."""
    if name not in SCENES:
        raise ValueError(name)
    rng = np.random.default_rng(seed)

    def batch(values, dtype=np.float32):
        return np.repeat(np.asarray(values, dtype)[None], nenv, axis=0)

    pos = batch([[0, 1, .2]])
    xpos = batch([[0, 0, 0]])
    local = batch([[0, .65, 0]])
    walls, owners = [0], [0]
    if name == 'multi':
        pos = batch([[0, 1, .2], [.4, .85, -.1], [1.55, .9, .1]])
        xpos = batch([[0, 0, 0], [1.25, .15, 0]])
        local = batch([[0, .65, 0], [-.35, .6, 0], [.35, .85, .1]])
        walls, owners = [1, 0, 2], [1, 0, 0]
    velocity, omega = np.zeros_like(xpos), np.zeros_like(xpos)
    vel = np.zeros_like(pos)
    if name == 'translation':
        local.fill(0)
        xpos[:, 0] = [-1.25, 1, 0]
        velocity[..., 0] = 2
    elif name in ('rotation', 'empty'):
        local[:, 0] = [1, 0, 0]
        omega[..., 2] = np.pi
        if name == 'empty':
            pos[..., 1] += 3
    elif name == 'multi':
        velocity[:, 1, 0] = -.2
        omega[:, 0, 2] = .45
        vel[:, 2, 0] = -.45
    offset = rng.uniform(-.5, .5, (nenv, 1, 3)).astype(np.float32)
    mass = rng.uniform(.85, 1.15, pos.shape[:2]).astype(np.float32)
    pair = batch(list(product(range(pos.shape[1]), range(local.shape[1]))), np.int32)
    pair[1::2] = pair[1::2, ::-1]
    bodies = xpos.shape[1]
    return dict(pos=pos + offset, vel=vel, mass=mass, valid=np.ones_like(mass, bool),
                xpos=xpos + offset, xquat=batch([[1, 0, 0, 0]] * bodies), velocity=velocity, omega=omega,
                body_mass=batch([2, 3][:bodies]), inertia=batch([2 * np.eye(3)] * bodies),
                fixed=batch([name == 'fixed'] * bodies, bool), boundary_local=local,
                boundary_mass=batch([.35, .25, .3][:len(walls)]), boundary_valid=batch([True] * len(walls), bool),
                wall_id=batch(walls, np.int32), wall_body_id=batch(owners, np.int32), pair=pair,
                pair_valid=np.ones(pair.shape[:2], bool), dt=batch(.25), smoothing_length=np.float32(1),
                reference_density=np.float32(1), pressure_coefficient=np.float32(.035), viscosity=np.float32(.004))


def replay(entry):
    """Double precision, one actual entry. Particle angular impulse is about the world origin."""
    data = {key: value.astype(float) if value.dtype.kind == 'f' else value for key, value in entry.items()}
    pos, mass, dt = data['pos'], data['mass'], data['dt']
    particles = State(pos, data['vel'], mass, data['valid'], np.broadcast_to(np.arange(pos.shape[1]), mass.shape),
                      np.zeros_like(pos, dtype=np.int64))
    fields = ('smoothing_length', 'reference_density', 'pressure_coefficient', 'viscosity')
    material = {key: data[key] for key in fields}
    fluid = next(sph_cycle_reference(particles, 1, dt=dt, **material))
    fixed = data.pop('fixed')[..., None]
    data['fluid_density'] = fluid.density
    wall = reference_step(data, Segment(dt, 0., 0.))
    result = wall.output.copy()
    for field in ('xpos', 'xquat', 'velocity', 'omega'):
        result[field] = np.where(fixed, data[field], result[field])
    step = dt[:, None, None]
    impulse = wall.pair_impulse.sum(axis=2)
    velocity = data['vel'] + (step * fluid.force + impulse) / mass[..., None]
    result.update(pos=pos + step * velocity, vel=velocity, neighbors=fluid.neighbors, fluid_density=fluid.density,
                  internal_force=fluid.force, inside=wall.inside, pair_impulse=wall.pair_impulse,
                  particle_impulse=impulse, particle_angular=np.cross(pos, impulse), sample_impulse=wall.sample_impulse,
                  sample_angular=wall.sample_angular, body_impulse=wall.body_impulse, body_angular=wall.body_angular)
    return {key: result[key] for key in OUTPUTS}


def frames(inputs, steps):
    """Yield entry and diagnostics/exit, retaining only six state arrays across frames."""
    entry = inputs.copy()
    for _ in range(steps):
        result = replay(entry)
        yield entry, result
        entry = dict(entry, **{key: result[key] for key in STATE})


def reference(inputs, *, steps):
    trajectory = [result for _, result in frames(inputs, steps)]
    values, rules = {}, {}
    for key in OUTPUTS:
        array = np.stack([result[key] for result in trajectory], axis=1)
        real = array.dtype.kind == 'f'
        values[key] = array.astype(np.float32) if real else array
        rules[key] = dict(kind='float' if real else 'exact')
    return values, rules


def cases(capability, seed):
    """Kernel comparison loader interface. Outputs have leading (environment, frame) axes."""
    for nenv, (name, steps) in product((128, 129), SCENES.items()):
        yield dict(name=f'{name}_{nenv}', capability=capability, nenv=nenv, steps=steps,
                   segments=('sph_density', 'sph_rigid_exchange', 'sph_fluid_step'), models={},
                   inputs=scene(name, nenv, seed), outputs=OUTPUTS, reference=partial(reference, steps=steps))
