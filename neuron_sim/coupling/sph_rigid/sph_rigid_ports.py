"""Frame-local SPH/rigid wiring, not a schedule of whole kernel calls."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.coupling.sph_rigid.sph_rigid_exchange import static as exchange
from neuron_sim.sph.core import sph_step_state as sph

# The ports of the rigid free-motion step, in its binding order. The kernel module of that step needs the
# kernel toolchain, which a plain cpu install does not have, so the names are kept here; a simulator test
# checks that they match the kernel's binding.
_RIGID_READS = ('xpos', 'xquat', 'velocity', 'omega', 'mass', 'body_inertia', 'force', 'torque', 'gravity', 'dt',
                'fixed', 'kinematic')

OPERATOR = Operator(
    name="sph_rigid_ports",
    summary="Frame-local port links between the SPH step, the rigid bodies and the SPH/rigid exchange.",
    reference=(),
    kernel=(),
    static=(),
    host=("Route", "Link", "Ports", "bind_sph_rigid_ports"),
    device_entry=None,
    status="chip",
    internal=False,
)


@dataclass(frozen=True)
class Route:
    """Both transport and sample reaction use this same entry correspondence."""

    env: int
    boundary_id: int
    body_id: int
    sample: int
    wall: int
    body: int


@dataclass(frozen=True)
class Link:
    frame: int
    source: str
    target: str
    channel: int | None = None


@dataclass(frozen=True)
class Ports:
    """Entry-frame links. Only next_state writes frame + 1.

    Gather wall fields once per (env, wall); exchange.reaction is per sample,
    unlike sph.reaction. Rigid force/torque describe the internal consumption
    by exchange, never a second free-motion step. The full SPH step owns the
    particle advance, not the boundary-only particle prediction.
    """

    frame: int
    routes: tuple[Route, ...]
    current: tuple[Link, ...]
    response: tuple[Link, ...]
    reaction: tuple[Link, ...]
    next_state: tuple[Link, ...]

    def check(self, proposed):
        """Check an assembled description against this frame before dispatch."""
        if self.frame != proposed.frame or self.routes != proposed.routes:
            raise ValueError('wrong frame or boundary/body correspondence')
        targets = set()
        for phase in ('current', 'response', 'reaction', 'next_state'):
            links = getattr(proposed, phase)
            for link in links:
                if link.target in targets:
                    raise ValueError(f'duplicate commit: {link.target}')
                targets.add(link.target)
            if links != getattr(self, phase):
                raise ValueError(f'invalid {phase} binding')


def _routes(boundary_id, body_id, boundary_valid, wall_id, wall_body_id):
    valid = np.asarray(boundary_valid)
    if valid.ndim != 2 or valid.dtype.kind != 'b':
        raise ValueError('expected boolean boundary_valid (E,B)')
    samples, bodies, walls, owners = map(np.asarray, (boundary_id, body_id, wall_id, wall_body_id))
    for name, array in (('boundary_id', samples), ('body_id', bodies), ('wall_id', walls),
                        ('wall_body_id', owners)):
        if array.ndim != 2 or len(array) != len(valid) or array.dtype.kind not in 'iu':
            raise ValueError(f'expected environment-major integer {name}')
    if samples.shape != valid.shape or walls.shape != valid.shape:
        raise ValueError('boundary slot shape mismatch')
    for env, enabled in enumerate(valid):
        for ids in (bodies[env], samples[env, enabled]):
            if np.any(ids < 0) or len(np.unique(ids)) != len(ids):
                raise ValueError('negative or duplicate object identity')
        for sample in np.flatnonzero(enabled):
            wall = int(walls[env, sample])
            if not 0 <= wall < owners.shape[1]:
                raise ValueError('wall_id out of range')
            body = int(owners[env, wall])
            if not 0 <= body < bodies.shape[1]:
                raise ValueError('wall_body_id out of range')
            yield Route(env, int(samples[env, sample]), int(bodies[env, body]), int(sample), wall, body)


def bind_sph_rigid_ports(frame, *, boundary_id, body_id, boundary_valid, wall_id, wall_body_id):
    """Bind stable (E,B)/(E,R) IDs through local (E,B)/(E,W) indices afresh.

    Sources read entry state or same-step results. sample.*, wall.* and
    particle.* are read-only views indexed on the indicated axis; next.*
    is the only state commit. Boundary pairs are fresh SPH inputs.
    """
    if isinstance(frame, bool) or not isinstance(frame, (int, np.integer)) or frame < 0:
        raise ValueError('expected nonnegative frame')
    frame = int(frame)
    routes = tuple(_routes(boundary_id, body_id, boundary_valid, wall_id, wall_body_id))
    current, response, reaction, state = [], [], [], []
    aliases = {'pair': 'boundary_pair', 'pair_valid': 'boundary_pair_valid', 'smoothing_length': 'support',
               'body_mass': 'mass', 'inertia': 'body_inertia'}
    channels = {'reference_density': 0, 'pressure_coefficient': 1}
    for name in exchange.BINDING.reads:
        target = 'exchange.' + name
        field = aliases.get(name, name)
        if name == 'fluid_density':
            response.append(Link(frame, 'sph.density', target))
            continue
        if name in channels:
            source = 'sph.material_params'
        elif name in ('boundary_local', 'wall_body_id'):
            source = 'boundary.' + name
        elif name in sph.MODEL_INPUTS:
            source = 'model.' + name
        elif name in ('body_mass', 'inertia') or field not in sph.BINDING.reads:
            source = 'rigid.' + field
        else:
            source = 'sph.' + field
        current.append(Link(frame, source, target, channels.get(name)))
    for field, wall in (('xpos', 'wall_center'), ('velocity', 'wall_vel'), ('omega', 'wall_omega')):
        current.append(Link(frame, 'rigid.' + field, 'sph.' + wall))
    current.append(Link(frame, 'exchange.boundary_pos', 'sph.boundary_pos'))
    current.append(Link(frame, 'exchange.boundary_vel', 'sample.boundary_vel'))
    for name in sph.BOUNDARY_OUTPUTS:
        if name in ('reaction', 'torque'):
            reaction.append(Link(frame, 'sph.' + name, 'wall.' + name))
        else:
            response.append(Link(frame, 'sph.' + name, 'particle.' + name))
    reaction.append(Link(frame, 'exchange.reaction', 'sample.reaction'))
    for name in ('force', 'torque'):
        reaction.append(Link(frame, 'exchange.body_' + name, 'rigid.' + name))
    for name in exchange.STATE:
        source = 'sph.' if name in sph.STATE else 'exchange.'
        state.append(Link(frame, source + name, 'next.' + name))

    reads = {'sph': sph.BINDING.reads, 'rigid': _RIGID_READS, 'exchange': exchange.BINDING.reads,
             'next': exchange.STATE, 'sample': exchange.BINDING.writes,
             'particle': sph.BINDING.writes, 'wall': sph.BINDING.writes}
    entry = {'sph': sph.BINDING.reads, 'rigid': _RIGID_READS, 'exchange': exchange.BINDING.writes,
             'model': sph.MODEL_INPUTS, 'boundary': ('boundary_local', 'wall_body_id')}
    results = {'sph': sph.BINDING.writes, 'exchange': exchange.BINDING.writes}
    for links, sources in ((current, entry), (response, results), (reaction, results), (state, results)):
        for link in links:
            for endpoint, declarations in ((link.source, sources), (link.target, reads)):
                segment, field = endpoint.split('.')
                if field not in declarations[segment]:
                    raise ValueError(f'undeclared port: {endpoint}')
    return Ports(frame, routes, tuple(current), tuple(response), tuple(reaction), tuple(state))
