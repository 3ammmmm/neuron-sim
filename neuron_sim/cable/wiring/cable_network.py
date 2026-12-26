"""``Options(chain='network')``: cable_network in place of cable_full_step inside the cable advance. Each
chain is advanced as unilateral spring-damper branches between its nodes (no bending, no compression); the
cable step state holds ordered chains, so the branches are the chain's segments and a branched graph is not
represented. The node mass is the inverse of the step's ``inv_mass``; nodes with no mobility are held."""

from neuron_sim.cable.core.cable_network import kernel as cable_network
from neuron_sim.cable.wiring import _insert
from neuron_sim.primitives.prim_recip import emit_recip_or

HOOK = 'chain'
HISTORY = False


def emitter(**parameters):
    """The insert; cable_network has no scalar constants."""
    _insert.scalars('cable_network', parameters, (), {})
    return emit


def emit(cx, edges, nnode):
    """Tension, nodal loads, reaction and the integrated nodes of one chain in ``cx.fields``."""
    fields = cx.fields
    held = cx.binary('le', fields['inv_mass'], 0.)
    one = _insert.constant(cx, held, 1.)
    cx.issue('copy_if', held, one, fields['fixed'])
    dead = cx.binary('lt', fields['node_valid'], 1.)
    cx.issue('copy_if', held, one, dead)
    free = cx.binary('lt', held, 1.)
    mass = emit_recip_or(cx, fields['inv_mass'], free, 1.)
    cx.fields = dict(position=fields['position'], velocity=fields['velocity'], node_mass=mass,
                     external_force=fields['external_force'], dt=fields['dt'], fixed=held,
                     rest_length=fields['rest_length'], stiffness=fields['stiffness'], damping=fields['damping'],
                     edge_enabled=fields['edge_enabled'])
    cable_network.emit(cx, edges, nnode)
    out = cx.fields
    cx.fields = fields
    fields.update({name: out[name] for name in ('tension', 'node_force', 'reaction', 'position', 'velocity')})
    for tile in (out['force_start'], out['force_end'], out['support_load'], one, dead, free, mass):
        cx.release(tile)
