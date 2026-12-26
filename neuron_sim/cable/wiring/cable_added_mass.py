"""``Options(node_step='added_mass')``: cable_added_mass in place of cable_node_step inside the cable
advance. The nodes are integrated with the transverse added mass of the surrounding fluid; the node mass is
the inverse of the step's ``inv_mass``. ``Options.parameters['cable_added_mass']`` gives ``fluid_density``
and ``area`` (required), ``immersion`` (default 1) and ``fluid_acceleration`` (three components, default
zero)."""

from functools import partial

import numpy as np

from neuron_sim.cable.core.cable_added_mass import kernel as cable_added_mass
from neuron_sim.cable.wiring import _insert
from neuron_sim.primitives.prim_recip import emit_recip_or

HOOK = 'node_step'
HISTORY = False


def emitter(**parameters):
    """The insert for the fluid constants."""
    from neuron_sim.errors import OptionsError

    parameters = dict(parameters)
    given = parameters.pop('fluid_acceleration', (0., 0., 0.))
    try:
        flow = np.asarray(given, np.float64).reshape(-1)
    except (TypeError, ValueError, OverflowError):
        flow = np.zeros(0)
    if np.ndim(given) != 1 or flow.shape != (3,):
        raise OptionsError('cable Options.parameters: cable_added_mass fluid_acceleration must be three finite '
                           'components '
                           f"(Options.parameters['cable_added_mass']['fluid_acceleration']), got {given!r}")
    flow = tuple(_insert.number('cable_added_mass', 'fluid_acceleration', value) for value in flow.tolist())
    values = _insert.scalars('cable_added_mass', parameters, ('fluid_density', 'area'), {'immersion': 1.})
    if values['immersion'] > 1:
        raise OptionsError('cable Options.parameters: cable_added_mass immersion must not exceed one')
    return partial(emit, fluid_acceleration=flow, **values)


def emit(cx, edges, nnode, *, fluid_density, area, immersion, fluid_acceleration):
    """Integrated position and velocity of one chain in ``cx.fields``; held and dead nodes keep theirs."""
    fields = cx.fields
    free = cx.binary('lt', fields['fixed'], 1.)
    cx.issue('mul', free, free, fields['node_valid'])
    held = cx.binary('lt', free, 1.)
    mass = emit_recip_or(cx, fields['inv_mass'], free, 1.)
    flow = cx.temp(nnode, 3)
    for axis, value in enumerate(fluid_acceleration):
        cx.issue('fill', flow.cols(axis), flow.cols(axis), value)
    rest = fields['rest_length']
    constants = {name: _insert.constant(cx, rest, value)
                 for name, value in (('fluid_density', fluid_density), ('area', area), ('immersion', immersion))}
    cx.fields = dict(position=fields['position'], velocity=fields['velocity'], node_mass=mass,
                     node_force=fields['node_force'], fluid_acceleration=flow, dt=fields['dt'], fixed=held,
                     enabled=fields['edge_valid'], **constants)
    cable_added_mass.emit(cx, *zip(*edges, strict=True))
    out = cx.fields
    cx.fields = fields
    fields.update(position=out['position'], velocity=out['velocity'], active=free)
    for tile in (out['added_mass'], out['acceleration'], out['fluid_reaction'], mass, held, flow,
                 *constants.values()):
        cx.release(tile)
