"""``Options(axial='thermal')``: the cable_thermal_strain law in place of the axial spring-damper of
cable_axial_step inside the cable advance. The rest length of every segment grows with the mean temperature
of its two nodes; the rate of that growth, from ``cable_previous_temperature`` to
``cable_node_temperature``, enters the damping. ``Options.parameters['cable_thermal_strain']`` gives
``expansion`` (required), ``reference_temperature`` (default 0) and ``tension_only`` (default False);
``expansion`` and ``reference_temperature`` are any finite values, negative ones included. The program writes
the temperatures it used as ``cable_previous_temperature``."""

from functools import partial

from neuron_sim.cable.thermal.cable_thermal_strain import kernel as cable_thermal_strain
from neuron_sim.cable.wiring import _insert

HOOK = 'axial'
HISTORY = False
THERMAL = True


def emitter(**parameters):
    """The insert for ``expansion`` (signed, required), ``reference_temperature`` (signed, default 0) and
    ``tension_only`` (bool)."""
    from neuron_sim.errors import OptionsError

    parameters = dict(parameters)
    tension_only = parameters.pop('tension_only', False)
    if not isinstance(tension_only, bool):
        raise OptionsError('cable Options.parameters: cable_thermal_strain tension_only must be a bool')
    # names only: unknown and missing parameters; the values are signed and checked below
    _insert.scalars('cable_thermal_strain', {name: 0. for name in parameters}, ('expansion',),
                    {'reference_temperature': 0.})
    values = _insert.signed('cable_thermal_strain', parameters, {'expansion': 0., 'reference_temperature': 0.})
    return partial(emit, tension_only=tension_only, **values)


def emit(cx, edges, nnode, *, expansion, reference_temperature, tension_only):
    """Tension, edge mask and nodal loads of one chain in ``cx.fields``; disabled edges carry no stiffness or
    damping."""
    fields = cx.fields
    mask = _insert.enabled(cx, *zip(*edges, strict=True))
    rest, temperature = fields['rest_length'], fields['temperature']
    cx.fields = dict(position=fields['position'], velocity=fields['velocity'], rest_length=rest,
                     stiffness=cx.select(mask, fields['stiffness'], 0.),
                     damping=cx.select(mask, fields['damping'], 0.),
                     expansion=_insert.constant(cx, rest, expansion), temperature=temperature,
                     previous_temperature=fields['previous_temperature'],
                     reference_temperature=_insert.constant(cx, temperature, reference_temperature),
                     dt=fields['dt'].rows(0, 1), fixed=fields['fixed'],
                     tension_only=_insert.constant(cx, rest, tension_only))
    cable_thermal_strain.emit(cx, edges)
    out = cx.fields
    cx.fields = fields
    fields.update(tension=out['tension'], node_force=out['node_force'], edge_valid=mask)
    for name in ('stiffness', 'damping', 'expansion', 'reference_temperature', 'tension_only', 'thermal_extension',
                 'reference_length', 'reference_rate', 'extension', 'extension_rate', 'reaction'):
        cx.release(out[name])
