"""``Options(axial='implicit')``: cable_axial_implicit in place of cable_axial_step inside the cable advance.
The backward Euler axial solve takes the spring, damping and nodal loads of the step (bending loads
included) and integrates the nodes itself. ``Options.parameters['cable_axial_implicit']`` may set
``iterations`` (default 3) and ``tension_only`` (default False); the operator's loops are unrolled into
the fused program."""

from functools import partial

from neuron_sim.cable.core.cable_axial_implicit import kernel as cable_axial_implicit
from neuron_sim.cable.wiring import _insert

HOOK = 'advance'
HISTORY = False


def emitter(**parameters):
    """The insert for ``iterations`` (positive integer) and ``tension_only`` (bool)."""
    from neuron_sim.errors import OptionsError

    unknown = set(parameters) - {'iterations', 'tension_only'}
    if unknown:
        raise OptionsError('cable Options.parameters: cable_axial_implicit takes no parameter '
                           f'{", ".join(sorted(unknown))}')
    iterations = parameters.get('iterations', 3)
    tension_only = parameters.get('tension_only', False)
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise OptionsError('cable Options.parameters: cable_axial_implicit iterations must be a positive integer')
    if not isinstance(tension_only, bool):
        raise OptionsError('cable Options.parameters: cable_axial_implicit tension_only must be a bool')
    return partial(emit, iterations=iterations, tension_only=tension_only)


def emit(cx, edges, nnode, *, iterations, tension_only):
    """Tension, nodal loads and the integrated nodes of one chain in ``cx.fields``. Disabled edges carry
    no stiffness or damping; dead slots are held."""
    fields = cx.fields
    mask = _insert.enabled(cx, *zip(*edges, strict=True))
    rest = fields['rest_length']
    held = cx.select(fields['node_valid'], fields['fixed'], 1.)
    cx.fields = dict(position=fields['position'], velocity=fields['velocity'], inv_mass=fields['inv_mass'],
                     rest_length=rest, stiffness=cx.select(mask, fields['stiffness'], 0.),
                     damping=cx.select(mask, fields['damping'], 0.), external_force=fields['external_force'],
                     dt=fields['dt'].rows(0, 1), tension_only=_insert.constant(cx, rest, tension_only), fixed=held,
                     moving=fields['moving'])
    initial, start, stop, finish = cable_axial_implicit.emit(cx, edges)
    _insert.unroll(cx, initial, start, stop, finish, iterations, 2 * len(edges) + 1)
    out = cx.fields
    cx.fields = fields
    fields.update(tension=out['tension'], node_force=out['node_force'], position=out['position'],
                  velocity=out['velocity'], edge_valid=mask, active=cx.binary('copy', fields['node_valid']))
    cx.release(out['reaction'])
