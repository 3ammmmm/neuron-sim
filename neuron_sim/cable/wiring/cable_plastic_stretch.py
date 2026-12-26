"""``Options(axial='plastic')``: the cable_plastic_stretch law in place of the axial spring-damper of
cable_axial_step inside the cable advance. Yield tension and hardening are scalars of
``Options.parameters['cable_plastic_stretch']``; the plastic history is the segment ``plastic_stretch`` of
the cable state, read before and written after every step. The law has no damping term."""

from functools import partial

from neuron_sim.cable.core.cable_plastic_stretch import kernel as cable_plastic_stretch
from neuron_sim.cable.wiring import _insert

HOOK = 'axial'
HISTORY = True


def emitter(**parameters):
    """The insert for ``yield_tension`` (required) and ``hardening`` (default 0)."""
    values = _insert.scalars('cable_plastic_stretch', parameters, ('yield_tension',), {'hardening': 0.})
    return partial(emit, **values)


def emit(cx, edges, nnode, *, yield_tension, hardening):
    """Tension, edge mask, nodal loads and updated history of one chain in ``cx.fields``."""
    fields = cx.fields
    count = len(edges)
    mask = _insert.enabled(cx, *zip(*edges, strict=True))
    rest, history = fields['rest_length'], fields['history']
    cx.fields = dict(position=fields['position'], reference_length=rest, stiffness=fields['stiffness'],
                     yield_tension=_insert.constant(cx, rest, yield_tension),
                     hardening=_insert.constant(cx, rest, hardening), plastic_stretch=history.rows(0, count),
                     valid=mask)
    cable_plastic_stretch.emit(cx, edges)
    out = cx.fields
    cx.fields = fields
    updated = cx.binary('copy', history)
    cx.issue('copy_if', updated.rows(0, count), out['plastic_stretch'], mask)
    fields.update(tension=out['tension'], node_force=out['node_force'], edge_valid=mask, history=updated)
    for name in ('yield_tension', 'hardening', 'length', 'trial_tension', 'yielded', 'plastic_stretch',
                 'rest_length', 'elastic_stretch', 'force_start', 'force_end', 'no_response'):
        cx.release(out[name])
