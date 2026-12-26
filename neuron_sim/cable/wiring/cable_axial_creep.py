"""``Options(axial='creep')``: the cable_axial_creep law in place of the axial spring-damper of
cable_axial_step inside the cable advance. The creep rate is a scalar of
``Options.parameters['cable_axial_creep']``; the permanent extension is the segment ``plastic_stretch`` of
the cable state, read before and written after every step. The law has no damping term."""

from functools import partial

from neuron_sim.cable.core.cable_axial_creep import kernel as cable_axial_creep
from neuron_sim.cable.wiring import _insert

HOOK = 'axial'
HISTORY = True


def emitter(**parameters):
    """The insert for ``creep_rate`` (required)."""
    return partial(emit, **_insert.scalars('cable_axial_creep', parameters, ('creep_rate',), {}))


def emit(cx, edges, nnode, *, creep_rate):
    """Tension, edge mask, nodal loads and updated permanent extension of one chain in ``cx.fields``."""
    fields = cx.fields
    count = len(edges)
    mask = _insert.enabled(cx, *zip(*edges, strict=True))
    rest, history = fields['rest_length'], fields['history']
    cx.fields = dict(position=fields['position'], reference_length=rest, stiffness=fields['stiffness'],
                     creep_rate=_insert.constant(cx, rest, creep_rate),
                     permanent_extension=history.rows(0, count), dt=fields['dt'].rows(0, count), edge_valid=mask,
                     fixed=fields['fixed'])
    cable_axial_creep.emit(cx, edges, nnode)
    out = cx.fields
    cx.fields = fields
    updated = cx.binary('copy', history)
    cx.issue('copy_if', updated.rows(0, count), out['permanent_extension'], mask)
    fields.update(tension=out['tension'], node_force=out['node_force'], edge_valid=mask, history=updated)
    for name in ('creep_rate', 'length', 'trial_tension', 'permanent_extension', 'rest_length', 'reaction'):
        cx.release(out[name])
