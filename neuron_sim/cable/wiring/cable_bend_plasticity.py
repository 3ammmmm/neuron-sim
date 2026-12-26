"""``Options(bending='plastic')``: the cable_bend_plasticity law in place of cable_bending inside the cable
advance. Hinges bend elastoplastically about the averaged material director and binormal of their segments
(``cable_material``); the permanent curvature and the accumulated plastic history of every node are the added
step fields ``cable_plastic_curvature`` and ``cable_bend_history``, read before and written after every step.
The elastic stiffness is the ``bending_stiffness`` control of the node; ``Options.parameters
['cable_bend_plasticity']`` gives ``yield_curvature`` (required) and ``hardening`` (Nm, default 0). The rest
shape is the permanent curvature (straight at zero); the ``rest_position`` control is not used by this law."""

from functools import partial

from neuron_sim.cable.core.cable_bend_plasticity import kernel as cable_bend_plasticity
from neuron_sim.cable.wiring import _insert

HOOK = 'bending'
HISTORY = False
READS = ('cable_material', 'cable_plastic_curvature', 'cable_bend_history')
WRITES = ('cable_plastic_curvature', 'cable_bend_history')
_KEPT = ('node_force', 'plastic_curvature', 'history')


def emitter(**parameters):
    """The insert for ``yield_curvature`` (required) and ``hardening`` (default 0)."""
    values = _insert.scalars('cable_bend_plasticity', parameters, ('yield_curvature',), {'hardening': 0.})
    return partial(emit, **values)


def emit(cx, starts, ends, enabled, *, yield_curvature, hardening):
    """Bending loads of one chain (a new tile); the updated permanent curvature and history replace the chain's
    ``cable_plastic_curvature`` and ``cable_bend_history``. Hinges with a segment outside ``enabled`` carry no
    stiffness and keep their state."""
    fields = cx.fields
    nnode = fields['position'].shape[0]
    hinge = _insert.hinges(cx, enabled, nnode)
    stiffness = cx.binary('mul', fields['bending_stiffness'], hinge)
    cx.release(hinge)
    cx.fields = dict(position=fields['position'], material=fields['cable_material'].rows(0, len(starts)),
                     stiffness=stiffness, yield_curvature=_insert.constant(cx, stiffness, yield_curvature),
                     hardening=_insert.constant(cx, stiffness, hardening),
                     plastic_curvature=fields['cable_plastic_curvature'], history=fields['cable_bend_history'],
                     fixed=fields['fixed'])
    constants = tuple(cx.fields[name] for name in ('stiffness', 'yield_curvature', 'hardening'))
    cable_bend_plasticity.emit(cx, starts, ends)
    out = cx.fields
    cx.fields = fields
    for tile in constants:
        cx.release(tile)
    for name in cable_bend_plasticity.BINDING.writes:
        if name not in _KEPT:
            cx.release(out[name])
    fields.update(cable_plastic_curvature=out['plastic_curvature'], cable_bend_history=out['history'])
    return out['node_force']
