"""``Options(bending='anisotropic')``: the cable_anisotropic_bending law in place of cable_bending inside the
cable advance. Every hinge bends about two axes of the plane normal to its tangent bisector: the first is the
mean material director of its two segments (``cable_material``) in that plane, the second completes the frame.
The stiffness about the first axis is the ``bending_stiffness`` control of the node, about the second
``ratio`` times it; ``rest_director`` and ``rest_binormal`` are the signed rest curvatures.
``Options.parameters['cable_anisotropic_bending']`` gives ``ratio`` (required), ``rest_director`` and
``rest_binormal`` (default 0). The ``rest_position`` control is not used by this law."""

from functools import partial

from neuron_sim.cable.core.cable_anisotropic_bending import kernel as cable_anisotropic_bending
from neuron_sim.cable.core.cable_axial_force.kernel import _unit_and_length
from neuron_sim.cable.wiring import _insert
from neuron_sim.primitives.vector_math.kernel import _release, _scale, emit_cross, emit_dot3

HOOK = 'bending'
HISTORY = False
READS = ('cable_material',)
WRITES = ()


def emitter(**parameters):
    """The insert for ``ratio`` (required), ``rest_director`` and ``rest_binormal`` (signed, default 0)."""
    parameters = dict(parameters)
    rest = _insert.signed('cable_anisotropic_bending', parameters, {'rest_director': 0., 'rest_binormal': 0.})
    values = _insert.scalars('cable_anisotropic_bending', parameters, ('ratio',), {})
    return partial(emit, **values, **rest)


def _frame(cx, position, material, nnode):
    """Hinge frames ``(nnode, 6)`` of one chain: the mean director of the two segments of every interior node
    with its bisector component removed, then the bisector cross that axis; zero on the end rows."""
    frame = cx.temp(nnode, 6)
    cx.issue('fill', frame, frame, 0.)
    if nnode < 3:
        return frame
    count, middle = nnode - 1, nnode - 2
    tangent = cx.binary('sub', position.rows(1, count), position.rows(0, count))
    _release(cx, *_unit_and_length(cx, tangent))
    bisector = cx.binary('add', tangent.rows(0, middle), tangent.rows(1, middle))
    _release(cx, *_unit_and_length(cx, bisector))
    axis = cx.binary('add', material.rows(0, middle), material.rows(1, middle))
    along = emit_dot3(cx, axis, bisector)
    normal = _scale(cx, along, bisector)
    cx.issue('sub', axis, axis, normal)
    other = emit_cross(cx, bisector, axis)
    cx.issue('copy', frame.rows(1, middle).cols(0, 3), axis)
    cx.issue('copy', frame.rows(1, middle).cols(3, 3), other)
    _release(cx, tangent, bisector, axis, along, normal, other)
    return frame


def emit(cx, starts, ends, enabled, *, ratio, rest_director, rest_binormal):
    """Bending loads of one chain (a new tile); hinges with a segment outside ``enabled`` carry no stiffness."""
    fields = cx.fields
    nnode = fields['position'].shape[0]
    hinge = _insert.hinges(cx, enabled, nnode)
    stiffness = cx.temp(nnode, 2)
    cx.issue('mul', stiffness.cols(0), fields['bending_stiffness'], hinge)
    cx.issue('scale', stiffness.cols(1), stiffness.cols(0), ratio)
    rest = cx.temp(nnode, 2)
    cx.issue('fill', rest.cols(0), rest.cols(0), rest_director)
    cx.issue('fill', rest.cols(1), rest.cols(1), rest_binormal)
    frame = _frame(cx, fields['position'], fields['cable_material'], nnode)
    cx.fields = dict(position=fields['position'], frame=frame, stiffness=stiffness, rest_curvature=rest)
    cable_anisotropic_bending.emit(cx, starts, ends)
    out = cx.fields
    cx.fields = fields
    _release(cx, hinge, stiffness, rest, frame)
    for name in cable_anisotropic_bending.BINDING.writes:
        if name != 'node_force':
            cx.release(out[name])
    return out['node_force']
