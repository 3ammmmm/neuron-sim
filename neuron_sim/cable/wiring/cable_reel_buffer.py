"""``Options(reel='buffer')``: cable_reel_buffer in place of the drum update of cable_winch inside the cable advance.
Every segment's drum (the ``length``, ``speed``, ``min_length`` and ``max_length`` controls, as for the winch) feeds
its span over a sliding buffer on a spring-damper with travel stops; the free span is the distance of the segment's
nodes in the prediction of the advance and its axial inverse mass the sum of theirs. The buffer displacement and
speed of every segment are the added step fields ``cable_reel_displacement`` and ``cable_reel_speed`` (on the
segment's lower live slot), read and written by the advance. The nodes are then projected by
cable_tension_limit onto the effective lengths (drum length plus displacement), as the winch projects them onto
its drum lengths. ``Options.parameters['cable_reel_buffer']`` gives ``mass`` (the slider mass, required),
``stiffness``, ``damping`` (default 0) and the stops ``lower``, ``upper`` (default 0: a locked buffer). The
snapshot reports the drum length, its change, the span tension and the drive work of the buffer step."""

from functools import partial

import numpy as np

from neuron_sim.cable.core.cable_axial_force.kernel import _unit_and_length
from neuron_sim.cable.core.cable_tension_limit import kernel as cable_tension_limit
from neuron_sim.cable.supports.cable_reel_buffer import kernel as cable_reel_buffer
from neuron_sim.cable.wiring import _insert

HOOK = 'reel'
HISTORY = False
READS = ('cable_reel_displacement', 'cable_reel_speed')
WRITES = ('cable_reel_displacement', 'cable_reel_speed')
_UNUSED = ('unexecuted', 'effective_change', 'energy_change', 'stop_force', 'support_reaction', 'support_work',
           'limit', 'released')


def emitter(**parameters):
    """The insert for ``mass`` (required, positive), ``stiffness``, ``damping`` and the stops ``lower`` <=
    ``upper``."""
    from neuron_sim.errors import OptionsError

    parameters = dict(parameters)
    stops = _insert.signed('cable_reel_buffer', parameters, {'lower': 0., 'upper': 0.})
    values = _insert.scalars('cable_reel_buffer', parameters, ('mass',), {'stiffness': 0., 'damping': 0.})
    if values['mass'] <= 0 or stops['lower'] > stops['upper']:
        raise OptionsError('cable Options.parameters: cable_reel_buffer needs a positive mass and lower <= upper')
    return partial(emit, **values, **stops)


def _padded(cx, nodes, segments):
    """A node tile: the segment values on their rows, the last row kept from ``nodes``."""
    out = cx.binary('copy', nodes)
    cx.issue('copy', out.rows(0, segments.shape[0]), segments)
    return out


def emit(cx, edges, iterations, *, mass, stiffness, damping, lower, upper):
    """Drum and buffer step of every segment of one chain, then the projection of its nodes, in ``cx.fields``;
    segments outside the edge mask keep their buffer state and stay inactive."""
    fields = cx.fields
    count = len(edges)
    edge, weights, predicted = fields['edge_valid'], fields['inv_mass'], fields['predicted']
    delta = cx.binary('sub', predicted.rows(1, count), predicted.rows(0, count))
    span, valid = _unit_and_length(cx, delta)
    cx.release(valid)
    totals = cx.binary('add', weights.rows(0, count), weights.rows(1, count))
    zero = cx.binary('fill', span, 0.)
    held = {name: fields[name].rows(0, count) for name in READS}
    dt = cx.binary('fill', span, 1.)
    cx.issue('mul_rows', dt, dt, fields['dt'])
    cx.fields = dict(predicted_length=cx.select(edge, span, 0.), inv_mass=totals,
                     length=cx.select(edge, fields['initial_length'], 0.), speed=fields['speed'],
                     min_length=cx.select(edge, fields['min_length'], 0.),
                     max_length=cx.select(edge, fields['max_length'], 0.),
                     displacement=cx.select(edge, held['cable_reel_displacement'], 0.),
                     buffer_speed=cx.select(edge, held['cable_reel_speed'], 0.),
                     mass=_insert.constant(cx, zero, mass), stiffness=_insert.constant(cx, zero, stiffness),
                     damping=_insert.constant(cx, zero, damping), lower=_insert.constant(cx, zero, lower),
                     upper=_insert.constant(cx, zero, upper), dt=dt)
    cable_reel_buffer.emit(cx)
    out = cx.fields
    for name in _UNUSED:
        cx.release(out[name])
    inactive = cx.binary('fill', span, float(np.finfo(np.float32).max))
    cx.fields = dict(initial_position=fields['initial_position'], initial_velocity=fields['initial_velocity'],
                     inv_mass=weights, max_length=cx.select(edge, out['effective_length'], inactive),
                     external_force=fields['external_force'], dt=fields['dt'])
    cable_tension_limit.emit(cx, edges, iterations)
    projected = cx.fields
    cx.fields = fields
    cx.release(projected.pop('predicted_position'))
    cx.release(projected['tension'])
    displacement = cx.select(edge, out['displacement'], held['cable_reel_displacement'])
    speed = cx.select(edge, out['buffer_speed'], held['cable_reel_speed'])
    fields.update(length=out['length'], actual_change=out['actual_change'], tension=out['tension'],
                  work=out['work'], no_response=out['no_response'], position=projected['position'],
                  velocity=projected['velocity'], reaction=projected['reaction'],
                  cable_reel_displacement=_padded(cx, fields['cable_reel_displacement'], displacement),
                  cable_reel_speed=_padded(cx, fields['cable_reel_speed'], speed))
