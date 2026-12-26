"""``Options(reel='dual')``: cable_dual_reel in place of cable_winch inside the cable advance. Every cable is paid
out or taken in at both of its ends from one material budget: the end requests are the ``speed`` controls of the
first and last segment times ``dt`` (positive feeds), the deployed span is the sum of the segment ``length``
controls, which also weight how the new span is shared among the segments, and the ends move with the velocity
they have. The material interval ``[start, end]`` of the span (in the node ``arc`` coordinate) is the added step
field ``cable_reel_interval``, read and written by the advance. ``Options.parameters['cable_dual_reel']`` gives
``capacity`` (the material budget, required) and ``travel`` (the stroke one end may move in a step, required).
The new segment lengths are the ``length`` of the snapshot; the end changes and drive works are reported on the
first and last segment. Every cable fills all its node slots (the end nodes are the first and last slot)."""

from functools import partial

import numpy as np

from neuron_sim.cable.supports.cable_dual_reel import kernel as cable_dual_reel
from neuron_sim.cable.wiring import _insert

HOOK = 'reel'
HISTORY = False
READS = ('cable_reel_interval',)
WRITES = ('cable_reel_interval',)


def emitter(**parameters):
    """The insert for ``capacity`` and ``travel`` (both required)."""
    values = _insert.scalars('cable_dual_reel', parameters, ('capacity', 'travel'), {})
    return partial(emit, **values)


def check(target):
    """Refuse a grid on which a cable does not fill all its node slots."""
    from neuron_sim.errors import OptionsError

    if not (np.asarray(target['node_id']) >= 0).all():
        raise OptionsError("cable Options.reel: reel='dual' needs every cable to fill all its node slots")


def interval(target, groups, dtype):
    """Initial ``cable_reel_interval`` (env, cable, 2): the ``arc`` of the first and last node slot."""
    arc = np.asarray(target['arc'], dtype)
    return np.stack((arc[..., 0], arc[..., -1]), axis=-1)


def _ends(cx, tile):
    rows = tile.shape[0]
    pair = cx.temp(2, tile.shape[1])
    for side, row in enumerate((0, rows - 1)):
        cx.issue('copy', pair.rows(side, 1), tile.rows(row, 1))
    return pair


def _on_ends(cx, like, pair):
    """A segment tile with the two end values of ``pair`` on the first and last segment (added when they meet)."""
    count = like.shape[0]
    out = cx.binary('fill', like, 0.)
    for side, row in enumerate((0, count - 1)):
        cx.issue('add', out.rows(row, 1), out.rows(row, 1), pair.rows(side, 1))
    return out


def emit(cx, edges, iterations, *, capacity, travel):
    """Lengths, changes, tensions, works, reactions and the projected nodes of one chain in ``cx.fields``, and
    its new ``cable_reel_interval``."""
    fields = cx.fields
    lengths, step = fields['initial_length'], fields['dt']
    count = lengths.shape[0]
    deployed = cx.binary('copy', lengths.rows(0, 1))
    for row in range(1, count):
        cx.issue('add', deployed, deployed, lengths.rows(row, 1))
    request = _ends(cx, fields['speed'])
    cx.issue('mul_rows', request, request, step)
    span = fields['cable_reel_interval']
    cx.fields = dict(position=fields['initial_position'], velocity=fields['initial_velocity'],
                     origin=cx.binary('copy', span.cols(0)), deployed=deployed,
                     reverse=cx.binary('copy', fields['reverse']), inv_mass=fields['inv_mass'], segment_weight=lengths,
                     capacity=_insert.constant(cx, deployed, capacity), request=request,
                     travel=_insert.constant(cx, request, travel),
                     endpoint_position=_ends(cx, fields['initial_position']),
                     endpoint_velocity=_ends(cx, fields['initial_velocity']), external_force=fields['external_force'],
                     dt=step)
    cable_dual_reel.emit(cx, iterations)
    out = cx.fields
    cx.fields = fields
    interval = cx.temp(1, 2)
    for col in range(2):
        cx.issue('copy', interval.cols(col), out['interval'].rows(col, 1))
    fields.update(length=out['reference_length'], actual_change=_on_ends(cx, lengths, out['actual_change']),
                  work=_on_ends(cx, lengths, out['work']), tension=out['tension'], reaction=out['reaction'],
                  position=out['position'], velocity=out['velocity'], no_response=out['no_response'],
                  cable_reel_interval=interval)
