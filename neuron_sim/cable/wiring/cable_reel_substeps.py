"""``Options(reel='substeps')``: cable_reel_substeps in place of cable_winch inside the cable advance. The drum
length of every segment follows a piecewise-linear command within the step, sampled at the end of each of
``substeps`` equal substeps, and every substep projects the nodes with the advance's sweep count. The command
knots are the segment's ``length`` control plus ``knots[k]`` times its payout over the step (``speed`` control
times ``dt``), at the fractions ``knot_times[k]`` of the step. ``Options.parameters['cable_reel_substeps']``
gives ``substeps`` (positive integer, required), ``knots`` (default ``(1.0,)``: the winch's payout reached
linearly at the end of the step) and ``knot_times`` (increasing fractions in (0, 1] ending at 1; default
uniform). The snapshot reports the final drum length, its net change, the tension of the last substep and the
work summed over the substeps."""

from functools import partial

import numpy as np

from neuron_sim.cable.supports.cable_reel_substeps import kernel as cable_reel_substeps
from neuron_sim.cable.wiring import _insert

HOOK = 'reel'
HISTORY = False
TIMESTEP = True
_HISTORIES = ('length_history', 'change_history', 'tension_history', 'work_history')


def emitter(timestep, **parameters):
    """The insert for ``substeps``, ``knots`` and ``knot_times`` with the model timestep ``timestep``."""
    from neuron_sim.errors import OptionsError

    unknown = set(parameters) - {'substeps', 'knots', 'knot_times'}
    if unknown:
        raise OptionsError('cable Options.parameters: cable_reel_substeps takes no parameter '
                           f'{", ".join(sorted(unknown))}')
    substeps = parameters.get('substeps')
    if isinstance(substeps, bool) or not isinstance(substeps, (int, np.integer)) or substeps < 1:
        raise OptionsError("cable Options.parameters: cable_reel_substeps needs "
                           "Options.parameters['cable_reel_substeps'] substeps, "
                           'a positive integer')
    given = parameters.get('knots', (1.0,))
    try:
        knots = np.atleast_1d(np.asarray(given, np.float64))
    except (TypeError, ValueError, OverflowError):
        knots = None
    if knots is None or knots.ndim != 1 or np.asarray(given).dtype == bool:
        raise OptionsError("cable Options.parameters: cable_reel_substeps knots must be a sequence of finite numbers "
                           f"(Options.parameters['cable_reel_substeps']['knots']), got {given!r}")
    knots = tuple(_insert.number('cable_reel_substeps', 'knots', value) for value in knots.tolist())
    count = len(knots)
    times = parameters.get('knot_times')
    try:
        times = (np.linspace(0, 1, count + 1, dtype=np.float32)[1:] if times is None
                 else np.atleast_1d(np.asarray(times, np.float32)))
    except (TypeError, ValueError, OverflowError):
        raise OptionsError("cable Options.parameters: cable_reel_substeps knot_times must be increasing fractions in "
                           "(0, 1] ending at 1 "
                           f"(Options.parameters['cable_reel_substeps']['knot_times']), got {times!r}") from None
    if (not count or not np.isfinite(knots).all() or times.shape != (count,) or times[-1] != 1 or times[0] <= 0
            or not np.all(np.diff(times) > 0)):
        raise OptionsError('cable Options.parameters: cable_reel_substeps needs finite knots and increasing '
                           'knot_times in (0, 1] '
                           'ending at 1, one per knot')
    step = float(np.float32(timestep) / np.float32(substeps))
    return partial(emit, knots=knots, times=tuple(times), step=step, substeps=int(substeps))


def emit(cx, edges, iterations, *, knots, times, step, substeps):
    """Substepped drum lengths and projections of one chain in ``cx.fields``; segments outside the edge mask
    keep their inactive length."""
    fields = cx.fields
    length = fields['initial_length']
    payout = cx.binary('mul_rows', fields['speed'], fields['dt'])
    command = cx.temp(length.shape[0], len(knots))
    for column, fraction in enumerate(knots):
        target = command.cols(column)
        cx.issue('scale', target, payout, fraction)
        cx.issue('add', target, length, target)
    cx.release(payout)
    model = cable_reel_substeps.ReelSpec(fields['initial_position'].shape[0], tuple(edges), times, step, substeps,
                                         iterations)
    cx.fields = dict(position=fields['initial_position'], velocity=fields['initial_velocity'],
                     inv_mass=fields['inv_mass'], length=length, command=command, min_length=fields['min_length'],
                     max_length=fields['max_length'], external_force=fields['external_force'])
    cable_reel_substeps.emit(cx, model)
    out = cx.fields
    cx.fields = fields
    for name in _HISTORIES:
        cx.release(out[name])
    cx.release(command)
    fields.update({name: out[name] for name in ('length', 'actual_change', 'tension', 'work', 'reaction', 'position',
                                                'velocity', 'no_response')})
