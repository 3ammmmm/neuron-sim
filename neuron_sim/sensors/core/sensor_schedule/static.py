"""Immutable sensor clocks and padded observation history layout."""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil

import numpy as np

from neuron_sim.types import Binding, DisableBit

STAGES = ()
KEY = 'sensor_schedule.channels'
LIMBS = 6
BASE = 2048
HISTORY = ('sensor_clock', 'sensor_wait', 'sensor_queue', 'sensor_queued_step', 'sensor_held', 'sensor_source_step')
BINDING = Binding('sensor_schedule', ('sensor_raw', *HISTORY),
                  (*HISTORY, 'sensor_valid', 'sensor_sample', 'sensor_delivery'))


@dataclass(frozen=True)
class Channel:
    address: int
    width: int
    period: int
    stride: int
    delay: int


def channels(model, interval=None, delay=None):
    """Seconds to exact rational frame periods and first non-early delivery frames.

    A given ``interval`` or ``delay`` is refused with its field name and value when it is not finite
    nonnegative seconds, or is neither a scalar nor one value per sensor."""
    if not model.nsensor or model.opt.disableflags & DisableBit.SENSOR:
        raise ValueError('expected enabled sensors')
    from neuron_sim.errors import OptionsError

    timestep = Fraction(str(model.opt.timestep))
    count = int(model.nsensor)

    def frames(label, given):
        error = OptionsError if label.startswith('sensors Options') else ValueError
        try:
            values = np.asarray(given)
        except (TypeError, ValueError, OverflowError):
            values = np.asarray(None)
        if values.dtype.kind not in 'iuf' or not np.isfinite(values).all() or (values < 0).any():
            raise error(f'{label} must be finite nonnegative seconds, got {given!r}')
        try:
            values = np.broadcast_to(values, (count,))
        except ValueError:
            raise error(f'{label} has shape {values.shape}; expected a scalar or ({count},), one per '
                        'sensor') from None
        return [Fraction(str(value)) / timestep for value in values]

    periods = (frames('model sensor_interval', model.sensor_interval[:, 0]) if interval is None
               else frames('sensors Options.interval: interval', interval))
    delays = (frames('model sensor_delay', model.sensor_delay) if delay is None
              else frames('sensors Options.delay: delay', delay))
    result = []
    for index, (address, width, period, lag) in enumerate(
            zip(model.sensor_adr, model.sensor_dim, periods, delays, strict=True)):
        period = max(Fraction(1), period).limit_denominator(1000000)
        if period.numerator > 2**24 or ceil(lag) >= BASE:
            raise ValueError(f'sensor period or delay exceeds clock capacity: sensor {index} has interval '
                             f'{float(period * timestep):g} s and delay {float(lag * timestep):g} s; the clock holds '
                             f'periods up to 2**24 frames and delays under {BASE} frames')
        result.append(Channel(int(address), int(width), period.numerator, period.denominator, ceil(lag)))
    return tuple(result)


def fields(model, specs=None):
    if specs is None:
        specs = model.stat[KEY]
    count = len(specs)
    width = max(spec.width for spec in specs)
    slots = 1 + max(spec.delay for spec in specs)
    return {
        'sensor_raw': ((model.nsensordata,), 'real', 0),
        'sensor_clock': ((LIMBS,), 'int', 0),
        'sensor_wait': ((count,), 'int', 0),
        'sensor_queue': ((count, slots, width), 'real', 0),
        'sensor_queued_step': ((count, slots, LIMBS), 'int', -1),
        'sensor_held': ((model.nsensordata,), 'real', 0),
        'sensor_source_step': ((count, LIMBS), 'int', -1),
        'sensor_valid': ((count,), 'int', 0),
        'sensor_sample': ((count,), 'int', 0),
        'sensor_delivery': ((count,), 'int', 0),
    }
