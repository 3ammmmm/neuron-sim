"""One drive frame, with optional A/B pressure blocks in the activation state."""

from dataclasses import replace

import numpy as np

from neuron_sim.actuation.core.actuation import static as actuation
from neuron_sim.types import BiasType, Binding, DynType, GainType, Model

STAGES = actuation.STAGES
BINDING = Binding('general_drive_step', reads=actuation.BINDING.reads,
                  writes=(*actuation.BINDING.writes, 'act'))


def with_chambers(m: Model, actuator_id, *, area, volume0, bulk_modulus, valve_coef, leak_coef,
                  forcerange, supply_pressure, return_pressure, substeps=1) -> Model:
    """Replace unit motors before make_data; append A/B pairs in actuator_id order.

    Parameters follow dual_chamber_drive, with constant supply and return per drive.
    Chamber bounds precede the shared tendon, actuator and joint force limits.
    Each value must be finite in the model's precision and in float32 (the device kernels' precision),
    area and bulk modulus positive in both, and forcerange rows ordered; a refusal names the field.
    """
    actuation.tables(m)
    ids = np.asarray(actuator_id)
    count = ids.size
    if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or not count or np.unique(ids).size != count
            or np.any(ids < 0) or np.any(ids >= m.nactuator)):
        raise ValueError('expected unique chamber actuator IDs in range')
    if (np.any(m.actuator_dyntype[ids] != DynType.NONE) or np.any(m.actuator_actnum[ids])
            or np.any(m.actuator_gaintype[ids] != GainType.FIXED) or np.any(m.actuator_gainprm[ids, 0] != 1)
            or np.any(m.actuator_biastype[ids] != BiasType.NONE)):
        raise ValueError('chambers require stateless unit motors')
    if isinstance(substeps, bool) or not isinstance(substeps, (int, np.integer)) or substeps < 1:
        raise ValueError('expected positive integer substeps')
    given = {'area': area, 'volume0': volume0, 'bulk_modulus': bulk_modulus, 'valve_coef': valve_coef,
             'leak_coef': leak_coef, 'forcerange': forcerange}
    _check_precision(given, m.dtype, positive=('area', 'bulk_modulus'))
    _check_precision({'supply_pressure': supply_pressure, 'return_pressure': return_pressure}, m.dtype)
    with np.errstate(over='ignore', under='ignore'):
        arrays = dict(m.arrays, chamber_id=ids, chamber_area=np.asarray(area, m.dtype),
                      chamber_volume0=np.asarray(volume0, m.dtype), chamber_bulk=np.asarray(bulk_modulus, m.dtype),
                      chamber_valve=np.asarray(valve_coef, m.dtype), chamber_leak=np.asarray(leak_coef, m.dtype),
                      chamber_bounds=np.asarray(forcerange, m.dtype))
        for name, pressure in [('chamber_supply', supply_pressure), ('chamber_return', return_pressure)]:
            arrays[name] = np.broadcast_to(np.asarray(pressure, m.dtype), (count,)).copy()
    for name, value in [('actuator_actadr', m.na + 2 * np.arange(count)), ('actuator_actnum', 2),
                        ('actuator_dyntype', DynType.USER)]:
        arrays[name] = m.arrays[name].copy()
        arrays[name][ids] = value
    return replace(m, arrays=arrays, sizes=dict(m.sizes, na=m.na + 2 * count, chamber_substeps=int(substeps)))


def _check_precision(fields, dtype, positive=()):
    """Refuse chamber values that do not survive the model's precision or float32, naming the field.

    The device kernels take float32 even for a float64 model, so a value finite in float64 that
    overflows float32, or a small positive area or bulk modulus that underflows to zero, is refused
    here instead of failing at the first step for the whole batch. ``forcerange`` rows must stay
    ordered after the cast.
    """
    from neuron_sim.errors import OptionsError

    for target in dict.fromkeys((np.dtype(dtype), np.dtype(np.float32))):
        for name, value in fields.items():
            with np.errstate(over='ignore', under='ignore', invalid='ignore'):
                cast = np.asarray(value, dtype=target)
            if not np.isfinite(cast).all():
                raise OptionsError(f'actuation Options.chambers: Chambers.{name} must be finite in {target.name}')
            if name in positive and np.any(cast <= 0):
                raise OptionsError(f'actuation Options.chambers: Chambers.{name} must be positive in {target.name}')
            if name == 'forcerange' and cast.ndim == 2 and cast.shape[-1] == 2 and np.any(cast[:, 0] > cast[:, 1]):
                raise OptionsError('actuation Options.chambers: Chambers.forcerange rows must have lower <= upper')


def scalar_view(m: Model) -> Model:
    """An integrator exposes the conditioned valve command as act_dot and passes act through as force."""
    def build():
        arrays = dict(m.arrays)
        for name, value in [('actuator_actnum', 1), ('actuator_dyntype', DynType.INTEGRATOR),
                            ('actuator_actearly', 0), ('actuator_actlimited', 0)]:
            arrays[name] = m.arrays[name].copy()
            arrays[name][m.chamber_id] = value
        return replace(m, arrays=arrays)

    return m.cache((__name__, 'scalar'), build)
