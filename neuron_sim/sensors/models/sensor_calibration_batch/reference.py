"""Single-frame calibration of grouped three-axis sensors."""

import numpy as np

_SHAPES = dict(matrix=(3, 3), zero=(3,), offset_slope=(3,), gain=(3,), gain_slope=(3,), reference=())


def run(raw, temperature, group, original, *, state=None, replacement=None, recalibrate=None,
        restore=None, valid=None):
    """Return readings (E,S,3), validity (E,S) and independent next state.

    raw[E,S,3], temperature[E,S] and all calibration arrays share float32
    or float64. Integer group[S] indexes original parameters by group G:
    matrix[G,3,3], reference[G] and zero, offset_slope, gain, gain_slope
    [G,3]. State and replacement have an additional leading environment axis.
    Initially use original. Boolean recalibrate and restore masks (E,) or
    (E,G) select replacements and originals before reading; restore wins.

    For dT = temperature - reference, multiply the column vector
    (raw - zero - offset_slope*dT) * (gain + gain_slope*dT) by matrix.
    A false valid[E,S] bit, nonfinite input or nonfinite result zeros the
    entire triad. Bad calibration persists only in its environment/group
    until replaced or restored; readings never feed back into state.
    """
    if raw.ndim != 3 or raw.shape[-1] != 3 or raw.dtype not in (np.float32, np.float64):
        raise ValueError('expected float32 or float64 raw readings (E,S,3)')
    nenv, nsensor, _ = raw.shape
    if temperature.shape != (nenv, nsensor) or temperature.dtype != raw.dtype:
        raise ValueError('expected matching temperatures (E,S)')
    if valid is not None and (valid.shape != temperature.shape or valid.dtype != bool):
        raise ValueError('expected boolean validity (E,S)')
    if original.keys() != _SHAPES.keys() or original['reference'].ndim != 1:
        raise ValueError('expected calibration fields with one reference temperature per group')
    ngroup = len(original['reference'])
    group = np.asarray(group)
    if (group.shape != (nsensor,) or group.dtype.kind not in 'iu'
            or np.any(group < 0) or np.any(group >= ngroup)):
        raise ValueError('invalid sensor group indices')

    def selection(mask):
        if mask is None:
            return np.zeros((nenv, ngroup), dtype=bool)
        if mask.dtype != bool or mask.shape not in ((nenv,), (nenv, ngroup)):
            raise ValueError('expected boolean selection (E,) or (E,G)')
        return np.broadcast_to(mask.reshape(nenv, 1) if mask.ndim == 1 else mask, (nenv, ngroup))

    if (replacement is None) != (recalibrate is None):
        raise ValueError('provide replacement and recalibrate together')
    update, reset = selection(recalibrate), selection(restore)
    for params, prefix in ((original, (ngroup,)), (state, (nenv, ngroup)), (replacement, (nenv, ngroup))):
        if params is None:
            continue
        if params.keys() != _SHAPES.keys():
            raise ValueError('unexpected calibration fields')
        for name, tail in _SHAPES.items():
            if params[name].shape != prefix + tail or params[name].dtype != raw.dtype:
                raise ValueError(f'expected {name} of shape {prefix + tail} and dtype {raw.dtype}')

    next_state = {}
    for name, baseline in original.items():
        initial = np.broadcast_to(baseline, (nenv, *baseline.shape))
        current = (initial if state is None else state[name]).copy()
        if replacement is not None:
            current[update] = replacement[name][update]
        current[reset] = initial[reset]
        next_state[name] = current

    params = {name: value[:, group] for name, value in next_state.items()}
    with np.errstate(invalid='ignore', over='ignore'):
        delta = (temperature - params['reference'])[..., None]
        centered = raw - params['zero'] - params['offset_slope'] * delta
        scaled = centered * (params['gain'] + params['gain_slope'] * delta)
        reading = np.sum(params['matrix'] * scaled[..., None, :], axis=-1)
    good = np.isfinite(reading).all(axis=-1)
    if valid is not None:
        good &= valid
    reading[~good] = 0
    return reading, good, next_state
