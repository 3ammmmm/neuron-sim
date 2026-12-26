"""Time-filtered texture layers shared by a batch of environments."""

from typing import NamedTuple

import numpy as np

from neuron_sim.render.texture.texture_mip_sample.reference import _axis


class SequenceSample(NamedTuple):
    rgb: np.ndarray
    alpha: np.ndarray
    normal_rgb: np.ndarray
    frames: np.ndarray
    weight: np.ndarray
    valid: np.ndarray


def _seek(times, display_time, rate, offset, period, loop):
    with np.errstate(over='ignore', invalid='ignore'):
        local = display_time * rate + offset
    finite = np.isfinite(local)
    local = np.where(finite, local, 0)
    phase = np.where(loop, local % period, np.clip(local, 0, times[-1]))
    first = np.searchsorted(times, phase, side='right') - 1
    second = (first + 1) % times.size
    end = np.where(second == 0, period, times[second])
    weight = (phase - times[first]) / (end - times[first])
    first = np.where(weight == 1, second, first)
    weight = np.where(first == second, 0, weight)
    return first, np.where(weight == 0, first, second), weight, finite


def sample_texture_sequence(frame_time, rgb, alpha, normal_rgb, layer_valid, display_time, uv, valid,
                            *, period, rate=1, offset=0, loop=False):
    """Sample a shared sequence at display_time * rate + offset, in seconds.

    frame_time (F,) increases from zero; period exceeds the last timestamp.
    Playback parameters rate, offset and loop are scalar or (E,). Clamp at
    both ends unless looping, when the last interval blends back to frame 0.
    A negative rate runs backwards; zero holds the offset. Layers are (F,H,W)
    for alpha and (F,H,W,3) for linear RGB and encoded tangent-space normal RGB.
    All three use top-left UV, clamped texel centres and straight interpolation.

    valid (E,...) and uv (E,...,2) select pixels. Return per-pixel channels,
    chronological source pair (same index twice at a key), second weight and
    joint validity. A missing contributing layer (layer_valid is (F,)), bad
    time or bad UV yields zeros and (-1,-1). Normals remain encoded for
    normal_texture_frame.
    """
    dtype = uv.dtype
    shape = valid.shape
    if not shape or uv.shape != (*shape, 2) or display_time.shape != shape[:1]:
        raise ValueError('expected display_time (E,), valid (E,...) and matching UV pairs')
    if dtype not in (np.float32, np.float64) or display_time.dtype != dtype or frame_time.dtype != dtype:
        raise TypeError('times and UV must share float32 or float64 precision')
    rate, offset = np.asarray(rate, dtype), np.asarray(offset, dtype)
    loop, period = np.asarray(loop), np.asarray(period, dtype)
    if any(param.shape not in ((), shape[:1]) for param in (rate, offset, loop)):
        raise ValueError('expected scalar or per-environment playback settings')
    if any(mask.dtype != np.bool_ for mask in (valid, loop, layer_valid)):
        raise TypeError('expected boolean masks and loop')
    if (frame_time.ndim != 1 or not frame_time.size or frame_time[0] != 0 or not np.isfinite(frame_time).all()
            or np.any(np.diff(frame_time) <= 0) or period.ndim or not np.isfinite(period) or period <= frame_time[-1]):
        raise ValueError('expected strictly increasing times from zero and a finite longer period')
    if (layer_valid.shape != frame_time.shape or alpha.ndim != 3 or alpha.shape[:1] != frame_time.shape
            or not alpha.size or rgb.shape != (*alpha.shape, 3) or normal_rgb.shape != rgb.shape):
        raise ValueError('expected matching nonempty layers for all channels and timestamps')
    if any(image.dtype not in (dtype, np.uint8) for image in (rgb, alpha, normal_rgb)):
        raise TypeError('textures must be uint8 or match UV precision')

    first, second, weight, finite = _seek(frame_time, display_time, rate, offset, period, loop)
    axes = (-1,) + (1,) * (valid.ndim - 1)
    available = finite & layer_valid[first] & layer_valid[second]
    sampled = valid & np.isfinite(uv).all(axis=-1) & available.reshape(axes)
    frames = np.where(sampled[..., None], np.stack((first, second), -1).reshape(*axes, 2), -1)
    weight = np.where(sampled, weight.reshape(axes), 0)
    coords = np.clip(uv[sampled], 0, 1)
    col0, col1, du = _axis(coords[:, 0], alpha.shape[2])
    row0, row1, dv = _axis(coords[:, 1], alpha.shape[1])
    left, right = frames[sampled].T
    blend = weight[sampled, None]

    def channel(image):
        def read(row, col):
            value = image[left, row, col] * (1 - blend) + image[right, row, col] * blend
            return value / 255 if image.dtype == np.uint8 else value

        upper = read(row0, col0) * (1 - du) + read(row0, col1) * du
        lower = read(row1, col0) * (1 - du) + read(row1, col1) * du
        result = np.zeros((*shape, image.shape[-1]), dtype)
        result[sampled] = upper * (1 - dv) + lower * dv
        return result

    return SequenceSample(channel(rgb), channel(alpha[..., None])[..., 0], channel(normal_rgb), frames, weight, sampled)
