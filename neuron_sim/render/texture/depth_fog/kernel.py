"""Perspective depth fog on resident pixel tiles, with runtime camera ports."""

from collections import namedtuple
from math import prod
from types import SimpleNamespace

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.primitives.prim_recip import emit_recip
from neuron_sim.primitives.prim_rsqrt import emit_rsqrt
from neuron_sim.primitives.prim_trig import emit_exp
from neuron_sim.primitives.vector_math.kernel import emit_dot3
from neuron_sim.runtime import conv as _conv
from neuron_sim.types import Binding

BINDING = Binding('depth_fog', ('cam_xpos', 'cam_xmat', 'pixel_dir', 'raster_depth', 'raster_geomid',
                                'linear_rgb', 'density', 'fog_rgb', 'background_rgb', 'far', 'falloff', 'height'),
                  ('raster_geomid', 'raster_depth', 'distance', 'fog_distance', 'optical_depth',
                   'transmittance', 'inscatter_rgb', 'linear_rgb'))
DepthFog = namedtuple('DepthFog', BINDING.writes)


def _expand(cx, values):
    cameras, width = values.shape
    rows = cx.fields['raster_depth'].shape[0]
    pixels = rows // cameras
    result = cx.temp(rows, width)
    ones = cx.temp(pixels, width)
    cx.issue('fill', ones, ones, 1.)
    for camera in range(cameras):
        cx.issue('mul_rows', result.rows(camera * pixels, pixels), ones, values.rows(camera, 1))
    cx.release(ones)
    return result


def _path(cx, hit):
    fields = cx.fields
    direction = fields['pixel_dir']
    forward = cx.binary('neg', direction.cols(2))
    inverse = emit_recip(cx, forward)
    cx.release(forward)
    ray = cx.temp(*direction.shape)
    for axis in range(2):
        cx.issue('mul', ray.cols(axis), direction.cols(axis), inverse)
    cx.issue('fill', ray.cols(2), ray.cols(2), -1.)
    cx.release(inverse)
    squared = emit_dot3(cx, ray, ray)
    scale = emit_rsqrt(cx, squared)
    cx.issue('mul', scale, scale, squared)
    cx.release(squared)
    far = _expand(cx, fields['far'])
    axial = cx.select(hit, fields['raster_depth'], far)
    distance = cx.binary('mul', axial, scale)
    beyond = cx.binary('greater', axial, far)
    cx.issue('copy_if', axial, far, beyond)
    cx.release(beyond)
    cx.release(far)
    extent = cx.binary('mul', axial, scale)
    cx.release(scale)
    vertical = _expand(cx, fields['cam_xmat'].cols(6, 3))
    rise = emit_dot3(cx, ray, vertical)
    cx.issue('mul', rise, rise, axial)
    cx.release(vertical)
    cx.release(ray)
    cx.release(axial)
    return distance, extent, rise


def _attenuation(cx, value, *, average):
    """Evaluate (1-exp(-x))/x or the transmission and scattering weights."""
    negative = cx.binary('neg', value)
    transmission = emit_exp(cx, negative)
    cx.release(negative)
    small = cx.binary('lt', value, .5)
    argument = cx.select(small, value, 0.)
    series = cx.binary('fill', value, -1 / 40320)
    for coefficient in (1 / 5040, -1 / 720, 1 / 120, -1 / 24, 1 / 6, -.5, 1.):
        cx.issue('mul', series, series, argument)
        cx.issue('offset', series, series, coefficient)
    weight = cx.binary('neg', transmission)
    cx.issue('offset', weight, weight, 1.)
    if average:
        cx.release(transmission)
        safe = cx.select(small, series, value)
        inverse = emit_recip(cx, safe)
        cx.issue('mul', weight, weight, inverse)
        cx.release(inverse)
        cx.release(safe)
    else:
        cx.issue('mul', series, series, argument)
    cx.issue('copy_if', weight, series, small)
    cx.release(argument)
    cx.release(series)
    cx.release(small)
    return weight if average else (transmission, weight)


def _integrate(cx, extent, rise):
    fields = cx.fields
    falloff = _expand(cx, fields['falloff'])
    span = cx.binary('abs', rise)
    cx.issue('mul', span, span, falloff)
    mean = _attenuation(cx, span, average=True)
    cx.release(span)
    start = cx.binary('sub', fields['cam_xpos'].cols(2), fields['height'])
    lower = _expand(cx, start)
    cx.release(start)
    down = cx.binary('lt', rise, 0.)
    descent = cx.select(down, rise, 0.)
    cx.release(down)
    cx.issue('add', lower, lower, descent)
    cx.release(descent)
    cx.issue('mul', lower, lower, falloff)
    cx.release(falloff)
    cx.issue('neg', lower, lower)
    optical = _expand(cx, fields['density'])
    cx.issue('mul', optical, optical, extent)
    empty = cx.binary('le', optical, 0.)
    zero = cx.binary('fill', lower, 0.)
    cx.issue('copy_if', lower, zero, empty)
    cx.release(zero)
    cx.release(empty)
    factor = emit_exp(cx, lower)
    cx.release(lower)
    cx.issue('mul', optical, optical, mean)
    cx.issue('mul', optical, optical, factor)
    cx.release(mean)
    cx.release(factor)
    return optical


def emit(cx):
    fields = cx.fields
    hit = cx.binary('ge', fields['raster_geomid'], 0)
    distance, extent, rise = _path(cx, hit)
    optical = _integrate(cx, extent, rise)
    cx.release(rise)
    transmission, weight = _attenuation(cx, optical, average=False)
    scatter = _expand(cx, fields['fog_rgb'])
    color = _expand(cx, fields['background_rgb'])
    for channel in range(3):
        base = color.cols(channel)
        source = scatter.cols(channel)
        cx.issue('copy_if', base, fields['linear_rgb'].cols(channel), hit)
        cx.issue('mul', source, source, weight)
        cx.issue('mul', base, base, transmission)
        cx.issue('add', base, base, source)
    cx.release(hit)
    cx.release(weight)
    return DepthFog(fields['raster_geomid'], fields['raster_depth'], distance, extent, optical,
                    transmission, scatter, color)


def _outputs(shape):
    return DepthFog(*(np.empty(shape + ((3,) if name.endswith('_rgb') else ()),
                               np.int32 if name == 'raster_geomid' else np.float32) for name in BINDING.writes))


class FogKernel(_conv.Kernel):
    def simulate(self, data):
        result = _outputs(data.raster_depth.shape)
        batch = 128 * self.G
        for number, args in enumerate(self.batches(data)):
            for target, output in zip(result, self.simulate_batch(*args), strict=True):
                chunk = target[number * batch:(number + 1) * batch]
                chunk[:] = output.reshape(batch, *target.shape[1:])[:len(chunk)]
        return result


def build(m=None, G=1, *, cameras=1, pixels=1):
    """Specialize a single tile; all medium and pose values remain runtime inputs."""
    cx = _conv.Context(G)
    if cameras < 1 or pixels < 1:
        raise ValueError('expected positive camera and pixel tile sizes')
    for index, (name, width) in enumerate(zip(BINDING.reads, (3, 9, 3, 1, 1, 3, 1, 3, 3, 1, 1, 1), strict=True)):
        rows = cameras * pixels if 2 <= index <= 5 else cameras
        cx.fields[name] = cx.temp(rows, width, nl.int32 if name == 'raster_geomid' else nl.float32)
    targets = tuple(tile.slot for tile in emit(cx))
    if cx.slot_bytes > _conv.CAPACITY:
        raise _conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {_conv.CAPACITY}')
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(cam_xpos, cam_xmat, pixel_dir, raster_depth, raster_geomid, linear_rgb,
               density, fog_rgb, background_rgb, far, falloff, height):
        args = (cam_xpos, cam_xmat, pixel_dir, raster_depth, raster_geomid, linear_rgb,
                density, fog_rgb, background_rgb, far, falloff, height)
        slots = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(args)):
            nisa.dma_copy(dst=slots[index], src=args[index])
        _conv.execute_ops(slots, ops)
        outputs = tuple(nl.ndarray(shapes[slot], types[slot], buffer=nl.shared_hbm) for slot in targets)
        for index, slot in enumerate(targets):
            nisa.dma_copy(dst=outputs[index], src=slots[slot])
        return outputs

    cx.instructions['DMA'] = len(BINDING.reads) + len(targets)
    dtypes = tuple(np.int32 if name == 'raster_geomid' else np.float32 for name in BINDING.reads)
    return FogKernel(BINDING.segment, BINDING.reads, BINDING.writes, G, cx.instructions, cx.slot_bytes,
                     kernel, shapes[:len(dtypes)], dtypes)


def prepare(cam_xpos, cam_xmat, pixel_dir, raster_depth, raster_geomid, linear_rgb, *,
            density, fog_rgb, background_rgb, far, falloff=0, height=0):
    shape = raster_depth.shape
    if len(shape) < 2 or raster_geomid.shape != shape or linear_rgb.shape != (*shape, 3):
        raise ValueError('expected matching depth, IDs and RGB')
    if cam_xpos.shape != (*shape[:2], 3) or cam_xmat.shape != (*shape[:2], 3, 3):
        raise ValueError('expected camera poses')
    if any(value.dtype != np.float32 for value in (cam_xpos, cam_xmat, pixel_dir, raster_depth, linear_rgb)):
        raise TypeError('expected float32 inputs')
    if raster_geomid.dtype != np.int32:
        raise TypeError('expected int32 IDs')
    if pixel_dir.shape not in ((*shape[1:], 3), (*shape, 3)) or not np.isfinite(pixel_dir).all() or (
            pixel_dir[..., 2] >= 0).any():
        raise ValueError('expected finite forward pixel directions')
    depths = raster_depth[raster_geomid >= 0]
    if not np.isfinite(depths).all() or (depths < 0).any():
        raise ValueError('invalid hit depth')

    def parameter(value, tail=()):
        array = np.asarray(value, np.float32)
        if array.shape not in (tail, shape[1:2] + tail, shape[:2] + tail) or not np.isfinite(array).all():
            raise ValueError('expected finite global or per-camera parameters')
        return np.broadcast_to(array, shape[:2] + tail)

    density, far, falloff = map(parameter, (density, far, falloff))
    if any((value < 0).any() for value in (density, far, falloff)):
        raise ValueError('negative medium parameter')
    return SimpleNamespace(nenv=shape[0], cam_xpos=cam_xpos, cam_xmat=cam_xmat,
                           pixel_dir=np.broadcast_to(pixel_dir, (*shape, 3)), raster_depth=raster_depth,
                           raster_geomid=raster_geomid, linear_rgb=linear_rgb, density=density, far=far,
                           falloff=falloff, height=parameter(height), fog_rgb=parameter(fog_rgb, (3,)),
                           background_rgb=parameter(background_rgb, (3,)))


def depth_fog(*args, G=1, **kwargs):
    """Run float32 ports, splitting large rasters into independent pixel tiles."""
    data = prepare(*args, **kwargs)
    shape = data.raster_depth.shape
    if not data.raster_depth.size:
        return _outputs(shape)
    cameras, pixels = shape[1], prod(shape[2:])
    if G * cameras * pixels <= 1024:
        return build(G=G, cameras=cameras, pixels=pixels).simulate(data)
    width = max(1, 1024 // (G * cameras))
    result = _outputs(shape)
    leaves = {}
    for first in range(0, pixels, width):
        count = min(width, pixels - first)
        if count not in leaves:
            leaves[count] = build(G=G, cameras=cameras, pixels=count)
        tile = SimpleNamespace(**vars(data))
        for name in ('pixel_dir', 'raster_depth', 'raster_geomid', 'linear_rgb'):
            field = getattr(data, name).reshape(*shape[:2], pixels, -1)
            setattr(tile, name, field[:, :, first:first + count])
        tile.raster_depth = tile.raster_depth[..., 0]
        tile.raster_geomid = tile.raster_geomid[..., 0]
        for target, output in zip(result, leaves[count].simulate(tile), strict=True):
            target.reshape(*shape[:2], pixels, -1)[:, :, first:first + count] = output.reshape(*shape[:2], count, -1)
    return result


run = depth_fog
