"""Element addresses for whole-environment render launches, without moving data.

Each image port packs cameras consecutively in model order within each row.
Equal resolutions give the usual (env, cam, y, x, ...) C layout. A shard is
identified by launch ordinal, not core ID: a core may run multiple batches.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from math import prod
from types import MappingProxyType

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.shard.environment_shards import _index
from neuron_sim.runtime.shard.shard_assignment import Shard, _integer
from neuron_sim.render.lighting.render_light_step import static as render_light_step
from neuron_sim.render.texture.render_texture_step import static as render_texture_step

OPERATOR = Operator(
    name="render_extension_shard_layout",
    summary="Element addresses for whole-environment render launches, without moving data.",
    reference=(),
    kernel=(),
    static=(),
    host=("Address", "Camera", "RenderLayout", "build"),
    device_entry=None,
    status="reference",
    internal=False,
)

_OVERRIDES = {'geom_matid', 'geom_rgba', 'mat_rgba', 'mat_specular', 'mat_shininess', 'mat_texid'}


@dataclass(frozen=True)
class Address:
    """Shared tables have no launch owner and identical local/global spans."""

    shard: int | None
    local_span: slice
    global_span: slice


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    start: int


@dataclass(frozen=True)
class RenderLayout:
    shards: tuple[Shard, ...]
    locations: tuple[tuple[int, int], ...]
    cameras: tuple[Camera, ...]
    pixels: int
    image_tails: Mapping[str, tuple[int, ...]]
    dynamic: Mapping[str, tuple[int, ...]]
    shared: Mapping[str, tuple[int, ...]]
    nmat: int
    geom_matid: tuple[int, ...] | None

    def local(self, env):
        return self.locations[_index(env, len(self.locations), 'environment')]

    def global_id(self, shard, row):
        ids = self.shards[_index(shard, len(self.shards), 'launch')].env_ids
        return ids[_index(row, len(ids), 'valid row')]

    def _address(self, env, stride, offset, size):
        shard, row = self.local(env)
        local = row * stride + offset
        start = int(env) * stride + offset
        return Address(shard, slice(local, local + size), slice(start, start + size))

    def frame(self, env, cam):
        """Frame ordinal, independent of the number of pixels in earlier cameras."""
        count = len(self.cameras)
        return self._address(env, count, _index(cam, count, 'camera'), 1)

    def image(self, name, env, cam, *indices):
        """Map a frame or a prefix of (y, x, [light/channel]) within it."""
        camera = self.cameras[_index(cam, len(self.cameras), 'camera')]
        tail = self.image_tails[name]
        channels = prod(tail)
        offset, size = _span((camera.height, camera.width, *tail), indices)
        return self._address(env, self.pixels * channels, camera.start * channels + offset, size)

    def table(self, name, env, *indices):
        """Map a complete table or selected record, retaining model slot order."""
        if name in self.shared:
            self.local(env)
            offset, size = _span(self.shared[name], indices)
            span = slice(offset, offset + size)
            return Address(None, span, span)
        shape = self.dynamic[name]
        offset, size = _span(shape, indices)
        return self._address(env, prod(shape), offset, size)

    def material(self, env, geomid, *, local_geom_matid=None):
        """Resolve a hit using the current launch's table, never caching dynamic IDs."""
        shard, row = self.local(env)
        if self.geom_matid is None:
            shape = (self.shards[shard].batch_width, *self.dynamic['geom_matid'])
            if getattr(local_geom_matid, 'shape', None) != shape or local_geom_matid.dtype.kind != 'i':
                raise ValueError('expected current launch geom_matid including padding')
            table = local_geom_matid[row]
        else:
            if local_geom_matid is not None:
                raise ValueError('geom_matid is shared')
            table = self.geom_matid
        if geomid == -1:
            return -1
        matid = table[_index(geomid, len(table), 'geomid')]
        return -1 if matid == -1 else _index(matid, self.nmat, 'matid')


def _span(shape, indices):
    if len(indices) > len(shape):
        raise ValueError('too many indices')
    offset = 0
    for axis, value in enumerate(indices):
        offset = offset * shape[axis] + _index(value, shape[axis], f'axis {axis}')
    size = prod(shape[len(indices):])
    return offset * size, size


def build(model, nenv, shards, *, dynamic_tables=()):
    """Describe a full partition from assign_shards and source or loaded model metadata.

    Overrides replace model tables with launch-local (batch_width, *shape)
    tables. Texture resources remain shared, even for dynamic mat_texid.
    """
    shards = tuple(shards)
    count = sum(len(part.env_ids) for part in shards)
    if _integer(nenv, 'nenv') != count:
        raise ValueError('incomplete partition')
    locations = [None] * count
    for launch, part in enumerate(shards):
        if not part.env_ids or _integer(part.batch_width, 'batch_width') < len(part.env_ids):
            raise ValueError('invalid launch capacity')
        for row, identity in enumerate(part.env_ids):
            env = _index(identity, count, 'environment')
            if locations[env] is not None:
                raise ValueError('duplicate environment')
            locations[env] = (launch, row)

    if model.cam_resolution.shape != (model.ncam, 2):
        raise ValueError('expected one resolution per camera')
    cameras = []
    pixels = 0
    for width, height in model.cam_resolution:
        if not _integer(width, 'width') or not _integer(height, 'height'):
            raise ValueError('cam_resolution must be positive')
        camera = Camera(int(width), int(height), pixels)
        cameras.append(camera)
        pixels += camera.width * camera.height

    images = dict.fromkeys(('raster_depth', 'raster_geomid', 'shadow_geomid'), ())
    images.update(dict.fromkeys(('raster_rgb', 'raster_normal', 'shadow_position', 'shadow_rgb'), (3,)))
    images['raster_uv'] = (2,)
    images['shadow_visibility'] = images['shadow_ray_geomid'] = (model.nlight,)
    dynamic = dict(cam_xpos=(model.ncam, 3), cam_xmat=(model.ncam, 3, 3),
                   light_xpos=(model.nlight, 3), light_xdir=(model.nlight, 3),
                   geom_xpos=(model.ngeom, 3), geom_xmat=(model.ngeom, 3, 3))
    shared = {name: getattr(model, name).shape
              for name in (*render_light_step.MODEL_FIELDS, *render_texture_step.MODEL_FIELDS)}
    overrides = set(dynamic_tables)
    if not overrides <= _OVERRIDES:
        raise ValueError('unsupported dynamic table')
    for name in overrides:
        dynamic[name] = shared.pop(name)
    return RenderLayout(shards, tuple(locations), tuple(cameras), pixels, MappingProxyType(images),
                        MappingProxyType(dynamic), MappingProxyType(shared), model.nmat,
                        None if 'geom_matid' in overrides else tuple(model.geom_matid))
