"""Local raster ports and shared MuJoCo 2-D RGB resources."""

from typing import NamedTuple

import numpy as np

from neuron_sim.runtime import layout_render
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding('render_texture_step', ('raster_geomid', 'raster_uv', 'raster_rgb'), ('raster_rgb',))
_RASTER = {field.name: field for field in layout_render.FIELDS}
FIELDS = (
    _RASTER['raster_geomid'],
    FieldSpec('raster_uv', (*_RASTER['raster_geomid'].shape, 2), 'real', 'raster', 'raster_uv'),
    _RASTER['raster_rgb'],
)
MODEL_FIELDS = ('geom_matid', 'mat_texid', 'tex_type', 'tex_adr', 'tex_height', 'tex_width',
                'tex_nchannel', 'tex_data')
RGB_ROLE = 1
TEXTURE_2D = 0


class Resources(NamedTuple):
    geom_texture: np.ndarray
    layout: tuple
    textures: tuple


def texture_resources(model):
    """Compact referenced RGB maps into single-level chains, keeping -1 for absent maps."""
    def build():
        material = model.geom_matid
        if np.any((material < -1) | (material >= model.nmat)):
            raise ValueError('invalid geom_matid')
        mapped = material >= 0
        ids = np.full(model.ngeom, -1, dtype=np.int32)
        ids[mapped] = model.mat_texid[material[mapped], RGB_ROLE]
        if np.any((ids < -1) | (ids >= model.ntex)):
            raise ValueError('invalid RGB mat_texid')
        layout, textures = [], []
        textured = ids >= 0
        used, compact = np.unique(ids[textured], return_inverse=True)
        ids[textured] = compact
        for index in used:
            if model.tex_type[index] != TEXTURE_2D or model.tex_nchannel[index] != 3:
                raise ValueError('expected 2-D RGB texture')
            height, width = int(model.tex_height[index]), int(model.tex_width[index])
            start = int(model.tex_adr[index])
            end = start + height * width * 3
            if height <= 0 or width <= 0 or start < 0 or end > model.tex_data.size:
                raise ValueError('invalid texture dimensions or byte range')
            layout.append(((height, width),))
            textures.append((model.tex_data[start:end].reshape(height, width, 3),))
        ids.setflags(write=False)
        return Resources(ids, tuple(layout), tuple(textures))

    return model.cache(__name__, build)
