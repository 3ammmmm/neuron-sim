"""Area-filtered mip chains of the simulation's RGB textures, or of a given atlas, packed finest first."""

import numpy as np

from neuron_sim import ops
from neuron_sim.render.texture.render_texture_step import static as texture_step


def model_atlas(sim):
    """The RGB textures the model's geoms use, stacked top to bottom into one atlas, and their regions.

    The regions are in the order of the compact texture ids of the texture step; colors are scaled by
    1/255 as the texture step reads them.
    """
    textures = [chain[0] for chain in texture_step.texture_resources(sim._model).textures]
    if not textures:
        raise ValueError('texture_pyramid: the model has no RGB texture on a geom; give atlas= and regions=')
    dtype = sim._data.dtype
    image = np.zeros((sum(len(texture) for texture in textures), max(texture.shape[1] for texture in textures), 3),
                     dtype)
    regions, top = [], 0
    for texture in textures:
        height, width = texture.shape[:2]
        image[top:top + height, :width] = texture / 255 if texture.dtype == np.uint8 else texture
        regions.append((top, 0, height, width))
        top += height
    return image, tuple(regions)


def run(sim, device, atlas=None, regions=None):
    """Return ``(layout, textures, addresses, rgb)`` as ``build_texture_pyramid`` does, on every device.

    Without ``atlas`` and ``regions`` the pyramid is built from the model's textures (:func:`model_atlas`).
    ``atlas`` is one ``(height, width, 3)`` linear RGB image and ``regions`` its (top, left, height, width)
    rectangles.
    """
    if (atlas is None) != (regions is None):
        raise ValueError('texture_pyramid: give atlas and regions together, or neither')
    if atlas is None:
        atlas, regions = model_atlas(sim)
    if device == 'reference':
        return ops.run('texture_pyramid', atlas, regions, device=device)
    spec, _ = ops.locate('texture_pyramid', 'kernel').bind(atlas, regions)
    result = ops.run('texture_pyramid', atlas, regions, device=device)
    rgb = np.asarray(result['rgb'])[0].reshape(-1, 3)[:spec.count]
    textures = tuple(tuple(rgb[start:start + height * width].reshape(height, width, 3)
                           for (height, width), start in zip(sizes, offsets, strict=True))
                     for sizes, offsets in zip(spec.layout, spec.addresses, strict=True))
    return spec.layout, textures, spec.addresses, rgb
