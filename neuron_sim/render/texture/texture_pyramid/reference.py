"""Area-filtered mip chains for independent linear RGB atlas regions."""

import numpy as np


def _halve(image, axis):
    """For 2m+1 inputs, output i covers lengths (m-i, m, i+1) in units of 1/m."""
    rows = np.swapaxes(image, 0, axis)
    size = len(rows)
    if size == 1:
        return image
    if size % 2 == 0:
        result = rows[::2] * .5 + rows[1::2] * .5
    else:
        half = size // 2
        index = np.arange(half, dtype=image.dtype)[:, None, None]
        result = (rows[:-1:2] * ((half - index) / size)
                  + rows[1::2] * image.dtype.type(half / size)
                  + rows[2::2] * ((index + 1) / size))
    return np.swapaxes(result, 0, axis)


def build_texture_pyramid(atlas, regions):
    """Return (layout, textures, addresses, rgb) in region order, finest first.

    Regions are (top, left, height, width) in a shared float32/64 RGB atlas.
    Each axis halves with floor and clamps to one. layout and textures feed
    sample_texture_mip directly. addresses[texid][level] indexes the first
    texel of the corresponding row-major view in packed rgb (N, 3).
    """
    if atlas.ndim != 3 or atlas.shape[2] != 3:
        raise ValueError("expected an RGB atlas")
    if atlas.dtype not in (np.float32, np.float64):
        raise TypeError("expected float32 or float64 linear colors")
    layout, addresses, sources = [], [], []
    count = 0
    for region in regions:
        if not all(isinstance(value, (int, np.integer)) for value in region):
            raise TypeError("expected integer region coordinates")
        top, left, height, width = map(int, region)
        if (top < 0 or left < 0 or height < 1 or width < 1
                or top + height > atlas.shape[0] or left + width > atlas.shape[1]):
            raise ValueError("expected a nonempty region inside the atlas")
        sources.append(atlas[top:top + height, left:left + width])
        sizes, offsets = [], []
        while True:
            sizes.append((height, width))
            offsets.append(count)
            count += height * width
            if height == width == 1:
                break
            height, width = max(1, height // 2), max(1, width // 2)
        layout.append(tuple(sizes))
        addresses.append(tuple(offsets))

    rgb = np.empty((count, 3), atlas.dtype)
    textures = []
    for source, sizes, offsets in zip(sources, layout, addresses, strict=True):
        chain = []
        for (height, width), start in zip(sizes, offsets, strict=True):
            level = rgb[start:start + height * width].reshape(height, width, 3)
            level[:] = _halve(_halve(chain[-1], 1), 0) if chain else source
            chain.append(level)
        textures.append(tuple(chain))
    return tuple(layout), tuple(textures), tuple(addresses), rgb
