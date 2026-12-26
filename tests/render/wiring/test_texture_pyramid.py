"""texture_pyramid as a tool: mip chains of the model's RGB textures, or of a given atlas."""

import numpy as np

from neuron_sim.render.texture.texture_pyramid.reference import build_texture_pyramid
from neuron_sim.runtime import loader
from neuron_sim.sim import Sim
from tests.render.texture.test_texture_pyramid import REGIONS, images

TEXTURED = '''<mujoco><option gravity="0 0 0"/><asset>
    <texture name="grid" type="2d" builtin="checker" width="4" height="6" rgb1="1 .5 0" rgb2="0 .2 1"/>
    <texture name="flat" type="2d" builtin="flat" width="3" height="2" rgb1=".1 .7 .3"/>
    <material name="grid" texture="grid"/><material name="flat" texture="flat"/>
    </asset><worldbody>
    <light pos="0 0 3" dir="0 0 -1"/><camera pos="0 0 2" resolution="8 6"/>
    <geom type="plane" size="2 2 .1" material="grid"/>
    <body pos="0 0 .2"><joint type="slide" axis="1 0 0"/><geom type="box" size=".2 .2 .2" material="flat"/></body>
    </worldbody></mujoco>'''


def check(actual, expected):
    layout, textures, addresses, rgb = actual
    assert (layout, addresses) == expected[0::2]
    np.testing.assert_array_equal(rgb, expected[3])
    for chain, wanted in zip(textures, expected[1], strict=True):
        for level, target in zip(chain, wanted, strict=True):
            np.testing.assert_array_equal(level, target)


def test_texture_pyramid_tool():
    sim = Sim(TEXTURED, nenv=1, device='reference')
    source = loader.compile_source(TEXTURED)
    atlas = np.zeros((8, 4, 3), np.float32)
    regions = []
    top = 0
    for texture in range(source.ntex):
        height, width = int(source.tex_height[texture]), int(source.tex_width[texture])
        start = int(source.tex_adr[texture])
        texels = source.tex_data[start:start + height * width * 3].reshape(height, width, 3)
        atlas[top:top + height, :width] = texels / 255
        regions.append((top, 0, height, width))
        top += height
    check(sim.tool('texture_pyramid'), build_texture_pyramid(atlas, tuple(regions)))

    given = images(1)[0]
    check(sim.tool('texture_pyramid', atlas=given, regions=REGIONS), build_texture_pyramid(given, REGIONS))
