"""Box decals switched on in the lighting step: surface_decal composites them onto the material before shading."""

import numpy as np
import pytest
from numpy.testing import assert_allclose as close

from neuron_sim import ops
from tests.render.wiring.test_light_profile import attached, published, shade

# level 0: texture 0 (a colour gradient) left, texture 1 (one normal-map colour) right
ATLAS = np.concatenate((np.linspace(.1, .9, 48).reshape(4, 4, 3), np.broadcast_to([.7, .5, .8], (4, 4, 3))), 1)
CLAMP = ('clamp', 'clamp')
DECALS = dict(
    bodyid=np.array([-1]), local_pos=np.array([[.1, -.2, 0]]), local_mat=np.eye(3)[None],
    scale=np.array([[.9, .7, .1]]), matid=np.array([0]), atlas=[ATLAS.astype(np.float32)],
    layout=[[(0, 0, 4, 4)], [(0, 4, 4, 4)]], bindings=[[(0, (1., 1.), (0., 0.), CLAMP), None, None]],
    constants=np.array([[[1, 1, 1], [.5, .5, 1], [.3, .6, 0]]]),
)


def composite(images, hit, decals):
    """render_instances and surface_decal of ``decals`` on the published surface and the step's material."""
    count = len(decals['bodyid'])
    placed = ops.reference('render_instances')(
        images['xpos'], images['xmat'], decals['bodyid'], decals['local_pos'].astype(np.float32),
        decals['local_mat'].astype(np.float32), decals['scale'].astype(np.float32), np.arange(count),
        np.ones(count, bool))
    material = np.stack((hit.base_rgb, np.stack((hit.specular, hit.shininess, np.zeros_like(hit.specular)), -1)), -2)
    return ops.reference('surface_decal')(
        hit.position, images['raster_normal'], material, images['raster_geomid'], hit.valid, placed.world,
        placed.visible, np.tile(np.float32([-1, 1]), (count, 1)), np.zeros(count, np.float32),
        np.ones(count, np.float32), np.ones((count, 2), bool), np.arange(count), decals['matid'],
        np.zeros(count, np.float32), decals['atlas'], decals['layout'], decals['bindings'],
        decals['constants'].astype(np.float32))


def check(sim, images, hit, composited):
    """The published RGB is the step's shading of the composited material and normal."""
    material = composited.material
    close(images['raster_rgb'], shade(sim, images, hit, rgb=material[..., 0, :], specular=material[..., 1, 0],
                                      shininess=material[..., 1, 1], normal=composited.world_normal),
          rtol=1e-5, atol=1e-6)


def test_surface_decal_step():
    sim = attached(decals=DECALS)
    for _ in range(2):
        sim.step()
        images, hit = published(sim)
        composited = composite(images, hit, DECALS)
        covered = composited.source >= 0
        assert covered.any() and not covered[hit.valid].all()
        close(composited.material[covered][:, 1], np.broadcast_to([.3, .6, 0], (covered.sum(), 3)), atol=1e-4)
        check(sim, images, hit, composited)


def test_surface_decal_options():
    with pytest.raises(ValueError, match='needs'):
        attached(decals={key: value for key, value in DECALS.items() if key != 'atlas'})
    with pytest.raises(ValueError, match='bodyid'):
        attached(decals=dict(DECALS, bodyid=np.array([7])))


@pytest.mark.parametrize('field, value, message', [
    ('matid', np.array([1]), 'matid is in'),
    ('matid', np.array([-1]), 'matid is in'),
    ('order', np.array([1]), 'order is a permutation'),
    ('opacity', np.array([1.5]), r'opacity is in \[0, 1\]'),
    ('opacity', np.array([np.nan]), r'opacity is in \[0, 1\]'),
    ('edge', np.array([-.1]), 'edge is finite and nonnegative'),
    ('edge', np.array([np.inf]), 'edge is finite and nonnegative'),
    ('depth', np.array([[1., -1.]]), 'depth is a finite'),
    ('depth', np.array([[-np.inf, 1.]]), 'depth is a finite'),
    ('lod', np.array([np.nan]), 'lod is finite'),
    ('depth', np.array([[-1., 1e39]]), 'depth=.*overflows float32'),
    ('edge', np.array([1e39]), 'edge=.*overflows float32'),
    ('lod', np.array([-1e39]), 'lod=.*overflows float32'),
])
def test_surface_decal_values_are_checked_at_attach(field, value, message):
    """A decal the compositing would drop, or one that would fail every step, is refused when attached."""
    with pytest.raises(ValueError, match=f'render Options.decals: decals {message}'):
        attached(decals=dict(DECALS, **{field: value}))
