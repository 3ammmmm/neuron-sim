"""Camera segmentation, sim.read('raster_geomid'), the render state, the path tracer, render_pick and
instance_pixel_view on a Sim with decomposed meshes report MJCF geom ids, as contacts do; the batch keeps the
piece ids the model tables need."""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.contact.wiring.nonconvex_mesh import piece_table, source_geoms
from neuron_sim.render.pathtrace.pathtrace_scene.static import PathTrace
from neuron_sim.render.wiring import pathtrace as wiring_pathtrace
from neuron_sim.sim import Sim

pytest.importorskip('scipy')

from tests.contact.core.test_nonconvex_mesh import scene  # noqa: E402
from tests.render.wiring.test_camera_distortion import FOG  # noqa: E402

# The groove mesh (three convex pieces) seen from above; the free ball sits at the origin.
XML = scene('groove').replace(
    '<worldbody>', '<worldbody><light pos="1.5 1.5 9" dir="0 0 -1"/>'
                   '<camera name="top" pos="1.5 1.5 8" fovy="45" resolution="16 16"/>')
SIZE = 16


def _renamed(source, ids):
    """Whether some hit pixel holds a model id that differs from its MJCF id."""
    hit = ids[ids >= 0]
    return bool(np.any(source[hit] != hit))


def _sim(*options):
    return Sim(XML, 1, device='reference', options=(ns.contact.Options(nonconvex=True), *options))


def test_batch_camera_segmentation_is_mjcf_geoms():
    sim = _sim()
    model = sim._model
    nsource = int(model.nsourcegeom)
    assert int(model.ngeom) > nsource
    sim.forward()
    published = sim._read('raster_geomid')['raster_geomid']
    raw = ops.reference('batch_camera')(model.cast(sim._data.dtype), sim._data).raster_geomid
    source = np.asarray(model.geom_source)
    assert _renamed(source, raw), 'the camera must see a piece whose model id is not its MJCF id'
    images = sim.query('batch_camera')
    expected = np.where(raw >= 0, source[np.clip(raw, 0, None)], -1).astype(np.int32)
    np.testing.assert_array_equal(images['raster_geomid'], expected, strict=True)
    assert images['raster_geomid'].max() < nsource
    segmentation = sim.camera('top').render(rgb=False, segmentation=True)['segmentation']
    np.testing.assert_array_equal(segmentation, expected[:, 0])
    # the query leaves the published field (model piece ids) as it was
    np.testing.assert_array_equal(sim._read('raster_geomid')['raster_geomid'], published)


def test_render_pick_is_mjcf_geoms():
    sim = _sim(ns.render.Options(lighting=True))
    model = sim._model
    sim.step()
    raw = sim._read('raster_geomid')['raster_geomid']
    source = np.asarray(model.geom_source)
    assert _renamed(source, raw)
    queries = np.array([[[0, column, row] for row in range(SIZE) for column in range(SIZE)]], np.int32)
    picked = sim.query('render_pick', queries=queries)
    expected = np.where(raw[0, 0] >= 0, source[np.clip(raw[0, 0], 0, None)], -1).reshape(-1)
    valid = picked.valid[0]
    assert valid.any()
    np.testing.assert_array_equal(picked.instance_id[0][valid], expected[valid])
    np.testing.assert_array_equal(picked.primitive_id, picked.instance_id)


def _mapped(model, raw):
    source = np.asarray(model.geom_source)
    return np.where(raw >= 0, source[np.clip(raw, 0, None)], -1).astype(raw.dtype)


def test_read_raster_geomid_is_mjcf_geoms():
    """sim.read reports the published segmentation on MJCF geoms; the stored field keeps the piece ids."""
    sim = _sim(ns.render.Options(lighting=True))
    model = sim._model
    sim.step()
    stored = sim._read('raster_geomid')['raster_geomid']
    assert _renamed(np.asarray(model.geom_source), stored)
    public = sim.read('raster_geomid')['raster_geomid']
    np.testing.assert_array_equal(public, _mapped(model, stored), strict=True)
    assert public.max() < int(model.nsourcegeom)
    # camera.published reads through sim.read and maps nothing a second time
    segmentation = sim.camera('top').published(rgb=False, segmentation=True)['segmentation']
    np.testing.assert_array_equal(segmentation, public[:, 0], strict=True)
    # a second step still publishes piece ids into the batch
    sim.step()
    np.testing.assert_array_equal(sim._read('raster_geomid')['raster_geomid'], stored)


def test_render_state_geomid_is_mjcf_geoms():
    """A term that copies the frame keeps piece ids in the render state from step to step; the handle's read
    reports MJCF ids."""
    sim = _sim(ns.render.Options(lighting=True, terms=(ops.Use('depth_fog', **FOG),)))
    model = sim._model
    handle = sim.solver('render')
    for _ in range(2):
        sim.step()
        stored = sim._read('raster_geomid')['raster_geomid']
        np.testing.assert_array_equal(handle._read_stored('render_geomid')['render_geomid'], stored)
        np.testing.assert_array_equal(handle.read('render_geomid')['render_geomid'], _mapped(model, stored))


def test_render_shadow_geomids_are_mjcf_geoms():
    """The shadow step stores piece ids in shadow_geomid and shadow_ray_geomid; the handle's read reports MJCF
    ids and _read_stored keeps the piece ids."""
    sim = _sim(ns.render.Options(shadows=True))
    model = sim._model
    handle = sim.solver('render')
    sim.step()
    names = ('shadow_geomid', 'shadow_ray_geomid')
    stored = handle._read_stored(*names)
    assert _renamed(np.asarray(model.geom_source), stored['shadow_geomid'])
    public = handle.read(*names)
    for name in names:
        np.testing.assert_array_equal(public[name], _mapped(model, stored[name]), strict=True)
        assert public[name].max() < int(model.nsourcegeom)


def _poses(sim):
    poses = sim.read(*wiring_pathtrace._POSES)
    return tuple(poses[name] for name in wiring_pathtrace._POSES)


SETTINGS = dict(spp=1, bounces=0, jitter=False, outputs=('depth', 'segmentation'))


def test_pathtrace_query_segmentation_is_mjcf_geoms():
    """sim.query('pathtrace') reports MJCF geom ids; the renderer itself hits pieces."""
    sim = _sim(ns.render.Options(pathtrace=PathTrace(**SETTINGS)))  # the camera renders with these settings
    model = sim._model
    sim.forward()
    settings = PathTrace(**SETTINGS)
    raw = dict(ops.run('pathtrace', model, *_poses(sim), settings, np.zeros(1, np.uint32), device='reference',
                       history=None))['segmentation']
    assert _renamed(np.asarray(model.geom_source), raw)
    images = sim.query('pathtrace', settings=settings)
    np.testing.assert_array_equal(images['segmentation'], _mapped(model, raw), strict=True)
    np.testing.assert_array_equal(images['segmentation'], source_geoms(model, raw))
    # the camera maps nothing a second time
    segmentation = sim.camera('top').render(mode='pathtrace', rgb=False, segmentation=True)['segmentation']
    np.testing.assert_array_equal(segmentation, images['segmentation'][:, 0])


def test_pathtrace_latest_frame_is_mjcf_geoms():
    """Frames made inside the step loop store and return MJCF geom ids, through the query and the camera."""
    sim = _sim(ns.render.Options(pathtrace=PathTrace(every=1, **SETTINGS)))
    model = sim._model
    sim.step()
    stored = sim.solver('render').pathtrace.latest['segmentation']
    raw = dict(ops.run('pathtrace', model, *_poses(sim), PathTrace(**SETTINGS), np.zeros(1, np.uint32),
                       device='reference', history=None))['segmentation']
    assert _renamed(np.asarray(model.geom_source), raw)
    np.testing.assert_array_equal(stored, _mapped(model, raw))
    latest = sim.query('pathtrace', latest=True)
    np.testing.assert_array_equal(latest['segmentation'], stored)
    segmentation = sim.camera('top').render(mode='pathtrace', rgb=False, segmentation=True)['segmentation']
    np.testing.assert_array_equal(segmentation, stored[:, 0])


def test_instance_pixel_view_takes_a_table_per_mjcf_geom():
    """A label table with one entry per MJCF geom covers every piece of the split mesh."""
    sim = _sim(ns.render.Options(lighting=True))
    model = sim._model
    sim.step()
    table = np.array([3, 7], np.int32)
    assert len(table) == int(model.nsourcegeom)
    result = sim.query('instance_pixel_view', label_to_instance=table)
    stored = sim._read('raster_geomid', 'raster_depth')
    wide = piece_table(model, table)
    assert len(wide) == int(model.ngeom)
    expected = ops.reference('instance_pixel_view')(stored['raster_geomid'], stored['raster_depth'], wide,
                                                    np.array([3, 7], np.int32))
    for name, value in zip(expected._fields, expected, strict=True):
        np.testing.assert_array_equal(getattr(result, name), value, err_msg=name)
    public = sim.read('raster_geomid')['raster_geomid']
    for slot, label in enumerate((3, 7)):
        seen = (public >= 0) & (table[np.clip(public, 0, None)] == label)
        np.testing.assert_array_equal(result.pixel_count[..., slot], seen.sum(axis=(-2, -1)))


def _column(scene, name):
    from neuron_sim.render.pathtrace.pathtrace_scene.static import MATERIAL

    return scene.material[:, MATERIAL.index(name)]


@pytest.mark.parametrize('target', ['solid', 0, 'ball', 1])
def test_pathtrace_geom_override_covers_every_piece(target):
    """A ('geom', id or name) override names an MJCF geom, as the segmentation does, and covers every convex
    piece of a split mesh; an id after the split mesh still names the MJCF geom, not the model geom."""
    from neuron_sim.render.pathtrace.pathtrace_scene import host
    from neuron_sim.render.pathtrace.pathtrace_scene.static import PathMaterial

    model = _sim()._model
    source = np.asarray(model.geom_source)
    mjcf = 0 if target in ('solid', 0) else 1
    scene = host.scene(model, PathTrace(materials=[(('geom', target), PathMaterial(metallic=1.))]))
    metallic = _column(scene, 'metallic')
    np.testing.assert_array_equal(metallic == 1, source == mjcf)
    assert (source == mjcf).sum() == (3 if mjcf == 0 else 1)


def test_pathtrace_geom_override_past_the_mjcf_geoms_is_unknown():
    from neuron_sim.render.pathtrace.pathtrace_scene import host
    from neuron_sim.render.pathtrace.pathtrace_scene.static import PathMaterial

    model = _sim()._model
    with pytest.raises(ValueError, match='unknown material key'):
        host.scene(model, PathTrace(materials=[(('geom', int(model.nsourcegeom)), PathMaterial(metallic=1.))]))


def test_per_geom_render_tables_take_one_entry_per_mjcf_geom():
    """Per-geom Options tables and term constants sized by MJCF geoms are widened to every piece; tables sized by
    pieces are used as given."""
    from neuron_sim.render.wiring import frame, material_atlas, material_layer_blend, statics, two_sided_material

    model = _sim()._model
    source = np.asarray(model.geom_source)
    nsource, ngeom = int(model.nsourcegeom), int(model.ngeom)
    per_mjcf = np.array([.25, .75])
    np.testing.assert_array_equal(statics.geom_rows(model, per_mjcf), per_mjcf[source])
    per_piece = np.arange(ngeom, dtype=float)
    np.testing.assert_array_equal(statics.geom_rows(model, per_piece), per_piece)
    np.testing.assert_array_equal(material_atlas.per_geom(per_mjcf, model, 'lod'), per_mjcf[source])
    back = np.array([[1., 0, 0], [0, 1, 0]])
    two_sided = two_sided_material.table({'back_rgb': back, 'two_sided': [True, False]}, model)
    np.testing.assert_array_equal(two_sided['back_rgb'], back[source])
    np.testing.assert_array_equal(two_sided['two_sided'], np.array([True, False])[source])
    layers = material_layer_blend.table({'rgb': back[:, None], 'shininess': np.ones((nsource, 1)),
                                         'weights': np.ones((nsource, 1))}, model)
    np.testing.assert_array_equal(layers['rgb'][:, 0], back[source])
    geomid = np.array([[0, ngeom - 1, -1]])
    np.testing.assert_array_equal(frame.per_geom(per_mjcf, geomid, ngeom, np.float64, model),
                                  [[per_mjcf[source[0]], per_mjcf[source[-1]], 0]])
    with pytest.raises(ValueError, match=f'nsourcegeom={nsource} MJCF geoms or ngeom={ngeom} pieces'):
        two_sided_material.table({'back_rgb': np.zeros((nsource + 1, 3))}, model)
