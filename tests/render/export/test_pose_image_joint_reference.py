"""Joint post-step publication check for the NumPy reference renderer and external receiver."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.render.export.render_pose import export_render_pose
from neuron_sim.sim import Sim
from neuron_sim.render.core.raster import reference as raster
from tests.support.cases.pose_image_joint_reference import check_frame, reference

NAMES = ('tip', 'heel', 'wing')
OFFSETS = {'tip': (.04, -.02, .06), 'heel': (-.02, .03, .08), 'wing': (.03, .02, .1)}
PARTS = (
    '<geom name="tip" pos=".625 0 0" size=".16 .11 .06"/><site name="tip" pos=".665 -.02 .06"/>',
    '<geom name="heel" pos="-.375 -.25 0" size=".12 .14 .08"/><site name="heel" pos="-.395 -.22 .08"/>',
    '<geom name="wing" pos="-.125 .5 0" size=".14 .12 .1"/><site name="wing" pos="-.095 .52 .1"/>',
)
SCENE = """
<mujoco>
  <option gravity="0 0 0" timestep=".0625"><flag constraint="disable"/></option>
  <default><geom type="box"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 .1"/>
    <body name="marker" pos="0 0 1">
      <joint type="hinge" axis="0 0 1"/>
      {parts}
    </body>
    <body name="rig" pos="0 0 4">
      <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
      <joint type="slide" axis="1 0 0"/>
      <joint type="hinge" axis="0 0 1"/>
      <camera name="wide" resolution="96 72" pos=".125 -.125 0" fovy="58"/>
      <camera name="tilt" resolution="96 72" pos="-.25 .125 .25" euler="-4 -5 23" fovy="49"/>
    </body>
  </worldbody>
</mujoco>
"""


def sequence(dtype, mode, count):
    parts = PARTS[::-1] if mode == 'reorder' else PARTS
    model = mujoco.MjModel.from_xml_string(SCENE.format(parts=''.join(parts)))
    sim = Sim(model, nenv=3, device='reference', dtype=dtype)
    sources = [mujoco.MjData(model) for _ in range(3)]
    qpos = np.array([[0, -.25, .125], [.5, .25, -.25], [-.75, -.125, .5]], dtype)
    qvel = np.array([[21, 2, 4], [-16, -2, -5], [24, 1, -8]], dtype)
    if mode == 'camera':
        qvel[:, 0] = 0
    if mode == 'spin':
        qvel[:, 1:] = 0

    def reset(ids):
        sim.reset(ids, qpos=qpos[ids], qvel=qvel[ids])
        for env in ids:
            mujoco.mj_resetData(model, sources[env])
            sources[env].qpos[:] = qpos[env]
            sources[env].qvel[:] = qvel[env]

    reset([0, 1, 2])
    for tick in range(count):
        if mode == 'reset' and tick == 2:
            reset([1])
        sim.forward()
        for source in sources:
            mujoco.mj_forward(model, source)
        np.testing.assert_array_equal(sim.read('time')['time'].reshape(-1), [source.time for source in sources])
        names = NAMES[tick % 3:] + NAMES[:tick % 3] if mode == 'reorder' else NAMES
        local = np.array([OFFSETS[name] for name in names], dtype)
        pose = export_render_pose(sim._model, sim._data)
        image = raster.run(sim._model, sim._data)
        expected = reference(model, sources, names)
        yield model, pose, image, names, local, expected
        if tick + 1 < count:
            sim.step()
            for source in sources:
                mujoco.mj_step(model, source)
            unrefreshed = export_render_pose(sim._model, sim._data)
            check_frame(model, unrefreshed, image, names, local, expected)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mode', ['spin', 'camera', 'both', 'reorder', 'reset'])
def test_publication(dtype, mode):
    previous = None
    maximum = 0
    for tick, frame in enumerate(sequence(dtype, mode, 5)):
        model, _, image, names, _, expected = frame
        maximum = max(maximum, check_frame(*frame))
        if not tick:
            initial = expected
        if previous is not None:
            old_xy, old_names, old_image = previous
            order = [old_names.index(name) for name in names]
            changed = np.floor(expected.xy) != np.floor(old_xy[:, :, order])
            assert changed.any(axis=(-1, -2)).all()
            col, row = np.moveaxis(np.floor(expected.xy).astype(int), -1, 0)
            old_hits = old_image.raster_geomid[np.arange(3)[:, None, None], np.arange(model.ncam)[:, None], row, col]
            assert (old_hits != expected.geomid).any(axis=(1, 2)).all()
        if mode == 'reset' and tick == 2:
            np.testing.assert_array_equal(expected.xy[1], initial.xy[1])
            assert (expected.xy[[0, 2]] != initial.xy[[0, 2]]).any(axis=(1, 2, 3)).all()
        previous = expected.xy, names, image


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('fault', ['axes', 'ids', 'old_object', 'old_camera', 'old_image'])
def test_reject_mixed_frame(dtype, fault):
    before, after = sequence(dtype, 'both', 2)
    check_frame(*before)
    check_frame(*after)
    model, pose, image, names, local, expected = after
    old = before[1]
    if fault == 'axes':
        pose = replace(pose, cam_xmat=pose.cam_xmat.swapaxes(-1, -2))
    elif fault == 'ids':
        ids = image.raster_geomid
        first, second = (model.geom(name).id for name in names[:2])
        image = image.replace(raster_geomid=np.where(ids == first, second, np.where(ids == second, first, ids)))
    elif fault == 'old_object':
        pose = replace(pose, geom_xpos=old.geom_xpos, geom_xmat=old.geom_xmat)
    elif fault == 'old_camera':
        pose = replace(pose, cam_xpos=old.cam_xpos, cam_xmat=old.cam_xmat)
    else:
        image = before[2]
    message = 'raster_geomid' if fault in ('ids', 'old_image') else 'projection'
    with pytest.raises(AssertionError, match=message):
        check_frame(model, pose, image, names, local, expected)
