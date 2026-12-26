"""Inputs for Sim.write and checks for refreshed, same-time publications."""

import mujoco
import numpy as np

from neuron_sim.render.export.render_pose import RenderPose
from tests.support.cases.pose_image_joint_reference import check_frame, reference

OFFSETS = {'amber': (.045, -.025, .035), 'jade': (-.03, .05, -.02)}


def scene(reverse=False):
    bodies = []
    for name, center in zip(OFFSETS, ('-.64 -.18 0', '.64 .18 .1'), strict=True):
        point = ' '.join(map(str, OFFSETS[name]))
        bodies.append(f'''<body name="{name}" pos="{center}"><freejoint/>
          <geom name="{name}" type="box" size=".19 .19 .19"/>
          <site name="{name}" pos="{point}"/></body>''')
    if reverse:
        bodies.reverse()
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option gravity="0 0 0" timestep=".0625"><flag constraint="disable"/></option>
      <worldbody>{''.join(bodies)}
        <body name="rig" pos="0 0 4"><freejoint/>
          <inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/>
          <camera name="left" resolution="80 64" pos="-.24 .1 0" fovy="58"/>
          <camera name="right" resolution="80 64" pos=".23 -.1 .2" euler="3 -4 17" fovy="53"/>
        </body>
      </worldbody></mujoco>''')


def initial_state(model, nenv=3, seed=2958, dtype=np.float32):
    rng = np.random.default_rng(seed)
    qpos = np.tile(model.qpos0.astype(dtype), (nenv, 1))
    qvel = np.zeros((nenv, model.nv), dtype)
    for name, velocity in [('amber', (.6, 1, .2, 2, -4, 3)), ('jade', (-.5, -1, .3, -3, 1, 5)),
                           ('rig', (1, -.4, .2, .35, .55, -.7))]:
        body = model.body(name).id
        if name != 'rig':
            start = model.jnt_qposadr[model.body_jntadr[body]] + 3
            quat = rng.normal(size=(nenv, 4))
            qpos[:, start:start + 4] = quat / np.linalg.norm(quat, axis=1, keepdims=True)
        start = model.body_dofadr[body]
        qvel[:, start:start + 6] = rng.uniform(.85, 1.15, (nenv, 1)) * velocity
    return dict(qpos=qpos, qvel=qvel, time=np.zeros(nenv, dtype))


def _sources(model, inputs):
    sources = []
    for qpos, qvel, time in zip(inputs['qpos'], inputs['qvel'], inputs['time'], strict=True):
        source = mujoco.MjData(model)
        source.qpos[:] = qpos
        source.qvel[:] = qvel
        source.time = time
        sources.append(source)
    return sources


def frame_inputs(model, initial, count=4):
    """Independent C trajectory, one writable step entrance per frame."""
    sources = _sources(model, initial)
    for tick in range(count):
        if tick:
            for source in sources:
                mujoco.mj_step(model, source)
        yield {key: np.array([getattr(source, key) for source in sources], dtype=value.dtype)
               for key, value in initial.items()}


def _pose(model, publication):
    slots = {(obj.kind, obj.model_id): slot for slot, obj in enumerate(publication.objects)}
    assert len(slots) == len(publication.objects) == model.nbody + model.ngeom + model.ncam
    fields = {}
    for kind, lookup, count in [('body', model.body, model.nbody), ('geom', model.geom, model.ngeom),
                                ('cam', model.camera, model.ncam)]:
        indices = [slots[kind, index] for index in range(count)]
        names = tuple(publication.objects[index].name for index in indices)
        assert names == tuple(lookup(index).name for index in range(count))
        fields[kind + '_names'] = names
        prefix = '' if kind == 'body' else kind + '_'
        fields[prefix + 'xpos'] = publication.xpos[:, indices]
        fields[prefix + 'xmat'] = publication.xmat[:, indices]
    return RenderPose(**fields)


def check_publication(model, inputs, tick, publication, image):
    """Replay the actual entrance; image is raster.run output from that same forward."""
    np.testing.assert_array_equal(publication.frame, tick)
    np.testing.assert_array_equal(publication.updated, True)
    np.testing.assert_array_equal(inputs['time'], tick * model.opt.timestep)
    np.testing.assert_array_equal(publication.time, inputs['time'])
    np.testing.assert_array_equal(image.time, inputs['time'])
    pose = _pose(model, publication)
    names = tuple(OFFSETS) if tick % 2 == 0 else tuple(reversed(OFFSETS))
    local = np.array([OFFSETS[name] for name in names], dtype=inputs['qpos'].dtype)
    sources = _sources(model, inputs)
    for source in sources:
        mujoco.mj_forward(model, source)
    expected = reference(model, sources, names)
    maximum = check_frame(model, pose, image, names, local, expected)
    np.testing.assert_array_equal(image.raster_geomid == -1, image.raster_depth == -1, err_msg='background mask')
    for env, source in enumerate(sources):
        for cam, (width, height) in enumerate(model.cam_resolution):
            focal = height / (2 * np.tan(np.deg2rad(model.cam_fovy[cam]) / 2))
            for row, col in ((0, 0), (height - 1, width - 1)):
                ray = source.cam_xmat[cam].reshape(3, 3) @ [col + .5 - width / 2, height / 2 - row - .5, -focal]
                hit = np.empty(1, np.int32)
                assert mujoco.mj_ray(model, source, source.cam_xpos[cam], ray, None, True, -1, hit) == -1
                assert image.raster_geomid[env, cam, row, col] == -1, 'background geomid'
                assert image.raster_depth[env, cam, row, col] == -1, 'background depth'
    return maximum
