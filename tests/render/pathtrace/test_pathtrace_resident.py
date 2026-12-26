"""The resident path tracer (``pathtrace.kernel.resident``): rays, path state and film kept on the device.

On the reference device ``PathTrace(resident=True)`` keeps every lane in place with masks; its image equals the
compacted render. In the NKI simulator the resident loop (one ``Residency``, every stage kernel on every lane)
gives the image and the passes of the stage-by-stage kernel render, launches exactly the kernels its schedule
names, uploads nothing inside the sample loop but the 4-byte sample counter and downloads only at the end.

The simulator scenes keep every path on one side of the one difference the two kernel renders have (camera rays
and the fused intersection agree with the stage kernels to float32 rounding): no pixel ray grazes a silhouette,
and Russian roulette is off or decided far from its threshold.
"""

import dataclasses

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.render.pathtrace.pathtrace_scene.static import PathEnvironment, PathLight, PathMaterial, PathTrace
from neuron_sim.runtime import loader

OCTAHEDRON = ('vertex="1 0 0  -1 0 0  0 1 0  0 -1 0  0 0 1  0 0 -1" '
              'face="0 2 4  2 1 4  1 3 4  3 0 4  2 0 5  1 2 5  3 1 5  0 3 5"')
LAMP = '<light name="lamp" type="point" pos=".5 -.5 2" diffuse=".9 .9 .9"/>'
BULB = '<geom name="bulb" type="sphere" size=".2" pos="-.5 .4 .5" material="glow"/>'
ROOM_XML = f'''<mujoco><option gravity="0 0 0"/>
  <asset>
    <material name="glow" emission="2" rgba="1 .9 .7 1"/>
    <mesh name="gem" {OCTAHEDRON} scale=".2 .2 .3"/>
  </asset>
  <worldbody>
    {{light}}
    <camera name="down" pos="0 0 2.5" fovy="50" resolution="10 7"/>
    <geom name="floor" type="plane" size="0 0 1" rgba=".6 .6 .6 1"/>
    <body pos=".3 -.2 .3"><joint name="slide" type="slide" axis="1 0 0"/>
      <geom name="ball" type="sphere" size=".3" rgba=".7 .5 .3 1"/></body>
    <geom name="crystal" type="mesh" mesh="gem" pos="-.4 -.3 .3" rgba=".3 .6 .8 1"/>
    {{bulb}}
  </worldbody></mujoco>'''
PLANE_XML = f'''<mujoco><worldbody>
  {LAMP}
  <camera name="down" pos="0 0 2" fovy="60" resolution="8 6"/>
  <geom name="floor" type="plane" size="0 0 1"/>
</worldbody></mujoco>'''
CUTOUT_XML = '''<mujoco><worldbody>
  <camera name="down" pos="0 0 3" fovy="60" resolution="8 6"/>
  <geom name="screen" type="plane" size="5 5 .1" pos="0 0 1"/>
  <geom name="floor" type="plane" size=".8 .8 .1"/>
  <geom name="post" type="box" size=".15 .15 .3" pos=".3 .2 .3" rgba=".8 .3 .2 1"/>
</worldbody></mujoco>'''

FLOOR = PathMaterial.diffuse((.6, .6, .6))
PASSES = ('linear', 'srgb', 'albedo', 'normal', 'depth', 'segmentation')
CUTOUT_MATERIALS = {('geom', 'screen'): PathMaterial(alpha=.2, alpha_cutoff=.5), ('geom', 'floor'): FLOOR}


def setup(xml, qpos=(None,), dtype=np.float64):
    """Engine model and per-environment poses of ``xml``, one environment per entry of ``qpos``.

    An entry of ``qpos`` is None (the model's initial pose) or the joint positions of that environment. The
    poses are ``(geom_xpos, geom_xmat, cam_xpos, cam_xmat, light_xpos, light_xdir)`` with a leading environment
    axis and 3x3 rotation matrices, in ``dtype``; the model is cast to ``dtype``.
    """
    mjm = mujoco.MjModel.from_xml_string(xml)
    states = []
    for value in qpos:
        mjd = mujoco.MjData(mjm)
        if value is not None:
            mjd.qpos[:] = value
        mujoco.mj_forward(mjm, mjd)
        states.append(mjd)

    def stack(name, shape):
        return np.stack([np.asarray(getattr(state, name), np.float64).reshape(shape) for state in states]).astype(dtype)

    poses = (stack('geom_xpos', (mjm.ngeom, 3)), stack('geom_xmat', (mjm.ngeom, 3, 3)),
             stack('cam_xpos', (mjm.ncam, 3)), stack('cam_xmat', (mjm.ncam, 3, 3)),
             stack('light_xpos', (mjm.nlight, 3)), stack('light_xdir', (mjm.nlight, 3)))
    return loader.put_model(mjm).cast(dtype), poses


def render(model, poses, settings, device='reference', env=None, **options):
    """The outputs of the ``pathtrace`` operator on ``device``; ``options`` are ``first_sample`` and ``history``."""
    return ops.run('pathtrace', model, *poses, settings, env, device=device, **options)


def room(light=LAMP, bulb=BULB):
    return ROOM_XML.format(light=light, bulb=bulb)


def assert_same_outputs(got, want, names, tolerance):
    """Every output of ``names`` has the shape and dtype of ``want``; images agree to ``tolerance``, ids exactly."""
    for name in names:
        assert got[name].shape == want[name].shape, name
        assert got[name].dtype == want[name].dtype, name
        if name in ('segmentation', 'srgb'):
            continue
        assert np.isfinite(got[name]).all(), name
        np.testing.assert_allclose(got[name], want[name], rtol=tolerance, atol=tolerance, err_msg=name)
    if 'segmentation' in names:
        np.testing.assert_array_equal(got['segmentation'], want['segmentation'])


# --------------------------------------------------------------------------------------------------------------
# Reference device: fixed lanes with masks give the image of the compacted batch.
# --------------------------------------------------------------------------------------------------------------

REFERENCE_CASES = {
    'lamp and emitter': (room(), PathTrace(spp=2, bounces=3, background=(.2, .3, .4), outputs=PASSES,
                                           materials={('geom', 'floor'): FLOOR})),
    'environment and sun': (room(light='', bulb=''), PathTrace(
        spp=2, bounces=2, outputs=PASSES, environment=PathEnvironment(color=(.3, .4, .6)),
        lights=(PathLight.sun(direction=(0., .6, -.8), irradiance=(2., 2., 2.), angle=5.),))),
    'cutout and misses': (CUTOUT_XML, PathTrace(spp=2, bounces=2, rr_depth=1, outputs=PASSES,
                                                environment=PathEnvironment(color=(.5, .6, .7)),
                                                materials=CUTOUT_MATERIALS)),
}


@pytest.mark.parametrize('case', sorted(REFERENCE_CASES))
def test_reference_resident_equals_compaction(case):
    """On the reference device ``resident=True`` renders the image and passes of ``resident=False``."""
    xml, settings = REFERENCE_CASES[case]
    qpos = ((0.,), (.2,)) if 'slide' in xml else (None, None)
    model, poses = setup(xml, qpos=qpos)
    compacted = render(model, poses, settings, env=np.array([4, 9]), first_sample=3)
    resident = render(model, poses, dataclasses.replace(settings, resident=True), env=np.array([4, 9]),
                      first_sample=3)
    assert compacted['linear'].max() > 0
    assert list(resident) == list(compacted)
    assert_same_outputs(resident, compacted, PASSES, 1e-6)
    np.testing.assert_array_equal(resident['srgb'], compacted['srgb'])


# --------------------------------------------------------------------------------------------------------------
# NKI simulator: the resident loop against the stage-by-stage kernel render.
# --------------------------------------------------------------------------------------------------------------

SIMULATOR_CASES = {
    # Point light, a sampled emissive sphere (light pdf of hits), a mesh, two environments with their own ids,
    # a continued sample counter and every pass. All camera rays hit (an endless floor); bounce rays may leave.
    'lamp and emitter': (room(), PathTrace(spp=2, bounces=1, rr_depth=8, background=(.2, .3, .4), outputs=PASSES,
                                           materials={('geom', 'floor'): FLOOR})),
    # The environment and a sun, sampled as lights and found by escaping rays (light of escaping rays with MIS).
    'environment and sun': (room(bulb=''), PathTrace(
        spp=2, bounces=1, rr_depth=8, outputs=('linear', 'normal', 'depth'),
        environment=PathEnvironment(color=(.3, .4, .6)),
        lights=(PathLight.sun(direction=(0., .6, -.8), irradiance=(2., 2., 2.), angle=5.),))),
    # Alpha cutout rounds for camera and bounce rays, camera rays that miss, the environment seen directly and
    # behind a bounce, three bounces of surface sampling and Russian roulette from bounce 1.
    'cutout and misses': (CUTOUT_XML, PathTrace(spp=2, bounces=2, rr_depth=1, light_sampling=False,
                                                outputs=('linear', 'depth', 'segmentation'),
                                                environment=PathEnvironment(color=(.5, .6, .7)),
                                                materials=CUTOUT_MATERIALS)),
    # Camera rays that miss and paths that leave the scene before their last bounce, with light sampling on:
    # they keep the light they found (the direct-light step changes only lanes with a hit).
    'misses with light sampling': (CUTOUT_XML, PathTrace(spp=2, bounces=2, rr_depth=8, outputs=('linear', 'depth'),
                                                         environment=PathEnvironment(color=(.5, .6, .7)),
                                                         materials=CUTOUT_MATERIALS)),
}


@pytest.mark.simulator
@pytest.mark.parametrize('case', sorted(SIMULATOR_CASES))
def test_resident_render_equals_stage_kernels(case):
    """The resident render equals the stage-by-stage simulator render to 1e-4, passes and ids included."""
    xml, settings = SIMULATOR_CASES[case]
    qpos = ((0.,), (.2,)) if 'slide' in xml else (None, None)
    model, poses = setup(xml, qpos=qpos, dtype=np.float32)
    env = np.array([3, 11])
    staged = render(model, poses, settings, device='simulator', env=env, first_sample=5)
    resident = render(model, poses, dataclasses.replace(settings, resident=True), device='simulator', env=env,
                      first_sample=5)
    assert staged['linear'].max() > 0
    assert list(resident) == list(staged)
    assert_same_outputs(resident, staged, settings.outputs, 1e-4)


@pytest.mark.simulator
def test_resident_cutout_lets_rays_through():
    """Without scattering the resident render sees the floor and the post through the cut screen, and the
    environment where the floor ends."""
    model, poses = setup(CUTOUT_XML, dtype=np.float32)
    mjm = mujoco.MjModel.from_xml_string(CUTOUT_XML)
    floor = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
    post = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, 'post')
    settings = PathTrace(spp=1, bounces=0, jitter=False, resident=True, outputs=('linear', 'segmentation'),
                         environment=PathEnvironment(color=(.5, .6, .7)), materials=CUTOUT_MATERIALS)
    images = render(model, poses, settings, device='simulator')
    labels = images['segmentation']
    assert set(np.unique(labels)) == {-1, floor, post}
    np.testing.assert_allclose(images['linear'][labels == -1], np.broadcast_to((.5, .6, .7), (
        int((labels == -1).sum()), 3)), rtol=1e-5)


# --------------------------------------------------------------------------------------------------------------
# Transfers and launches, read from the Residency of the render.
# --------------------------------------------------------------------------------------------------------------


def recording(monkeypatch):
    """Replace the ``Residency`` of the resident loop by one that logs its puts, gets and runs; return the list
    the instances of one render are appended to."""
    from neuron_sim.render.pathtrace.pathtrace import kernel as pathtrace_kernel
    from neuron_sim.render.pathtrace.pathtrace_device.kernel import Residency

    made = []

    class Recording(Residency):
        def __init__(self, device=None):
            super().__init__(device)
            self.events = []
            made.append(self)

        def put(self, name, physical):
            array = np.asarray(physical)
            self.events.append(('put', name, array.shape, array.dtype))
            super().put(name, physical)

        def get(self, name):
            self.events.append(('get', name, None, None))
            return super().get(name)

        def run(self, kernel, inputs, outputs, *, batches=None):
            self.events.append(('run', kernel.segment, None, None))
            super().run(kernel, inputs, outputs, batches=batches)

    monkeypatch.setattr(pathtrace_kernel, 'Residency', Recording)
    return made


@pytest.mark.simulator
def test_only_the_sample_counter_is_uploaded_inside_the_loop(monkeypatch):
    """After the first launch the only uploads are the sample counters (4 bytes per lane); every download comes
    after the last launch; the launch count is the schedule's."""
    made = recording(monkeypatch)
    model, poses = setup(PLANE_XML, qpos=(None, None), dtype=np.float32)
    spp = 3
    settings = PathTrace(spp=spp, bounces=1, rr_depth=8, resident=True, outputs=('linear', 'segmentation'),
                         materials={('geom', 'floor'): FLOOR})
    render(model, poses, settings, device='simulator')
    store, = made
    events = store.events
    runs = [index for index, event in enumerate(events) if event[0] == 'run']
    first, last = runs[0], runs[-1]

    inside = [event for event in events[first:] if event[0] == 'put']
    assert [event[1] for event in inside] == ['sample'] * (spp - 1)
    samples = [event for event in events if event[0] == 'put' and event[1] == 'sample']
    assert len(samples) == spp
    for _, _, shape, dtype in samples:
        assert dtype == np.int32 and shape[-2:] == (1, 1)          # one 4-byte word per lane

    gets = [index for index, event in enumerate(events) if event[0] == 'get']
    assert gets and min(gets) > last
    assert sorted(events[index][1] for index in gets) == ['linear', 'segmentation']

    # Per sample: camera uniforms and rays (2); bounce 0: intersection, hit setup, surface, emission (4); light
    # uniforms, light sample, shadow test, shadow ray, visibility, surface evaluation, direct light, keep (8);
    # surface uniforms, surface sample, advance (3); bounce 1: intersection, hit setup, surface, emission (4);
    # film (1). Then one resolve.
    assert len(runs) == (2 + 4 + 8 + 3 + 4 + 1) * spp + 1
    batches = store.downloads // len(gets)
    assert batches >= 1
    assert store.launches == len(runs) * batches
    puts = sum(event[0] == 'put' for event in events)
    assert store.uploads == puts * batches


@pytest.mark.simulator
def test_render_hands_resident_settings_to_the_resident_loop(monkeypatch):
    """``render`` calls ``resident`` with every argument when ``settings.resident`` is set, and not otherwise."""
    from neuron_sim.render.pathtrace.pathtrace import kernel as pathtrace_kernel

    calls = []

    def fake(*args, **kwargs):
        calls.append((args, kwargs))
        return {'linear': None}

    monkeypatch.setattr(pathtrace_kernel, 'resident', fake)
    model, poses = setup(PLANE_XML, dtype=np.float32)
    settings = PathTrace(spp=1, bounces=0, resident=True)
    assert pathtrace_kernel.render(model, *poses, settings, None, first_sample=2) == {'linear': None}
    (args, kwargs), = calls
    assert args[0] is model and args[7] is settings
    assert kwargs == {'first_sample': 2, 'history': None}


@pytest.mark.simulator
def test_resident_without_environments():
    """A batch of no environments returns empty outputs of the right shapes and dtypes without a launch."""
    from neuron_sim.render.pathtrace.pathtrace import kernel as pathtrace_kernel

    model, poses = setup(PLANE_XML, dtype=np.float32)
    empty = tuple(pose[:0] for pose in poses)
    images = pathtrace_kernel.resident(model, *empty, PathTrace(outputs=('linear', 'srgb', 'depth', 'segmentation')))
    assert images['linear'].shape == (0, 1, 6, 8, 3) and images['linear'].dtype == np.float32
    assert images['srgb'].shape == (0, 1, 6, 8, 3) and images['srgb'].dtype == np.uint8
    assert images['depth'].shape == (0, 1, 6, 8) and images['segmentation'].dtype == np.int32
