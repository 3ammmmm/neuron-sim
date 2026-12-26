"""The 'pathtrace' query and the step-loop frames: the query row and the term row of the render topic, how
``run`` picks and overrides the settings, environment subsets, determinism, the images it returns, the checks of
its arguments, frames after every N-th step, ``latest=True``, ``Camera.render(mode='pathtrace')`` and the
temporal history passed from frame to frame.
"""

import inspect

import numpy as np
import pytest

from neuron_sim.errors import InvalidArgumentError
from neuron_sim.render import solver
from neuron_sim.render.pathtrace.pathtrace_frames.host import Frames
from neuron_sim.render.pathtrace.pathtrace_scene import static
from neuron_sim.render.pathtrace.pathtrace_scene.host import decode_srgb
from neuron_sim.render.solver import Options
from neuron_sim.render.wiring import pathtrace as wiring_pathtrace
from neuron_sim.sim import Sim

# One emissive sphere on a slide joint seen from above by two cameras. With bounces=0 a camera ray sees the
# sphere's emission (material emission times its colour) or the background, nothing else. The model colour is
# sRGB-encoded; the path tracer decodes it to linear values, about (1, .214, .0508).
XML = '''<mujoco><option gravity="0 0 0"/>
    <asset><material name="glow" emission="1" rgba="1 .5 .25 1"/></asset>
    <worldbody>
    <camera name="near" pos="0 0 3" fovy="45" resolution="8 6"/>
    <camera name="far" pos="0 0 3.5" fovy="45" resolution="8 6"/>
    <body><joint name="slide" type="slide" axis="1 0 0"/>
        <geom name="ball" type="sphere" size=".8" material="glow"/></body>
    </worldbody></mujoco>'''
NENV, NCAM, HEIGHT, WIDTH = 3, 2, 6, 8
SHIFT = (0., .5, -.3)
EMISSION = tuple(float(value) for value in decode_srgb((1., .5, .25)))
BACKGROUND = (.25, .5, 1.)


def tiny(nenv=NENV, options=()):
    """The emissive sphere scene on the reference device, each environment's sphere shifted along x, forwarded."""
    sim = Sim(XML, nenv=nenv, device='reference')
    if options:
        sim.attach(*options)
    sim.write(qpos=np.asarray(SHIFT[:nenv], np.float32)[:, None])
    sim.forward()
    return sim


def settings(**fields):
    return static.PathTrace(**{'spp': 1, 'bounces': 0, 'background': BACKGROUND, **fields})


def test_query_row():
    stage = solver.OPERATORS['pathtrace']
    assert stage.mode == 'query'
    assert stage.entry is wiring_pathtrace.run
    assert stage.option is None and not stage.writes and not stage.constants
    parameters = list(inspect.signature(wiring_pathtrace.run).parameters)
    assert list(stage.reads) == parameters[:len(stage.reads)]
    assert stage.reads['sim'] == 'sim' and stage.reads['device'] == 'device'
    assert solver.Solver.OPERATORS['pathtrace'] is stage


def test_query_shapes_and_values():
    sim = tiny()
    images = sim.query('pathtrace', spp=1, bounces=0, background=BACKGROUND)
    assert set(images) == {'linear', 'srgb'}
    linear, srgb = images['linear'], images['srgb']
    assert linear.dtype == np.float32 and linear.shape == (NENV, NCAM, HEIGHT, WIDTH, 3)
    assert srgb.dtype == np.uint8 and srgb.shape == (NENV, NCAM, HEIGHT, WIDTH, 3)
    assert np.isfinite(linear).all() and (linear >= 0).all()
    # the top-left corner sees past the sphere in every environment; the centre of the near camera sees the
    # unshifted sphere of environment 0
    np.testing.assert_allclose(linear[:, :, 0, 0], np.broadcast_to(BACKGROUND, (NENV, NCAM, 3)), rtol=1e-6)
    np.testing.assert_allclose(linear[0, 0, 2:4, 3:5], np.broadcast_to(EMISSION, (2, 2, 3)), rtol=1e-5)
    assert (srgb[:, :, 0, 0] == srgb[0, 0, 0, 0]).all()
    # an emitter of strength 1 shows the colour written in the model: rgba (1, .5, .25) as bytes
    np.testing.assert_allclose(srgb[0, 0, 2:4, 3:5].astype(int), np.broadcast_to((255, 128, 64), (2, 2, 3)), atol=1)


def test_query_environment_subset():
    sim = tiny()
    full = sim.query('pathtrace', spp=1, bounces=0, background=BACKGROUND)
    one = sim.query('pathtrace', spp=1, bounces=0, background=BACKGROUND, env_ids=[1])
    for name in ('linear', 'srgb'):
        assert one[name].shape == (1, NCAM, HEIGHT, WIDTH, 3)
        np.testing.assert_array_equal(one[name], full[name][1:2])
    pair = sim.query('pathtrace', settings=settings(), env_ids=[2, 0])
    for name in ('linear', 'srgb'):
        np.testing.assert_array_equal(pair[name], full[name][[2, 0]])


def test_query_is_deterministic():
    sim = tiny()
    first = sim.query('pathtrace', settings=settings(seed=7))
    second = sim.query('pathtrace', settings=settings(seed=7))
    for name in ('linear', 'srgb'):
        np.testing.assert_array_equal(first[name], second[name])


def test_query_uses_attached_settings():
    attached = tiny(options=(Options(pathtrace=settings()),))
    plain = tiny()
    expected = plain.query('pathtrace', settings=settings())
    images = attached.query('pathtrace')
    for name in ('linear', 'srgb'):
        np.testing.assert_array_equal(images[name], expected[name])
    # keyword arguments replace single fields of the attached settings; settings= replaces them all
    black = attached.query('pathtrace', background=(0., 0., 0.))
    np.testing.assert_array_equal(black['linear'][:, :, 0, 0], 0.)
    np.testing.assert_array_equal(black['srgb'][:, :, 0, 0], 0)
    explicit = attached.query('pathtrace', settings=settings(background=(0., 0., 0.)))
    np.testing.assert_array_equal(explicit['linear'], black['linear'])


def test_query_without_attached_settings_uses_defaults():
    sim = tiny(nenv=1, options=(Options(),))
    images = sim.query('pathtrace', spp=1, bounces=0)
    # PathTrace() has a black background
    np.testing.assert_array_equal(images['linear'][:, :, 0, 0], 0.)


def test_query_refuses_unknown_keywords():
    sim = tiny(nenv=1)
    with pytest.raises(ValueError, match='colour'):
        sim.query('pathtrace', spp=1, colour=(1., 0., 0.))


def test_query_refuses_invalid_values_and_settings():
    sim = tiny(nenv=1)
    with pytest.raises(ValueError, match='spp'):
        sim.query('pathtrace', spp=0)
    with pytest.raises(TypeError, match='PathTrace'):
        sim.query('pathtrace', settings={'spp': 1})
    with pytest.raises(IndexError):
        sim.query('pathtrace', spp=1, bounces=0, env_ids=[1])


def test_query_returns_the_named_outputs():
    sim = tiny()
    images = sim.query('pathtrace', settings=settings(jitter=False), outputs=('depth', 'segmentation', 'linear'))
    assert list(images) == ['depth', 'segmentation', 'linear']
    assert images['depth'].dtype == np.float32 and images['depth'].shape == (NENV, NCAM, HEIGHT, WIDTH)
    assert images['segmentation'].dtype == np.int32 and images['segmentation'].shape == (NENV, NCAM, HEIGHT, WIDTH)
    assert images['depth'][0, 0, 0, 0] == -1. and images['segmentation'][0, 0, 0, 0] == -1
    assert images['segmentation'][0, 0, 3, 4] == 0


def test_query_default_outputs_follow_denoise():
    """Default outputs gain the denoised pair with ``denoise=`` and lose it with ``denoise=None``; outputs the
    settings name stay as named."""
    sim = tiny()
    images = sim.query('pathtrace', settings=settings(), denoise=static.Denoise(iterations=1))
    assert list(images) == ['linear', 'srgb', 'denoised', 'denoised_srgb']
    images = sim.query('pathtrace', settings=settings(denoise=static.Denoise(iterations=1)), denoise=None)
    assert list(images) == ['linear', 'srgb']
    images = sim.query('pathtrace', settings=settings(outputs=('linear', 'depth')),
                       denoise=static.Denoise(iterations=1))
    assert list(images) == ['linear', 'depth']


# ------------------------------------------------------------------------------------------- step-loop frames

class Calls:
    """Wraps ``ops.run`` of the glue module and keeps the keyword arguments of every 'pathtrace' render."""

    def __init__(self, monkeypatch):
        self.calls = []
        original = wiring_pathtrace.ops.run

        def run(name, *args, **kwargs):
            if name == 'pathtrace':
                self.calls.append(kwargs)
            return original(name, *args, **kwargs)

        monkeypatch.setattr(wiring_pathtrace.ops, 'run', run)

    def __len__(self):
        return len(self.calls)


def stepping(every, nenv=NENV, **fields):
    """The emissive sphere scene with ``Options(pathtrace=settings(every=every, **fields))`` attached."""
    return tiny(nenv=nenv, options=(Options(pathtrace=settings(every=every, **fields)),))


def test_frames_row():
    stage = solver.OPERATORS['pathtrace_frames']
    assert stage.mode == 'after'
    assert stage.entry is wiring_pathtrace.frame
    # the poses are read inside the entry, on due steps only
    assert dict(stage.reads) == {'sim': 'sim', 'device': 'device'}
    assert not stage.writes and not stage.constants
    parameters = list(inspect.signature(wiring_pathtrace.frame).parameters)
    assert list(stage.reads) == parameters
    assert solver.Solver.OPERATORS['pathtrace_frames'] is stage


def test_options_append_the_frames_term():
    sim = stepping(2)
    options = sim.solver('render').options
    assert options.terms == ('pathtrace_frames',)
    assert [(term[0], term[1]) for term in sim._terms] == [('render', 'pathtrace_frames')]
    assert isinstance(sim.solver('render').pathtrace, Frames)


def test_every_two_over_five_steps(monkeypatch):
    sim = stepping(2)
    calls = Calls(monkeypatch)
    frames = sim.solver('render').pathtrace
    seen = []
    for _ in range(5):
        sim.step()
        seen.append((frames.count, frames.frame, None if frames.latest is None else frames.latest['step']))
    assert seen == [(1, 0, None), (2, 1, 2), (3, 1, 2), (4, 2, 4), (5, 2, 4)]
    assert len(calls) == 2
    # frame k starts at the sample counter k * spp; the history is passed only with temporal denoising
    assert [call['first_sample'] for call in calls.calls] == [0, 1]
    assert all(call['history'] is None for call in calls.calls)
    assert not frames.current()


def test_frames_read_the_poses_on_due_steps_only(monkeypatch):
    sim = stepping(3)
    reads = []
    original = sim.read

    def read(*fields, **kwargs):
        reads.append(fields)
        return original(*fields, **kwargs)

    monkeypatch.setattr(sim, 'read', read)
    sim.step(2)
    assert not [fields for fields in reads if 'geom_xpos' in fields]
    sim.step()
    assert [fields for fields in reads if 'geom_xpos' in fields] == [
        ('geom_xpos', 'geom_xmat', 'cam_xpos', 'cam_xmat', 'light_xpos', 'light_xdir')]
    # the frame holds the poses of the due step: the same image as a query after it
    latest = sim.query('pathtrace', latest=True)
    np.testing.assert_array_equal(latest['linear'], sim.query('pathtrace')['linear'])


def test_every_counts_across_step_calls(monkeypatch):
    sim = stepping(2, spp=3)
    calls = Calls(monkeypatch)
    sim.step(5)
    frames = sim.solver('render').pathtrace
    assert (frames.count, frames.frame, frames.latest['step']) == (5, 2, 4)
    sim.step(1)
    assert (frames.count, frames.frame, frames.latest['step']) == (6, 3, 6)
    assert frames.current()
    assert [call['first_sample'] for call in calls.calls] == [0, 3, 6]


def test_latest_returns_the_stored_frame():
    sim = stepping(1)
    sim.step()
    latest = sim.query('pathtrace', latest=True)
    assert set(latest) == {'linear', 'srgb', 'step'}
    assert latest['step'] == 1
    assert latest['linear'].dtype == np.float32 and latest['linear'].shape == (NENV, NCAM, HEIGHT, WIDTH, 3)
    assert latest['srgb'].dtype == np.uint8 and latest['srgb'].shape == (NENV, NCAM, HEIGHT, WIDTH, 3)
    # frame 0 starts at sample counter 0, as a query does, and both see the poses of the same step
    rendered = sim.query('pathtrace')
    for name in ('linear', 'srgb'):
        np.testing.assert_array_equal(latest[name], rendered[name])
    pair = sim.query('pathtrace', latest=True, env_ids=[2, 0])
    for name in ('linear', 'srgb'):
        np.testing.assert_array_equal(pair[name], latest[name][[2, 0]])


def test_latest_refusals():
    plain = tiny(nenv=1)
    with pytest.raises(ValueError, match='every=N'):
        plain.query('pathtrace', latest=True)
    unattached = tiny(nenv=1, options=(Options(pathtrace=settings()),))
    with pytest.raises(ValueError, match='every=N'):
        unattached.query('pathtrace', latest=True)
    sim = stepping(2, nenv=1)
    with pytest.raises(ValueError, match='after step 2'):
        sim.query('pathtrace', latest=True)
    sim.step(2)
    with pytest.raises(ValueError, match='latest=True'):
        sim.query('pathtrace', latest=True, spp=2)
    with pytest.raises(ValueError, match='latest=True'):
        sim.query('pathtrace', latest=True, settings=settings())
    with pytest.raises(TypeError, match='latest'):
        sim.query('pathtrace', latest='yes')


def test_temporal_history_passes_between_frames(monkeypatch):
    sim = stepping(1, jitter=False, denoise=static.Denoise(iterations=1, temporal=True))
    calls = Calls(monkeypatch)
    frames = sim.solver('render').pathtrace
    assert frames.temporal
    sim.step()
    first = frames.history
    assert first is not None and calls.calls[0]['history'] is None
    assert set(frames.latest) == {'linear', 'srgb', 'denoised', 'denoised_srgb', 'step'}
    assert (first['count'] == 1).all()
    sim.step()
    assert calls.calls[1]['history'] is first
    second = frames.history
    assert second is not first
    # a static scene and camera: the history is accepted where the first frame hit the sphere
    assert second['count'].max() == 2 and second['count'].min() >= 1
    assert (second['count'][first['segmentation'] >= 0] == 2).all()


# ------------------------------------------------------------------------------------------- the camera

def test_camera_pathtrace_keys_and_dtypes():
    sim = tiny(options=(Options(pathtrace=settings(jitter=False)),))
    camera = sim.camera('near')
    images = camera.render(rgb=True, depth=True, segmentation=True, normal=True, mode='pathtrace')
    assert set(images) == {'rgb', 'depth', 'segmentation', 'normal'}
    assert images['rgb'].dtype == np.uint8 and images['rgb'].shape == (NENV, HEIGHT, WIDTH, 3)
    assert images['depth'].dtype == np.float32 and images['depth'].shape == (NENV, HEIGHT, WIDTH)
    assert images['segmentation'].dtype == np.int32 and images['segmentation'].shape == (NENV, HEIGHT, WIDTH)
    assert images['normal'].dtype == np.float32 and images['normal'].shape == (NENV, HEIGHT, WIDTH, 3)
    rendered = sim.query('pathtrace')
    np.testing.assert_array_equal(images['rgb'], rendered['srgb'][:, 0])
    # the corner sees the background, the centre the sphere (geom 0) from about 3 - .8 away, facing up
    assert (images['depth'][:, 0, 0] == -1.).all() and (images['segmentation'][:, 0, 0] == -1).all()
    assert images['segmentation'][0, 3, 4] == 0
    assert abs(images['depth'][0, 3, 4] - 2.2) < .05
    centre = images['normal'][0, 3, 4]
    assert abs(np.linalg.norm(centre) - 1.) < 1e-3 and centre[2] > .9
    only = camera.render(mode='pathtrace', env_ids=[1])
    assert set(only) == {'rgb'}
    np.testing.assert_array_equal(only['rgb'], images['rgb'][1:2])


def test_camera_pathtrace_denoised_rgb():
    sim = tiny(nenv=1, options=(Options(pathtrace=settings(denoise=static.Denoise(iterations=1))),))
    images = sim.camera('far').render(mode='pathtrace')
    rendered = sim.query('pathtrace')
    np.testing.assert_array_equal(images['rgb'], rendered['denoised_srgb'][:, 1])


def test_camera_uses_the_current_frame(monkeypatch):
    sim = stepping(2)
    camera = sim.camera('near')
    sim.step(2)
    frames = sim.solver('render').pathtrace
    calls = Calls(monkeypatch)
    images = camera.render(mode='pathtrace')
    assert len(calls) == 0
    np.testing.assert_array_equal(images['rgb'], frames.latest['srgb'][:, 0])
    # outputs the frame does not hold, refresh=True and a frame of an earlier step render anew
    camera.render(depth=True, mode='pathtrace')
    assert len(calls) == 1 and calls.calls[-1]['history'] is None
    camera.render(mode='pathtrace', refresh=True)
    assert len(calls) == 2
    sim.step()
    assert not frames.current()
    stale = camera.render(mode='pathtrace')
    assert len(calls) == 3
    np.testing.assert_array_equal(stale['rgb'], sim.query('pathtrace')['srgb'][:, 0])


def test_camera_pathtrace_records():
    sim = tiny(options=(Options(pathtrace=settings()),))
    camera = sim.camera('near')
    camera.start_recording(env=2)
    images = camera.render(mode='pathtrace', env_ids=[0])
    camera.render(rgb=False, depth=True, mode='pathtrace', env_ids=[1])
    rendered = sim.query('pathtrace')
    assert len(camera._frames) == 2
    for frame in camera._frames:
        assert frame.dtype == np.uint8 and frame.shape == (HEIGHT, WIDTH, 3)
        np.testing.assert_array_equal(frame, rendered['srgb'][2, 0])
    np.testing.assert_array_equal(images['rgb'], rendered['srgb'][:1, 0])


def test_camera_raster_mode_unchanged():
    sim = tiny(nenv=1)
    camera = sim.camera('near')
    default = camera.render(depth=True)
    explicit = camera.render(depth=True, mode='raster')
    assert set(default) == set(explicit) == {'rgb', 'depth'}
    for name in default:
        np.testing.assert_array_equal(default[name], explicit[name])


@pytest.mark.parametrize('mode', ['path', 'PATHTRACE', None, 3])
def test_camera_refuses_unknown_modes(mode):
    sim = tiny(nenv=1)
    with pytest.raises(InvalidArgumentError, match='mode'):
        sim.camera('near').render(mode=mode)


# ------------------------------------------------------------------- state changes without a step

def _moved(sim, shift=.4):
    """Move every sphere by ``shift`` along x and step once, so the step loop stores a frame of the new poses."""
    qpos = sim.read('qpos')['qpos'] + np.float32(shift)
    sim.write(qpos=qpos)
    sim.forward()
    sim.step()


def test_camera_after_restore_renders_the_restored_state(tmp_path):
    sim = stepping(1)
    camera = sim.camera('near')
    sim.step()
    path = tmp_path / 'state.bin'
    sim.save(path)
    _moved(sim)
    sim.restore(path)
    assert not sim.solver('render').pathtrace.current()
    images = camera.render(mode='pathtrace')
    fresh = camera.render(mode='pathtrace', refresh=True)
    np.testing.assert_array_equal(images['rgb'], fresh['rgb'])
    # latest=True still returns the frame the step loop made last
    assert sim.query('pathtrace', latest=True)['step'] == 2


def test_camera_after_set_state_renders_the_restored_state():
    sim = stepping(1)
    camera = sim.camera('near')
    sim.step()
    state = sim.get_state()
    _moved(sim)
    sim.set_state(state, selected=np.array([False, True, False]))
    assert not sim.solver('render').pathtrace.current()
    images = camera.render(mode='pathtrace')
    np.testing.assert_array_equal(images['rgb'], camera.render(mode='pathtrace', refresh=True)['rgb'])


def test_restore_restarts_the_temporal_history_of_the_restored_rows():
    sim = stepping(1, jitter=False, denoise=static.Denoise(iterations=1, temporal=True))
    sim.step(2)
    state = sim.get_state()
    frames = sim.solver('render').pathtrace
    before = frames.history
    count = before['count'].copy()
    assert (count >= 1).all()
    sim.set_state(state, selected=np.array([True, False, True]))
    assert (frames.history['count'][[0, 2]] == 0).all()
    np.testing.assert_array_equal(frames.history['count'][1], count[1])
    # the old history arrays are not written in place
    np.testing.assert_array_equal(before['count'], count)


def test_render_reset_restarts_the_temporal_history_of_the_reset_rows():
    sim = stepping(1, jitter=False, denoise=static.Denoise(iterations=1, temporal=True))
    sim.step(2)
    frames = sim.solver('render').pathtrace
    before = frames.history
    count = before['count'].copy()
    assert (count >= 1).all()
    sim.solver('render').reset([1])
    assert (frames.history['count'][1] == 0).all()
    np.testing.assert_array_equal(frames.history['count'][[0, 2]], count[[0, 2]])
    # the old history arrays are not written in place, and the latest frame no longer shows row 1
    np.testing.assert_array_equal(before['count'], count)
    assert not frames.current()


def test_sim_reset_restarts_the_temporal_history_of_the_reset_rows():
    sim = stepping(1, jitter=False, denoise=static.Denoise(iterations=1, temporal=True))
    sim.step(2)
    frames = sim.solver('render').pathtrace
    count = frames.history['count'].copy()
    sim.reset([1, 1])
    assert (frames.history['count'][1] == 0).all()
    np.testing.assert_array_equal(frames.history['count'][[0, 2]], count[[0, 2]])
    assert not frames.current()


def test_reset_rows_without_temporal_history_marks_the_frame_outdated():
    sim = stepping(1, jitter=False)
    sim.step(1)
    frames = sim.solver('render').pathtrace
    assert frames.history is None and frames.current()
    sim.solver('render').reset_rows(np.array([0]))
    assert frames.history is None and not frames.current()


def test_clone_copies_the_frame_and_history_rows():
    sim = stepping(1, jitter=False, denoise=static.Denoise(iterations=1, temporal=True))
    sim.step(2)
    frames = sim.solver('render').pathtrace
    latest = {name: np.array(value) for name, value in frames.latest.items() if name != 'step'}
    history = {name: np.array(value) for name, value in frames.history.items()}
    sim.clone([0], [2])
    for name, value in latest.items():
        np.testing.assert_array_equal(frames.latest[name][2], value[0])
        np.testing.assert_array_equal(frames.latest[name][[0, 1]], value[[0, 1]])
    for name, value in history.items():
        np.testing.assert_array_equal(frames.history[name][2], value[0])
        np.testing.assert_array_equal(frames.history[name][[0, 1]], value[[0, 1]])
    # the frame shows the cloned state of row 2, so it is still current
    assert frames.current()
    images = sim.camera('near').render(mode='pathtrace')
    np.testing.assert_array_equal(images['rgb'][2], images['rgb'][0])
