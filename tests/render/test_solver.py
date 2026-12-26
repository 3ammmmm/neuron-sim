"""The render solver handle: a copy (``copy.copy``, ``Sim.fork``) keeps its own path traced frame store, and
``reset`` keeps the new random draws of a plain ``sim.reset``.
"""

import copy

import numpy as np

from neuron_sim import randomize
from neuron_sim.render.pathtrace.pathtrace_scene import static
from neuron_sim.render.solver import Options
from neuron_sim.sim import Sim

# One emissive sphere on a slide joint seen from above by one small camera.
XML = '''<mujoco><option gravity="0 0 0"/>
    <asset><material name="glow" emission="1" rgba="1 .5 .25 1"/></asset>
    <worldbody>
    <camera name="top" pos="0 0 3" fovy="45" resolution="8 6"/>
    <body><joint name="slide" type="slide" axis="1 0 0"/>
        <geom name="ball" type="sphere" size=".8" material="glow"/></body>
    </worldbody></mujoco>'''


def stepping(every, nenv=2, **fields):
    """The sphere scene on the reference device with ``Options(pathtrace=PathTrace(every=every, ...))``."""
    settings = static.PathTrace(**{'spp': 1, 'bounces': 0, 'background': (.25, .5, 1.), 'every': every,
                                   **fields})
    sim = Sim(XML, nenv=nenv, device='reference')
    sim.attach(Options(pathtrace=settings))
    sim.forward()
    return sim


def state(frames):
    """The counters and the step of the latest frame of a frame store."""
    return frames.count, frames.frame, None if frames.latest is None else frames.latest['step']


def test_copy_has_its_own_frame_store():
    sim = stepping(1)
    sim.step()
    handle = sim.solver('render')
    frames = handle.pathtrace
    kept = state(frames)
    linear = frames.latest['linear'].copy()
    other = copy.copy(handle)
    assert other.pathtrace is not frames
    assert other.pathtrace.settings is frames.settings
    assert state(other.pathtrace) == kept
    assert other.pathtrace.latest['linear'] is not frames.latest['linear']
    np.testing.assert_array_equal(other.pathtrace.latest['linear'], linear)
    other.pathtrace.due()
    other.pathtrace.store({'linear': np.zeros_like(linear)}, other.pathtrace.count)
    assert state(frames) == kept
    np.testing.assert_array_equal(frames.latest['linear'], linear)


def test_fork_steps_without_moving_the_template_frames(tmp_path):
    sim = stepping(1)
    sim.step()
    path = tmp_path / 'state.bin'
    sim.save(path)
    frames = sim.solver('render').pathtrace
    kept = state(frames)
    latest = sim.query('pathtrace', latest=True)

    branch = sim.fork(path)
    assert branch.solver('render').pathtrace is not frames
    branch.step(3)
    assert state(branch.solver('render').pathtrace) == (kept[0] + 3, kept[1] + 3, kept[2] + 3)
    assert state(frames) == kept
    again = sim.query('pathtrace', latest=True)
    assert again['step'] == latest['step']
    np.testing.assert_array_equal(again['linear'], latest['linear'])

    branched = state(branch.solver('render').pathtrace)
    sim.step()
    assert state(frames) == (kept[0] + 1, kept[1] + 1, kept[2] + 1)
    assert state(branch.solver('render').pathtrace) == branched


def test_fork_keeps_the_temporal_history_apart(tmp_path):
    sim = stepping(1, jitter=False, denoise=static.Denoise(iterations=1, temporal=True))
    sim.step()
    path = tmp_path / 'state.bin'
    sim.save(path)
    frames = sim.solver('render').pathtrace
    history = frames.history
    count = history['count'].copy()

    branch = sim.fork(path)
    branch.step(2)
    assert frames.history is history
    np.testing.assert_array_equal(frames.history['count'], count)
    assert branch.solver('render').pathtrace.history is not history


def test_warmup_leaves_the_pathtrace_frames_alone():
    sim = stepping(2)
    frames = sim.solver('render').pathtrace
    assert sim.warmup() is True
    assert sim.solver('render').pathtrace is frames
    assert (frames.count, frames.frame, frames.latest, frames.history) == (0, 0, None, None)
    sim.step(2)
    assert state(frames) == (2, 1, 2)


def test_warmup_after_frames_keeps_the_latest_frame_current():
    sim = stepping(1, jitter=False, denoise=static.Denoise(iterations=1, temporal=True))
    sim.step(2)
    frames = sim.solver('render').pathtrace
    kept = state(frames)
    history = frames.history
    count = np.array(history['count'])
    assert frames.current()
    assert sim.warmup() is True
    assert sim.solver('render').pathtrace is frames
    assert state(frames) == kept
    assert frames.current()
    assert frames.history is history
    np.testing.assert_array_equal(frames.history['count'], count)


def _randomized(nenv=3):
    """The sphere scene with a mass randomization that draws on reset and the path traced frames attached."""
    settings = static.PathTrace(spp=1, bounces=0, background=(.25, .5, 1.), every=1)
    sim = Sim(XML, nenv=nenv, device='reference')
    sim.attach(randomize.Options(mass=(0.8, 1.2), on_reset=True, seed=3), Options(pathtrace=settings))
    sim.forward()
    return sim


def test_solver_reset_keeps_the_new_random_draws():
    sim, other = _randomized(), _randomized()
    episodes = sim.solver('randomize').read('episodes')['episodes'].copy()
    sim.solver('render').reset([1])
    other.reset([1])
    after = sim.solver('randomize').read('episodes', 'body_mass')
    np.testing.assert_array_equal(after['episodes'][[0, 2]], episodes[[0, 2]])
    assert after['episodes'][1] == episodes[1] + 1
    expected = other.solver('randomize').read('episodes', 'body_mass')
    np.testing.assert_array_equal(after['episodes'], expected['episodes'])
    np.testing.assert_array_equal(after['body_mass'][1], expected['body_mass'][1])
    # the next reset of the row draws the next episode, not the same one again
    sim.solver('render').reset([1])
    again = sim.solver('randomize').read('episodes', 'body_mass')
    assert again['episodes'][1] == episodes[1] + 2
    assert not np.array_equal(again['body_mass'][1], after['body_mass'][1])


def test_copy_marks_its_frame_store_stale():
    sim = stepping(1, jitter=False, denoise=static.Denoise(iterations=1, temporal=True))
    sim.step()
    handle = sim.solver('render')
    assert handle.pathtrace.current()
    other = copy.copy(handle)
    assert not other.pathtrace.current() and handle.pathtrace.current()
    assert (other.pathtrace.history['count'] == 0).all()
    assert (handle.pathtrace.history['count'] >= 1).all()
    # the latest frame is still readable
    np.testing.assert_array_equal(other.pathtrace.select()['linear'], handle.pathtrace.select()['linear'])


def test_fork_renders_the_checkpoint_not_the_parent_frame(tmp_path):
    sim = stepping(1)
    path = tmp_path / 'state.bin'
    sim.save(path)
    sim.write(qpos=np.full((2, 1), .6, np.float32))
    sim.forward()
    sim.step()
    branch = sim.fork(path)
    camera = branch.camera('top')
    # the parent's frame shows the moved sphere; the branch holds the checkpoint, so it renders anew
    assert not branch.solver('render').pathtrace.current()
    images = camera.render(mode='pathtrace')
    fresh = camera.render(mode='pathtrace', refresh=True)
    np.testing.assert_array_equal(images['rgb'], fresh['rgb'])
    assert not np.array_equal(images['rgb'], sim.camera('top').render(mode='pathtrace')['rgb'])
