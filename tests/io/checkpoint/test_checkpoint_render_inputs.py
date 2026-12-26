"""Restore, set_state, fork and warm-up of a Sim whose render topic declares inputs (texture coordinates).

The inputs of the render topic are not saved state: restoring rows keeps the Sim's own current inputs, and a
fork starts from copies of the template's.
"""

import numpy as np
from numpy.testing import assert_array_equal as equal

from tests.render.test_render_inputs_reset_clone import INPUTS, _sim, _uv

STATE = ('qpos', 'qvel', 'time')


def test_restore_keeps_the_current_render_inputs(tmp_path):
    sim = _sim()
    sim.step(2)
    path = tmp_path / 'state.bin'
    sim.save(path)
    saved = sim.read(*STATE)
    written = _uv(sim._model, 3, scale=.5)
    sim.solver('render').write(raster_uv=written)
    sim.step(3)
    current = sim.read(*INPUTS)

    sim.restore(path)
    after = sim.read(*STATE, *INPUTS)
    for name in STATE:
        equal(after[name], saved[name])
    for name in INPUTS:
        equal(after[name], current[name])
    equal(after['raster_uv'], written)


def test_restore_of_some_rows_keeps_the_render_inputs(tmp_path):
    sim = _sim()
    sim.step(2)
    path = tmp_path / 'state.bin'
    sim.save(path)
    saved = sim.read(*STATE)
    sim.step(3)
    stepped = sim.read(*STATE)
    current = sim.read(*INPUTS)

    sim.restore(path, selected=np.array([False, True, False]))
    after = sim.read(*STATE, *INPUTS)
    for name in STATE:
        equal(after[name][1], saved[name][1])
        equal(after[name][[0, 2]], stepped[name][[0, 2]])
    for name in INPUTS:
        equal(after[name], current[name])


def test_set_state_keeps_the_render_inputs():
    sim = _sim()
    state = sim.get_state()
    sim.step(2)
    current = sim.read(*INPUTS)
    sim.set_state(state)
    after = sim.read(*INPUTS)
    for name in INPUTS:
        equal(after[name], current[name])


def test_fork_starts_from_the_template_render_inputs(tmp_path):
    sim = _sim()
    sim.step(2)
    path = tmp_path / 'state.bin'
    sim.save(path)
    written = _uv(sim._model, 3, scale=.5)
    sim.solver('render').write(raster_uv=written)
    template = sim.read(*INPUTS)

    branch = sim.fork(path)
    equal(branch.read('qpos')['qpos'], sim.read('qpos')['qpos'])
    forked = branch.read(*INPUTS)
    for name in INPUTS:
        equal(forked[name], template[name])

    # The branch owns its inputs: writing them leaves the template alone.
    branch.solver('render').write(raster_uv=_uv(sim._model, 3, scale=.25))
    equal(sim.read('raster_uv')['raster_uv'], written)

    sim.step()
    other = sim.fork(path)
    other.step()
    equal(other.read('raster_rgb')['raster_rgb'], sim.read('raster_rgb')['raster_rgb'])


def test_reset_after_a_restore_puts_back_the_attach_time_inputs(tmp_path):
    sim = _sim()
    attached = sim.read(*INPUTS)
    sim.step(2)
    path = tmp_path / 'state.bin'
    sim.save(path)
    sim.solver('render').write(raster_uv=_uv(sim._model, 3, scale=.5))
    sim.step()
    sim.restore(path)
    sim.reset([0])
    after = sim.read(*INPUTS)
    for name in INPUTS:
        equal(after[name][0], attached[name][0])


def test_warmup_with_texture_restores_the_state():
    sim = _sim()
    sim.step()
    before = sim.read(*STATE)
    assert sim.warmup() is True
    after = sim.read(*STATE)
    for name in STATE:
        equal(after[name], before[name])
