"""On trainium, restore, fork and warm-up work with render inputs, and keep the Sim's own reset table.

A later reset after a restore puts topic state back to the attach-time values, as on the host.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.sim import Sim
from tests.render.test_render_inputs_reset_clone import INPUTS, SCENE, _options, _sim, _uv

pytestmark = pytest.mark.chip

STATE = ('qpos', 'qvel', 'time')


def _chip(nenv=3):
    sim = Sim(SCENE, nenv=nenv, device='trainium')
    sim.attach(_options(sim._model, nenv))
    sim.write(qvel=np.linspace(-1, 1, nenv, dtype=np.float32)[:, None])
    return sim


def test_warmup_with_texture_runs_on_trainium():
    sim = _chip()
    sim.step()
    before = sim.read(*STATE, *INPUTS)
    assert sim.warmup() is True
    after = sim.read(*STATE, *INPUTS)
    for name, value in before.items():
        equal(after[name], value)


@pytest.mark.parametrize('selected', [None, np.array([True, False, True])])
def test_reset_after_restore_matches_the_host(tmp_path, selected):
    results = []
    for sim in (_sim(), _chip()):
        sim.step(2)
        path = tmp_path / f'{sim.device}.bin'
        sim.save(path)
        sim.solver('render').write(raster_uv=_uv(sim._model, 3, scale=.5))
        sim.step()
        sim.restore(path, selected=selected)
        sim.reset([0])
        results.append(sim.read(*INPUTS))
    host, chip = results
    for name in INPUTS:
        equal(chip[name][0], host[name][0], err_msg=name)        # the reset row: attach-time values
    equal(chip['raster_uv'], host['raster_uv'])


def test_fork_then_reset_matches_the_host(tmp_path):
    results = []
    for sim in (_sim(), _chip()):
        sim.step(2)
        path = tmp_path / f'{sim.device}.bin'
        sim.save(path)
        sim.solver('render').write(raster_uv=_uv(sim._model, 3, scale=.5))
        branch = sim.fork(path)
        branch.reset([1])
        results.append(branch.read(*INPUTS))
    host, chip = results
    for name in INPUTS:
        equal(chip[name][1], host[name][1], err_msg=name)        # the reset row: attach-time values
    equal(chip['raster_uv'], host['raster_uv'])
