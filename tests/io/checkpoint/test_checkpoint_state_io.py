"""Save, restore, fork and clone with large lazy fields, render chains, cloth identities and a sensor schedule.

- Fields above the loader's size threshold start as read-only broadcasts: reset, write and fork still work.
- A render chain is described in the checkpoint header by its passes, images and inputs, and its inputs are
  branch storage of their own.
- The environment identity of cloth state (``env_id``) stays each row's own under clone, partial restore and
  fork, so the next cloth step does not see two rows with one identity.
- With a sensor schedule, a restored row that had stepped shows the delivered (held) readings it showed when
  it was saved; a row that never stepped shows the raw readings of its forward.
"""

import json

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.io.checkpoint.checkpoint_branch_ownership import check_branch_ownership, restore_branch
from neuron_sim.io.checkpoint.checkpoint_step_extension import identity_fields
from neuron_sim.runtime import attach, loader
from neuron_sim.sensors.core.sensor_schedule import host as sensor_schedule
from neuron_sim.sim import Sim, _same_constant

XML = """<mujoco><option gravity="0 0 0" timestep="0.5"/>
<worldbody><body><joint type="slide" name="axis"/><geom mass="1" size="0.1"/></body></worldbody></mujoco>"""


# ------------------------------------------------------------------------------------------- lazy fields


def test_same_constant():
    constant = np.broadcast_to(np.float32(0), (4, 3))
    assert _same_constant(constant, np.zeros((2, 3), np.float32))
    assert _same_constant(constant, np.broadcast_to(np.float32(0), (2, 3)))
    assert _same_constant(constant, np.zeros((0, 3), np.float32))
    assert not _same_constant(constant, np.ones((2, 3), np.float32))
    row = np.broadcast_to(np.arange(3, dtype=np.float32), (4, 3))
    assert not _same_constant(row, np.zeros((2, 3), np.float32))


def test_reset_and_write_into_lazy_fields(monkeypatch):
    monkeypatch.setattr(loader, 'LAZY_THRESHOLD_BYTES', 0)
    assert not loader.make_data(Sim(XML, 1)._model, 4).qvel.flags.writeable
    sim = Sim(XML, 4)                                   # the constructor resets every field
    rows = np.arange(1, 5, dtype=np.float32)[:, None]
    sim.write(qvel=rows)
    equal(sim.read('qvel')['qvel'], rows)
    sim.reset([1])
    expected = rows.copy()
    expected[1] = 0
    equal(sim.read('qvel')['qvel'], expected)
    sim.reset()
    equal(sim.read('qvel')['qvel'], np.zeros_like(rows))


def test_fork_skips_constant_template_fields(tmp_path):
    sim = Sim(XML, 3)
    sim.write(qvel=np.arange(3, dtype=np.float32)[:, None])
    path = tmp_path / 'state.bin'
    sim.save(path)
    sim._data = sim._data.replace(qacc=np.broadcast_to(np.float32(0), sim._data.qacc.shape))
    branch = restore_branch(sim, path)
    check_branch_ownership(sim, branch)
    equal(branch.read('qvel')['qvel'], sim.read('qvel')['qvel'])


# ------------------------------------------------------------------------------------------ render chain


def _render():
    from tests.render.test_render_inputs_reset_clone import _sim

    return _sim()


def test_header_describes_the_render_chain(tmp_path):
    sim = _render()
    path = tmp_path / 'state.bin'
    sim.save(path)
    header = json.loads(path.read_bytes().partition(b'\n')[0])
    records = [entry for entry in header['extensions'] if entry[0] == 'render']
    assert len(records) == 1
    _, segments, outputs, inputs = records[0]
    assert segments and outputs
    assert 'raster_uv' in [name for name, _, _ in inputs]
    sim.restore(path)


def test_warmup_and_fork_with_a_render_chain(tmp_path):
    sim = _render()
    assert sim.warmup() is True
    path = tmp_path / 'state.bin'
    sim.save(path)
    branch = sim.fork(path)
    assert not np.shares_memory(branch._data.raster_uv, sim._data.raster_uv)
    check_branch_ownership(sim, branch)


# ------------------------------------------------------------------------------------------ cloth identity


def _cloth():
    from tests.cloth.wiring.case import attached, panel

    sim = attached(*panel(3))
    return sim, attach.field(sim, 'cloth', 'env_id')


def test_identity_fields_name_the_cloth_env_id():
    sim, name = _cloth()
    assert identity_fields(sim) == (name,)
    assert identity_fields(Sim(XML, 2)) == ()


def test_clone_keeps_each_row_identity():
    sim, name = _cloth()
    before = sim.read(name)[name].copy()
    position = attach.field(sim, 'cloth', 'position')
    sim.clone([0], [1])
    equal(sim.read(name)[name], before)
    state = sim.read(position)[position]
    equal(state[1], state[0])
    sim.step()


def test_partial_restore_keeps_each_row_identity(tmp_path):
    sim, name = _cloth()
    before = sim.read(name)[name].copy()
    path = tmp_path / 'state.bin'
    sim.save(path)
    sim.step()
    sim.restore(path, labels=[1, 0, 2], selected=np.array([True, False, False]))
    equal(sim.read(name)[name], before)
    sim.step()


def test_fork_keeps_the_template_identities(tmp_path):
    sim, name = _cloth()
    path = tmp_path / 'state.bin'
    sim.save(path)
    branch = sim.fork(path)
    equal(branch.read(name)[name], sim.read(name)[name])
    branch.step()


# --------------------------------------------------------------------------------------- sensor schedule


@pytest.fixture
def scheduled():
    from tests.sensors.core.test_sensor_schedule import SCENE

    sim = Sim(SCENE, 2)
    sensor_schedule.enable(sim, delay=.004)
    sim.write(qpos=np.array([[.125], [.25]], np.float32), qvel=np.array([[1], [-1]], np.float32))
    return sim


def test_restore_shows_the_delivered_readings(scheduled):
    sim = scheduled
    sim.step(3)
    shown = sim.read('sensordata')['sensordata']
    equal(shown, sensor_schedule.read_state(sim)['sensor_held'])
    state = sim.get_state()
    sim.step(2)
    sim.set_state(state)
    equal(sim.read('sensordata')['sensordata'], shown)


def test_restore_of_a_row_that_never_stepped_shows_raw_readings(scheduled):
    sim = scheduled
    sim.forward()
    raw = sim.read('sensordata')['sensordata']
    state = sim.get_state()
    sim.step(2)
    sim.set_state(state)
    equal(sim.read('sensordata')['sensordata'], raw)


def test_fork_shows_the_delivered_readings(scheduled, tmp_path):
    sim = scheduled
    sim.step(3)
    path = tmp_path / 'state.bin'
    sim.save(path)
    branch = sim.fork(path)
    equal(branch.read('sensordata')['sensordata'], sim.read('sensordata')['sensordata'])
