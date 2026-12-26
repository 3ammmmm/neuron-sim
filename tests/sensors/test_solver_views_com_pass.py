"""Batch views next to a centre-of-mass pass: the views refresh cvel with the drawn (randomize) or overridden
(rigid body_override) body records, as the step does, on every device."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import neuron_sim as ns
from neuron_sim import randomize, sensors
from neuron_sim.io.state import step_batch_views as views
from neuron_sim.runtime import plan
from neuron_sim.sim import Sim

MODEL = """
<mujoco>
  <option timestep="0.01" integrator="Euler"><flag constraint="disable"/></option>
  <worldbody>
    <body name="upper" pos="0 0 1">
      <joint name="shoulder" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.04" mass="1"/>
      <body name="lower" pos="0.4 0 0">
        <joint name="elbow" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0.4 0 0" size="0.04" mass="1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

NENV = 4
DEVICES = ("cpu", pytest.param("simulator", marks=pytest.mark.simulator),
           pytest.param("trainium", marks=pytest.mark.chip))
TOLERANCE = dict(rtol=1e-4, atol=1e-5)
RECORDS = ("randomize_body_mass", "randomize_body_ipos", "randomize_body_inertia")


def _draw():
    return randomize.Options(mass=(0.5, 2.0), com=(-0.05, 0.05), seed=7)


def _randomized(device):
    return Sim(MODEL, NENV, device, options=[_draw(), sensors.Options(views=True)])


def _view_cvel(sim):
    return np.asarray(sim.solver("sensors").read("cvel")["cvel"])


def _forward_cvel(sim):
    sim.forward()
    return sim.read("cvel")["cvel"]


def _static_cvel(sim):
    """cvel of the model's own body records at the current state of ``sim``."""
    plain = Sim(MODEL, NENV, "cpu")
    plain.write(**{name: value.astype(np.float32) for name, value in sim.read("qpos", "qvel").items()})
    plain.forward()
    return plain.read("cvel")["cvel"]


@pytest.mark.parametrize("device", DEVICES)
def test_views_refresh_cvel_with_the_drawn_body_records(device):
    sim = _randomized(device)
    sim.step(5)
    published = _view_cvel(sim)
    expected = _forward_cvel(sim)
    assert_allclose(published, expected, **TOLERANCE)
    # The drawn masses and centres of mass move the subtree centre of mass, so the model's own records give
    # another cvel: the comparison above tells the two apart.
    assert not np.allclose(published, _static_cvel(sim), **TOLERANCE)


@pytest.mark.parametrize("device", ("cpu", pytest.param("simulator", marks=pytest.mark.simulator)))
def test_views_refresh_cvel_with_the_overridden_body_records(device):
    sim = Sim(MODEL, NENV, device, options=[ns.rigid.Options(body_override=True), sensors.Options(views=True)])
    randomize.inertia(sim, mass=(0.5, 2.0), com=(-0.05, 0.05), seed=3)
    sim.step(5)
    published = _view_cvel(sim)
    assert_allclose(published, _forward_cvel(sim), **TOLERANCE)
    assert not np.allclose(published, _static_cvel(sim), **TOLERANCE)


def test_a_write_through_the_views_publishes_with_the_drawn_records():
    sim = _randomized("cpu")
    qvel = np.tile(np.array([[1.0, -2.0]], sim.dtype), (NENV, 1))
    sim.solver("sensors").write(qvel=qvel)
    published = _view_cvel(sim)
    assert_allclose(published, _forward_cvel(sim), **TOLERANCE)
    assert not np.allclose(published, _static_cvel(sim), **TOLERANCE)


def test_views_declare_their_own_segment_next_to_a_centre_of_mass_pass():
    sim = _randomized("cpu")
    binding = views.declared(sim._model)
    assert binding.segment == "step_batch_views_randomize_com_entry"
    assert set(RECORDS) <= set(binding.reads)
    assert binding.writes == views.BINDING.writes
    sim.step()
    assert binding.segment in [step["segment"] for step in sim.last_run()["steps"]]

    plain = Sim(MODEL, NENV, "cpu", options=[sensors.Options(views=True)])
    assert views.declared(plain._model) == views.BINDING


@pytest.mark.simulator
def test_resident_view_stages_run_the_drawn_centre_of_mass_pass():
    items = plan.declarations(Sim(MODEL, NENV, "cpu", options=[_draw()])._model)
    model = views.scope(Sim(MODEL, NENV, "cpu")._model, items)
    extensions, _ = views.device_extensions(model, NENV)
    segments = [item.binding.segment for item in extensions]
    assert any(segment.startswith("views_randomize_com_entry_") for segment in segments)
    assert not any(segment.startswith("views_com_pos_") for segment in segments)
    reads = {name for item in extensions for name in item.binding.reads}
    assert set(RECORDS) <= reads
    names = [spec.name for item in extensions for spec in item.state]
    assert len(names) == len(set(names))
    # kinematics and the centre-of-mass pass both write xipos; each keeps its own private copy
    assert {"view_xipos", "view_randomize_com_entry_xipos"} <= set(names)
