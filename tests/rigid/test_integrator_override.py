"""``ns.rigid.Options(integrator=...)`` loads a model whose own integrator the engine does not run.

The override replaces the integrator before the model is checked, so ``implicit`` and ``discrete`` models load
with the integrator the Options name and step exactly like the same model written with that integrator. The
user's ``mujoco.MjModel`` is never changed.
"""

import mujoco
import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.types import IntegratorType

NENV = 3


def _xml(integrator):
    """A damped two-link arm with a velocity actuator, so the integrators differ in the damping terms."""
    return f"""<mujoco>
  <option integrator="{integrator}" timestep=".005"/>
  <worldbody>
    <body pos="0 0 1">
      <joint name="shoulder" axis="0 1 0" damping=".4"/>
      <geom type="capsule" fromto="0 0 0 .3 0 0" size=".03"/>
      <body pos=".3 0 0">
        <joint name="elbow" axis="0 1 0" damping=".2"/>
        <geom type="capsule" fromto="0 0 0 .25 0 0" size=".025"/>
      </body>
    </body>
  </worldbody>
  <actuator><velocity joint="elbow" kv="1.5"/></actuator>
</mujoco>"""


def _run(sim):
    offsets = np.float32(.1) * np.arange(NENV, dtype=np.float32)[:, None]
    start = np.array([.4, -.7], np.float32) + offsets
    sim.write(qpos=start, ctrl=np.full((NENV, 1), .8, np.float32))
    sim.step(20)
    return sim.read("qpos", "qvel")


def test_implicit_is_refused_without_the_option():
    with pytest.raises(ns.errors.UnsupportedModelError, match="IMPLICIT"):
        ns.Sim(_xml("implicit"), nenv=NENV)


@pytest.mark.parametrize("source", ["text", "mjmodel"])
def test_override_steps_like_the_model_written_with_it(source):
    model = mujoco.MjModel.from_xml_string(_xml("implicit"))
    given = _xml("implicit") if source == "text" else model
    sim = ns.Sim(given, nenv=NENV, options=[ns.rigid.Options(integrator="implicitfast")])
    expected = _run(ns.Sim(_xml("implicitfast"), nenv=NENV))
    result = _run(sim)
    for name in ("qpos", "qvel"):
        np.testing.assert_array_equal(result[name], expected[name], strict=True)
    assert sim._model.opt.integrator == IntegratorType.IMPLICITFAST
    assert sim.mjmodel.opt.integrator == IntegratorType.IMPLICIT
    assert model.opt.integrator == IntegratorType.IMPLICIT


def test_mjmodel_source_is_not_changed():
    model = mujoco.MjModel.from_xml_string(_xml("implicit"))
    flags, timestep = model.opt.enableflags, model.opt.timestep
    sim = ns.Sim(model, nenv=NENV, options=[ns.rigid.Options(integrator="implicitfast")])
    _run(sim)
    assert sim.mjmodel is model
    assert model.opt.integrator == IntegratorType.IMPLICIT
    assert (model.opt.enableflags, model.opt.timestep) == (flags, timestep)


def test_discrete_loads_with_euler():
    sim = ns.Sim(_xml("discrete"), nenv=NENV, options=[ns.rigid.Options(integrator="euler")])
    assert sim._model.opt.integrator == IntegratorType.EULER
    assert sim.mjmodel.opt.integrator == IntegratorType.DISCRETE
    result = _run(sim)
    expected = _run(ns.Sim(_xml("Euler"), nenv=NENV))
    np.testing.assert_array_equal(result["qpos"], expected["qpos"], strict=True)


def test_other_options_do_not_override():
    with pytest.raises(ns.errors.UnsupportedModelError, match="IMPLICIT"):
        ns.Sim(_xml("implicit"), nenv=NENV, options=[ns.rigid.Options()])
