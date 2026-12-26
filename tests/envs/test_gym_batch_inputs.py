"""GymBatch and GymStep check their arguments up front and leave a caller's Scene as it was when a build fails."""

import numpy as np
import pytest

from neuron_sim import randomize
from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.envs.gym_step_extension import GymStep
from neuron_sim.errors import DeviceError, InvalidArgumentError, InvalidTypeError
from neuron_sim.scene import Scene

NENV = 2
MODEL = """
<mujoco>
  <option timestep="0.01" gravity="0 0 0" integrator="Euler"><flag constraint="disable"/></option>
  <worldbody>
    <body name="cart"><joint name="slide" type="slide" axis="1 0 0"/><geom size="0.1" mass="2"/></body>
  </worldbody>
  <actuator><motor joint="slide"/></actuator>
</mujoco>
"""


def _options():
    return [randomize.Options(mass=(0.5, 1.5), seed=5)]


# ------------------------------------------------------------------------------- a failed Scene build


@pytest.mark.parametrize("adapter", [GymBatch, GymStep])
def test_bad_device_leaves_the_scene_alone_and_a_retry_builds(adapter):
    scene = Scene(MODEL)
    options = _options()
    with pytest.raises(DeviceError):
        adapter(scene, NENV, device="gpu", options=options)
    assert scene._options == [] and not scene.built
    env = adapter(scene, NENV, device="cpu", options=options)
    assert env.sim is scene.sim and env.sim.nenv == NENV
    env.reset()


@pytest.mark.parametrize("adapter", [GymBatch, GymStep])
@pytest.mark.parametrize("nenv,error", [(-1, InvalidArgumentError), (True, InvalidTypeError),
                                        (2.0, InvalidTypeError)])
def test_bad_nenv_leaves_the_scene_alone(adapter, nenv, error):
    scene = Scene(MODEL)
    with pytest.raises(error, match="nenv"):
        adapter(scene, nenv, device="cpu", options=_options())
    assert scene._options == [] and not scene.built
    adapter(scene, NENV, device="cpu", options=_options())


@pytest.mark.parametrize("adapter", [GymBatch, GymStep])
def test_failed_build_puts_the_scene_options_back(adapter):
    scene = Scene(MODEL)
    kept = scene._options[:]
    scene.spec.option.timestep = 0.0          # Scene.build refuses it after the options were added
    with pytest.raises(ValueError, match="time step"):
        adapter(scene, NENV, device="cpu", options=_options())
    assert scene._options == kept and not scene.built
    scene.spec.option.timestep = 0.01
    env = adapter(scene, NENV, device="cpu", options=_options())
    assert "randomize" in env.sim._solvers
    env.reset()


# ----------------------------------------------------------------------------------------- options


@pytest.mark.parametrize("adapter", [GymBatch, GymStep])
@pytest.mark.parametrize("options", [None, (), randomize.Options(mass=(0.5, 1.5), seed=5)])
def test_options_take_the_forms_sim_takes(adapter, options):
    env = adapter(MODEL, NENV, device="cpu", options=options)
    env.reset()
    assert ("randomize" in env.sim._solvers) == (options not in (None, ()))


@pytest.mark.parametrize("adapter", [GymBatch, GymStep])
@pytest.mark.parametrize("options", [5, "randomize"])
def test_options_of_the_wrong_type_are_refused(adapter, options):
    with pytest.raises(InvalidTypeError, match="options"):
        adapter(MODEL, NENV, device="cpu", options=options)


# ------------------------------------------------------------------------------------------ fields


@pytest.mark.parametrize("adapter", [GymBatch, GymStep])
@pytest.mark.parametrize("fields", ["xpos", "qpos", None, 3, ("qpos", "qvel", 1), ("qpos", b"qvel")])
def test_fields_of_the_wrong_type_are_refused(adapter, fields):
    with pytest.raises(InvalidTypeError, match="fields"):
        adapter(MODEL, NENV, device="cpu", fields=fields,
                observation=lambda state: np.zeros((NENV, 1), np.float32))


def test_fields_list_is_accepted():
    env = GymBatch(MODEL, NENV, device="cpu", fields=["qpos", "qvel"])
    obs, _ = env.reset()
    assert obs.shape == (NENV, 2)


# --------------------------------------------------------------------------------------- callbacks


@pytest.mark.parametrize("adapter", [GymBatch, GymStep])
@pytest.mark.parametrize("name", ["observation", "reward", "terminated"])
def test_callbacks_must_be_callable(adapter, name):
    with pytest.raises(InvalidTypeError, match=name):
        adapter(MODEL, NENV, device="cpu", **{name: 1.0})


# -------------------------------------------------------------------------------------------- seed


@pytest.mark.parametrize("seed,error", [(-1, InvalidArgumentError), ("zero", InvalidTypeError),
                                        (0.5, InvalidTypeError)])
def test_bad_seed_is_refused_naming_seed(seed, error):
    with pytest.raises(error, match="seed"):
        GymBatch(MODEL, NENV, device="cpu", seed=seed)


@pytest.mark.parametrize("seed,error", [(-1, InvalidArgumentError), ("zero", InvalidTypeError)])
def test_bad_reset_seed_is_refused_and_keeps_the_generator(seed, error):
    env = GymBatch(MODEL, NENV, device="cpu", seed=3, reset_noise=0.1)
    rng = env.rng
    with pytest.raises(error, match="seed"):
        env.reset(seed=seed)
    assert env.rng is rng


def test_good_seed_is_reproducible():
    first = GymBatch(MODEL, NENV, device="cpu", seed=7, reset_noise=0.1).reset()[0]
    second = GymBatch(MODEL, NENV, device="cpu", seed=7, reset_noise=0.1).reset()[0]
    np.testing.assert_array_equal(first, second)
