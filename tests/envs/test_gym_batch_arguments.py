"""GymBatch and GymStep refuse a closed batch and fields the default observation cannot be made from."""

import numpy as np
import pytest

from neuron_sim.envs.gym_batch import GymBatch
from neuron_sim.envs.gym_step_extension import GymStep
from neuron_sim.errors import InvalidArgumentError
from tests.support.cases.gym_batch_scenarios import slide_model

NENV = 2


@pytest.mark.parametrize("adapter", [GymBatch, GymStep])
def test_step_after_close_is_refused(adapter):
    env = adapter(slide_model(), NENV, device="cpu")
    env.reset()
    action = np.zeros((NENV, env.action_width), np.float32)
    env.close()
    assert env.closed
    with pytest.raises(InvalidArgumentError, match="closed"):
        env.step(action)
    with pytest.raises(InvalidArgumentError, match="closed"):
        env.reset()


@pytest.mark.parametrize("adapter", [GymBatch, GymStep])
@pytest.mark.parametrize("fields", [("xpos",), ("qpos",), ("qvel", "ctrl")])
def test_default_observation_needs_qpos_and_qvel(adapter, fields):
    with pytest.raises(InvalidArgumentError, match="default observation is qpos and qvel"):
        adapter(slide_model(), NENV, device="cpu", fields=fields)


def test_fields_without_qpos_are_accepted_with_an_observation():
    env = GymBatch(slide_model(), NENV, device="cpu", fields=("xpos",),
                   observation=lambda state: state["xpos"].reshape(NENV, -1))
    obs, _ = env.reset()
    assert obs.shape[0] == NENV
