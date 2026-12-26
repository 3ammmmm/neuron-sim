"""Continue the committed record before the first position evaluation."""

from neuron_sim.io.randomization.step_randomization import unpack
from neuron_sim.io.randomization.randomize_step_adapter.static import BINDING
from neuron_sim.io.randomization.randomize_step import reference as randomize_step

__all__ = ['BINDING', 'run']


def run(model, data):
    config = model.stat['randomize_config']
    return data.replace(**config.pack(randomize_step.run(config, unpack(model, data))))
