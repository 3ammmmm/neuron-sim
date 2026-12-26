"""Consume the already mixed target without rebuilding contact parameters."""

from neuron_sim.contact.material.material_response_step import reference as material_response_step
from neuron_sim.contact.material.material_response_step.static import RESPONSE as BINDING

__all__ = ('BINDING', 'run')


def run(model, data):
    return material_response_step.apply_response(model, data)
