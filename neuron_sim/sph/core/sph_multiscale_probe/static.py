"""Tensor ports for a snapshot of multiscale SPH probes."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'sph_multiscale_probe',
    ('pos', 'mass', 'density', 'valid', 'smoothing_length', 'field', 'probe_pos', 'radius'),
    ('value', 'gradient', 'support', 'probe_valid'),
)
