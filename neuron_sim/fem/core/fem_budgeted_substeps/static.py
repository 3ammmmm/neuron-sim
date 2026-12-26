"""Shared tensor ports for adaptive tetrahedral stepping."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'fem_budgeted_substeps',
    ('position', 'velocity', 'density', 'acceleration', 'valid', 'fixed', 'dt'),
    ('position', 'velocity', 'external_impulse', 'substeps', 'actual_dt', 'remaining_dt',
     'insufficient_budget', 'blocked', 'complete'),
)
