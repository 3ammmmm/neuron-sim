"""Batched FEM clock ports, independent of the rigid-body pipeline."""

from neuron_sim.types import Binding

STAGES = ()
STATE = ('position', 'velocity', 'temperature', 'time', 'pending_heat', 'pending_dt',
         'next_thermal_time', 'remaining_dt')
BINDING = Binding(
    'fem_thermal_clock',
    STATE + ('dt', 'mechanical_dt', 'thermal_period', 'max_substeps', 'acceleration', 'fixed',
             'capacity', 'ambient', 'coefficient', 'thermal_fixed', 'insulated'),
    STATE + ('advanced_dt', 'substeps', 'updates', 'last_thermal_time', 'committed_heat', 'support_heat'),
)
