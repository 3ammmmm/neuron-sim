"""Explicit conduction ports; reference coordinates and connectivity are static."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'fem_volume_conduction',
    ('current', 'temperature', 'capacity', 'conductivity', 'dt', 'active', 'fixed',
     'ambient', 'coefficient', 'insulated'),
    ('gradient', 'flux', 'conducted_heat', 'surface_heat', 'nodal_heat', 'fixed_heat', 'temperature'),
)
