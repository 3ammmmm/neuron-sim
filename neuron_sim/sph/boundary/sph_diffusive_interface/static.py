"""Shared field order for a supplied SPH neighborhood."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'sph_diffusive_interface',
    ('pos', 'vel', 'mass', 'density', 'material', 'temperature', 'concentration',
     'smoothing_length', 'diffusivity', 'tension', 'temperature_slope', 'concentration_slope',
     'dt', 'valid', 'pair', 'pair_valid', 'gradient_threshold'),
    ('concentration', 'inventory', 'pair_exchange', 'exchange', 'gradient', 'interface', 'normal',
     'curvature', 'surface_tension', 'traction', 'pair_force', 'force', 'impulse', 'vel'),
)
