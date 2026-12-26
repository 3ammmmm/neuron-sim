"""Reference-area heat ports. The paired node triples are model topology."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'fem_cloth_heat',
    ('fem_position', 'fem_temperature', 'fem_weights',
     'cloth_position', 'cloth_temperature', 'cloth_weights',
     'fem_capacity', 'cloth_capacity', 'dt', 'active', 'reference_area',
     'fem_reference_area', 'cloth_reference_area', 'resistance', 'fem_fixed', 'cloth_fixed'),
    tuple(f'{side}_{field}' for side in ('fem', 'cloth')
          for field in ('area', 'point_temperature', 'point_heat', 'node_heat', 'temperature', 'fixed_heat'))
    + ('valid', 'area', 'power'),
)
