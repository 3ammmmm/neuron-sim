"""Tensor ports for a coupled tetrahedral creep and convection step."""

from neuron_sim.types import Binding

STAGES = ()
BINDING = Binding(
    'fem_thermal_creep',
    reads=('reference', 'tets', 'current', 'creep_strain', 'temperature', 'capacity', 'material_id',
           'thresholds', 'parameters', 'fraction', 'faces', 'ambient', 'coefficient', 'dt', 'substeps',
           'valid', 'fixed', 'insulated'),
    writes=('element_temperature', 'band', 'creep_strain', 'elastic_strain', 'stress', 'dissipation',
            'element_force', 'nodal_force', 'element_heat', 'creep_heat', 'area', 'face_heat',
            'surface_heat', 'nodal_heat', 'environment_heat', 'support_heat', 'temperature'),
)
