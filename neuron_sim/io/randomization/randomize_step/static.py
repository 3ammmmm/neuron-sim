"""Shared layout for a randomization step, independent of the Sim registry."""

from neuron_sim.types import Binding

STAGES = ()
MATERIAL = ('geom_friction', 'geom_solref', 'geom_solimp')
INERTIA = ('body_mass', 'body_ipos', 'body_inertia', 'reference_inertia')
SOURCE = ('seed', 'env_ids', 'episodes', 'channel', 'counts')
PARAMETERS = ('material_offset', 'mass_scale', 'shape_scale', 'com_offset')
HISTORY = ('history_valid', 'history_start', 'words', *PARAMETERS)
STATE = (*SOURCE, *HISTORY, *MATERIAL, *INERTIA)
BINDING = Binding('randomize_step', (*STATE, 'selected', 'apply'), (*STATE, 'applied', 'bad'))


def parameter_shapes(nslot, nbody):
    """One contiguous stream block in field order, each field in C order."""
    return ((nslot, 10), (nbody,), (nbody, 3), (nbody, 3))
