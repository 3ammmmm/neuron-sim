from neuron_sim.contact.narrowphase.narrowphase_sdf.static import STAGES, binding

BINDING = binding('ellipsoid_ellipsoid', writes_hit=True)
__all__ = ['BINDING', 'STAGES']
