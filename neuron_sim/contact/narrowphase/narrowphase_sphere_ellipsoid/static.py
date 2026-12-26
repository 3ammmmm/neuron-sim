from neuron_sim.contact.narrowphase.narrowphase_sdf.static import STAGES, binding

BINDING = binding('sphere_ellipsoid', writes_hit=True)
__all__ = ['BINDING', 'STAGES']
