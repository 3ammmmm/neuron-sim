"""Tool glue of ``scene_sph_wall_samples``: ``sim.tool('scene_sph_wall_samples', nmaterial=..., ...)``.

Loads and validates the wall sample columns of a scene for the rigid bodies of the simulation
(``nbody`` of its model) in the simulation's precision, and returns the ``SphWallSamples``
tables. Nothing is written: the samples are in body coordinates, and they become SPH boundary
inputs when the caller places them in world space and writes ``boundary_pos``,
``boundary_mass``, ``boundary_valid`` and ``wall_id`` with ``sim.solver('sph').write``.
"""

from neuron_sim.sph.core.scene_sph_wall_samples import load_sph_wall_samples

__all__ = ['entry']


def entry(sim, nbody, nmaterial, body_id, boundary_id, boundary_local, boundary_normal, boundary_area,
          material_id, boundary_valid):
    """Return ``load_sph_wall_samples`` of the given columns for the bodies of ``sim``."""
    return load_sph_wall_samples(
        nbody, nmaterial, body_id=body_id, boundary_id=boundary_id, boundary_local=boundary_local,
        boundary_normal=boundary_normal, boundary_area=boundary_area, material_id=material_id,
        boundary_valid=boundary_valid, dtype=sim._data.dtype)
