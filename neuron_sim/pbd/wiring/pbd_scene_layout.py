"""Builds static PBD constraint tables from surface and solid meshes for a simulation's user."""


def run(position, inv_mass, **keywords):
    """Return ``pbd_scene_layout(position, inv_mass, **keywords)``: the constraint tables of a mesh.

    The tables are the distance, area, dihedral and volume rows. ``position`` and ``inv_mass`` are
    required; the other keywords are those of ``pbd_scene_layout`` (``triangles``, ``tetrahedra``,
    ``families``, regions and materials). The tables give the ``Plan`` topology and the family inputs
    of ``ns.pbd.Options``.
    """
    from neuron_sim.pbd.core.pbd_scene_layout import pbd_scene_layout

    return pbd_scene_layout(position, inv_mass, **keywords)
