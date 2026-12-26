"""Reads of simulation fields as the step stores them, for the solver tools that hand frames to solver code.

``sim.read`` reports ``contact_geom`` on the MJCF (source) geoms of a model with decomposed meshes. The
solver code matches contacts against the contact layout of the model, which is keyed by the model (piece)
geom ids, so the tools read ``contact_geom`` here in those ids.
"""


def read(sim, *names):
    """Return ``sim.read(*names)`` with ``contact_geom`` in the model (piece) geom ids.

    The names are checked as ``sim.read`` checks them. On a model without decomposed meshes the result is
    that of ``sim.read``.
    """
    return sim._read(*names)
