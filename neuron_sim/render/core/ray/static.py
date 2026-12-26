# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/ray.py (MuJoCo 4.1.0).
# Changes: cached type/resource groups and C visibility.
"""Model-only ray selection, shared by reference and future kernel builds."""

import numpy as np

from neuron_sim.runtime.layout_render import RayOptions, ray_geom_mask
from neuron_sim.types import Binding, GeomType

BINDING = Binding(
    segment="ray",
    reads=("geom_xpos", "geom_xmat", "ray_pnt", "ray_vec"),
    writes=("ray_dist", "ray_geomid"),
)


def _name(m, kind, index):
    start = int(getattr(m, f"name_{kind}adr")[index])
    return bytes(m.names[start:]).split(b"\0", 1)[0].decode() or f"{kind}[{index}]"


def groups(m, options=None):
    """Return cached (type, read-only geom IDs, resource ID) tuples.

    Calling this at build time rejects unsupported geometry even if filtered.
    Meshes and heightfields sharing data are intersected in one batch.
    """
    if options is None:
        options = RayOptions()

    def build():
        if m.nflex:
            names = ", ".join(_name(m, "flex", index) for index in range(m.nflex))
            raise NotImplementedError(f"ray: flex {names}")
        unsupported = np.flatnonzero(~np.isin(m.geom_type, tuple(range(8))))
        if unsupported.size:
            names = ", ".join(_name(m, "geom", int(index)) for index in unsupported)
            raise NotImplementedError(f"ray: unsupported geom type (SDF): {names}")
        keep = ray_geom_mask(m, options)
        material = np.flatnonzero(m.geom_matid >= 0)
        keep[material] &= m.mat_rgba[m.geom_matid[material], 3] != 0
        result = []
        for geom_type in GeomType:
            ids = np.flatnonzero(keep & (m.geom_type == geom_type)).astype(np.int32)
            if not ids.size:
                continue
            resources = np.unique(m.geom_dataid[ids]) if geom_type in (GeomType.MESH, GeomType.HFIELD) else (-1,)
            for resource in resources:
                selected = ids[m.geom_dataid[ids] == resource] if resource >= 0 else ids
                selected.setflags(write=False)
                result.append((geom_type, selected, int(resource)))
        return tuple(result)

    return m.cache(("ray.groups", options), build)
