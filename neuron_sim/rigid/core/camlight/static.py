"""Cached camera and light mode groups shared by the NumPy reference and kernel builds."""

import numpy as np

from neuron_sim.types import Binding, CamLightType

BINDING = Binding(
    segment="camlight",
    reads=("xpos", "xquat", "xmat", "subtree_com"),
    writes=("cam_xpos", "cam_xmat", "light_xpos", "light_xdir"),
)


def mode_groups(m, kind):
    """Return (mode, ids, bodyids, targetids) tuples, with absent targets fixed."""
    if kind not in ("cam", "light"):
        raise ValueError(f"Unknown camlight kind: {kind!r}")

    def build():
        modes = getattr(m, f"{kind}_mode").copy()
        targets = getattr(m, f"{kind}_targetbodyid")
        bodies = getattr(m, f"{kind}_bodyid")
        unknown = np.setdiff1d(modes, tuple(CamLightType))
        if unknown.size:
            raise NotImplementedError(f"camlight: {kind}_mode {unknown.tolist()}")
        targeted = (modes == CamLightType.TARGETBODY) | (modes == CamLightType.TARGETBODYCOM)
        modes[targeted & (targets < 0)] = CamLightType.FIXED
        groups = []
        for mode in CamLightType:
            ids = np.flatnonzero(modes == mode).astype(np.int32)
            if not ids.size:
                continue
            bodyids, targetids = bodies[ids], targets[ids]
            for values in (ids, bodyids, targetids):
                values.flags.writeable = False
            groups.append((mode, ids, bodyids, targetids))
        return tuple(groups)

    return m.cache(("camlight", kind), build)
