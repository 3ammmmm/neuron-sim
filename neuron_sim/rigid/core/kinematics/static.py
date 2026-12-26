"""Cached model-only gathers for forward kinematics, shared with kernels."""

import numpy as np

from neuron_sim.runtime.tree import body_groups
from neuron_sim.types import Binding

BINDING = Binding(
    segment="kinematics",
    reads=("qpos", "mocap_pos", "mocap_quat"),
    writes=("xpos", "xquat", "xmat", "xipos", "ximat", "xanchor", "xaxis",
            "geom_xpos", "geom_xmat", "site_xpos", "site_xmat"),
)


def _indices(values):
    result = np.asarray(values, dtype=np.int32)
    result.flags.writeable = False
    return result


def tables(m):
    def build():
        levels = []
        for level in body_groups(m):
            groups = []
            for types, bodies in level.items():
                bodies = _indices(bodies[bodies != 0])
                if not bodies.size:
                    continue
                joints = tuple(_indices(m.body_jntadr[bodies] + offset) for offset in range(len(types)))
                qpos = tuple(
                    _indices(m.jnt_qposadr[ids, None] + np.arange(7 if kind == 0 else 4 if kind == 1 else 1))
                    for kind, ids in zip(types, joints, strict=True)
                )
                mocap = _indices(np.flatnonzero(m.body_mocapid[bodies] >= 0))
                groups.append((types, bodies, _indices(m.body_parentid[bodies]), joints, qpos,
                               mocap, _indices(m.body_mocapid[bodies[mocap]])))
            levels.append(tuple(groups))
        frames = {"bodyid": _indices(np.arange(m.nbody))}
        for name, count, sameframe in (
            ("body", m.nbody, m.body_sameframe),
            ("geom", m.ngeom, m.geom_sameframe),
            ("site", m.nsite, m.site_sameframe),
        ):
            if np.any((sameframe < 0) | (sameframe > 4)):
                raise NotImplementedError(f"kinematics: unsupported {name}_sameframe")
            ids = np.arange(1 if name == "body" else 0, count)
            frames[name] = tuple(_indices(ids[sameframe[ids] == kind]) for kind in range(5))
        return tuple(levels), frames

    return m.cache(("kinematics", "tables"), build)
