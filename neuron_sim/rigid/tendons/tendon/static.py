# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/smooth.py (MuJoCo 4.1.0).
# Changes: JAX -> NumPy, explicit environment axis, static loops.
"""Read-only cached paths for fixed and spatial tendons."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.primitives.support.static import body_dof_mask
from neuron_sim.types import Binding, TendonType, WrapType

STAGES = ('mj_kinematics', 'mj_comPos')
MECHANICS_WRITES = ("ten_length", "ten_J")
PATH_WRITES = ("ten_wrapadr", "ten_wrapnum", "wrap_obj", "wrap_xpos")
KERNEL_WRITES = MECHANICS_WRITES + PATH_WRITES

BINDING = Binding(segment="tendon",
                  reads=("qpos", "site_xpos", "geom_xpos", "geom_xmat", "xaxis", "subtree_com", "cdof"),
                  writes=KERNEL_WRITES)


def path_slots(m):
    """Model wrap offsets for sites, pulleys and the first geometry of each run."""
    def build():
        kind = m.wrap_type
        prev = np.roll(kind, 1)
        following = np.roll(kind, -1)
        prev[m.tendon_adr] = WrapType.NONE
        following[m.tendon_adr + m.tendon_num - 1] = WrapType.NONE
        breaks = (WrapType.NONE, WrapType.PULLEY)
        connected = ~np.isin(prev, breaks) | ~np.isin(following, breaks)
        first_geom = np.isin(kind, (WrapType.SPHERE, WrapType.CYLINDER)) & (prev == WrapType.SITE)
        masks = ((kind == WrapType.SITE) & connected, (kind == WrapType.PULLEY) & (following != WrapType.NONE),
                 first_geom & (following == WrapType.SITE), first_geom & (following != WrapType.SITE),
                 kind == WrapType.SPOOL)
        slots = tuple(np.flatnonzero(mask).astype(np.int32) for mask in masks)
        for table in slots:
            table.flags.writeable = False
        return slots

    return m.cache(("tendon", "path_slots"), build)


def indices(m):
    """Return (tendon, qpos, dof, coef) and (tendon, site0, site1, divisor)."""
    def build():
        fixed_tendon, fixed_wrap = [], []
        site_tendon, site_wrap, divisors = [], [], []
        for tendon, (adr, num) in enumerate(zip(m.tendon_adr, m.tendon_num, strict=True)):
            if m.tendon_type[tendon] == TendonType.FIXED:
                fixed_tendon.extend([tendon] * num)
                fixed_wrap.extend(range(adr, adr + num))
                continue
            divisor = m.dtype.type(1)
            for wrap in range(adr, adr + num - 1):
                if m.wrap_type[wrap] == WrapType.PULLEY:
                    divisor = m.wrap_prm[wrap]
                elif m.wrap_type[wrap] == m.wrap_type[wrap + 1] == WrapType.SITE:
                    site_tendon.append(tendon)
                    site_wrap.append(wrap)
                    divisors.append(divisor)

        fixed_wrap = np.asarray(fixed_wrap, dtype=np.int32)
        site_wrap = np.asarray(site_wrap, dtype=np.int32)
        joints = m.wrap_objid[fixed_wrap]
        fixed = (np.asarray(fixed_tendon, dtype=np.int32), m.jnt_qposadr[joints],
                 m.jnt_dofadr[joints], m.wrap_prm[fixed_wrap])
        site = (np.asarray(site_tendon, dtype=np.int32), m.wrap_objid[site_wrap],
                m.wrap_objid[site_wrap + 1], np.asarray(divisors, dtype=m.dtype))
        for table in fixed + site:
            table.flags.writeable = False
        return fixed, site

    return m.cache(("tendon", "indices"), build)


def geom_indices(m):
    """Read-only single-geometry paths and exclusive straight-segment DoF masks."""
    def build():
        indices(m)
        tendons, wraps, divisors = [], [], []
        for tendon, (adr, num) in enumerate(zip(m.tendon_adr, m.tendon_num, strict=True)):
            divisor = m.dtype.type(1)
            for wrap in range(adr, adr + num):
                if m.wrap_type[wrap] == WrapType.PULLEY:
                    divisor = m.wrap_prm[wrap]
                elif (m.wrap_type[wrap] in (WrapType.SPHERE, WrapType.CYLINDER)
                      and m.wrap_type[wrap - 1] == m.wrap_type[wrap + 1] == WrapType.SITE):
                    tendons.append(tendon)
                    wraps.append(wrap)
                    divisors.append(divisor)
        wraps = np.asarray(wraps, dtype=np.int32)
        site0, site1 = m.wrap_objid[wraps - 1], m.wrap_objid[wraps + 1]
        geom = m.wrap_objid[wraps]
        side = np.rint(m.wrap_prm[wraps]).astype(np.int32)
        body0, body1, bodygeom = m.site_bodyid[site0], m.site_bodyid[site1], m.geom_bodyid[geom]
        mask = body_dof_mask(m)
        result = (np.asarray(tendons, dtype=np.int32), site0, site1, geom, side,
                  m.wrap_type[wraps] == WrapType.SPHERE, np.asarray(divisors, dtype=m.dtype),
                  mask[body0] ^ mask[body1], mask[body0] ^ mask[bodygeom], mask[bodygeom] ^ mask[body1])
        for table in result:
            table.flags.writeable = False
        return result

    return m.cache(("tendon", "geom_indices"), build)


@dataclass(frozen=True)
class ChainGraph:
    elem: np.ndarray
    orient: np.ndarray
    radius: np.ndarray
    circle: np.ndarray
    node_circle: np.ndarray
    forward: np.ndarray
    contains_tiebreak: np.ndarray


def _chain_graph(radius, start_radius=0, start_orient=0):
    count = radius.size
    circle = np.arange(count, dtype=np.int32)
    elem = np.r_[0, np.repeat(circle + 1, 2), count + 1]
    orient = np.r_[0, np.tile([1, -1], count), 0].astype(radius.dtype)
    orient[0] = start_orient
    radii = np.pad(radius, (1, 1))[elem]
    radii[0] = start_radius
    tables = (elem, orient, radii, circle, np.clip(elem - 1, 0, count - 1),
              elem[:, None] < elem, (radius[:, None] < radius) | (circle[:, None] > circle))
    for table in tables:
        table.flags.writeable = False
    return ChainGraph(*tables)


def _tendon_label(m, index):
    """``tendon <index>``, with its name when the model holds one."""
    names, addresses = getattr(m, "names", None), getattr(m, "name_tendonadr", None)
    if names is None or addresses is None:
        return f"tendon {index}"
    name = bytes(names[int(addresses[index]):]).split(b"\0", 1)[0].decode()
    return f"tendon {index} ({name!r})" if name else f"tendon {index}"


def _paths(m, spools):
    """Site-bounded cylinder runs and their oriented tangent-graph nodes."""
    def build():
        chains = []
        for tendon, (adr, num) in enumerate(zip(m.tendon_adr, m.tendon_num, strict=True)):
            divisor = m.dtype.type(1)
            start = adr
            for wrap in range(adr, adr + num):
                kind = m.wrap_type[wrap]
                if kind == WrapType.PULLEY:
                    divisor = m.wrap_prm[wrap]
                if kind not in (WrapType.SPHERE, WrapType.CYLINDER, WrapType.SPOOL):
                    count = wrap - start
                    spool = count > 0 and m.wrap_type[start] == WrapType.SPOOL
                    if spool == spools and count >= (1 if spool else 2):
                        idlers = start + int(spool)
                        if not np.all(m.wrap_type[idlers:wrap] == WrapType.CYLINDER):
                            raise NotImplementedError(
                                f"tendon: chain with non-cylinder geometry in {_tendon_label(m, tendon)}; every "
                                "geom in a run of two or more wrap geoms (or after a spool) must be a cylinder")
                        geom = m.wrap_objid[start:wrap]
                        side = np.rint(m.wrap_prm[idlers:wrap]).astype(np.int32)
                        sites = m.wrap_objid[[start - 1, wrap]]
                        bodies = np.r_[m.site_bodyid[sites[:1]], m.geom_bodyid[geom], m.site_bodyid[sites[1:]]]
                        mask = body_dof_mask(m)[bodies]
                        for table in (side, sites, bodies, mask):
                            table.flags.writeable = False
                        path = (tendon, divisor, sites, geom, side, bodies, mask)
                        radius = m.geom_size[geom, 0]
                        if spool:
                            body = bodies[1]
                            joint = m.body_jntadr[body] + m.body_jntnum[body] - 1
                            graphs = tuple(_chain_graph(radius[1:], radius[0], orient) for orient in (1, -1))
                            paid = _chain_graph(radius[1:])
                            chains.append((*path, joint, m.jnt_qposadr[joint], m.wrap_prm[start], graphs, paid))
                        else:
                            chains.append((*path, _chain_graph(radius)))
                    start = wrap + 1
        return tuple(chains)

    return m.cache(("tendon", "spool_indices" if spools else "chain_indices"), build)


def chain_indices(m):
    return _paths(m, False)


def spool_indices(m):
    return _paths(m, True)


def check_supported(m):
    """Refuse, when the model is loaded, wrap paths the tendon step cannot build.

    A run of two or more wrap geoms between two sites must use only cylinders; spheres there raise
    NotImplementedError. The same holds for the idlers that follow a spool.
    """
    chain_indices(m)
    spool_indices(m)


def site_dof_mask(m):
    """Read-only (npair, nv) exclusive endpoint ancestry, as C skipcommon=1."""
    def build():
        _, site0, site1, _ = indices(m)[1]
        mask = body_dof_mask(m)
        exclusive = mask[m.site_bodyid[site0]] ^ mask[m.site_bodyid[site1]]
        exclusive.flags.writeable = False
        return exclusive

    return m.cache(("tendon", "site_dof_mask"), build)
