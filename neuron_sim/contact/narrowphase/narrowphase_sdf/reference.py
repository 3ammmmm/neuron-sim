# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_convex.c (MuJoCo 4.1.0).
# Changes: dispatch batched pairs.
"""Run only the seven ellipsoid/cylinder candidate writers present in the layout."""

import numpy as np

from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, families, make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.narrowphase.narrowphase_sdf.static import BINDING as BINDING
from neuron_sim.contact.narrowphase.narrowphase_capsule_ellipsoid import reference as narrowphase_capsule_ellipsoid
from neuron_sim.contact.narrowphase.narrowphase_ellipsoid_cylinder import reference as narrowphase_ellipsoid_cylinder
from neuron_sim.contact.narrowphase.narrowphase_ellipsoid_ellipsoid import reference as narrowphase_ellipsoid_ellipsoid
from neuron_sim.contact.narrowphase.narrowphase_sphere_cylinder import reference as narrowphase_sphere_cylinder
from neuron_sim.contact.narrowphase.narrowphase_sphere_ellipsoid import reference as narrowphase_sphere_ellipsoid
from neuron_sim.contact.narrowphase.capsule_cylinder_contacts import capsule_cylinder_contacts
from neuron_sim.contact.narrowphase.cylinder_cylinder_contacts import cylinder_cylinder_contacts
from neuron_sim.contact.narrowphase.native_cylinder_pair.reference import native_cylinder_pair
from neuron_sim.types import DisableBit, EnableBit


def _manifolds(m, d, name):
    model = m.cast(d.dtype)
    layout = make_contact_layout(model)
    family = next((group for group in layout.families if group.name == name), None)
    if family is None:
        return d
    opt = model.opt
    if name == 'capsule_cylinder':
        if opt.enableflags & EnableBit.SPECULATIVE:
            raise NotImplementedError('capsule_cylinder: speculative collision detection')
        query = capsule_cylinder_contacts
        options = dict(disableflags=opt.disableflags)
    else:
        query = cylinder_cylinder_contacts if opt.disableflags & DisableBit.NATIVECCD else native_cylinder_pair
        options = dict(multiccd=not opt.disableflags & DisableBit.MULTICCD)
    pairs = layout.pair_geom[family.pairs]
    width = (family.slots.stop - family.slots.start) // len(pairs)
    params = make_contact_params(model)
    distance, position, frame = d.cand_dist.copy(), d.cand_pos.copy(), d.cand_frame.copy()
    distance[:, family.slots] = np.maximum(params.includemargin[family.slots], CONTACT_INACTIVE_DIST)
    position[:, family.slots] = 0
    frame[:, family.slots] = 0
    for offset, (first, second) in enumerate(pairs):
        start = family.slots.start + offset * width
        valid, dist, pos, axes = query(
            d.geom_xpos[:, first], d.geom_xmat[:, first], model.geom_size[first],
            d.geom_xpos[:, second], d.geom_xmat[:, second], model.geom_size[second],
            margin=params.margin[start] + params.gap[start], ccd_iterations=opt.ccd_iterations,
            ccd_tolerance=opt.ccd_tolerance, **options)
        env, local = np.nonzero(valid)
        distance[env, start + local] = dist[env, local]
        position[env, start + local] = pos[env, local]
        frame[env, start + local] = axes[env, local]
    return d.replace(cand_dist=distance, cand_pos=position, cand_frame=frame)


def capsule_cylinder(m, d):
    return _manifolds(m, d, 'capsule_cylinder')


def cylinder_cylinder(m, d):
    return _manifolds(m, d, 'cylinder_cylinder')


_WRITERS = {
    'capsule_cylinder': capsule_cylinder,
    'capsule_ellipsoid': narrowphase_capsule_ellipsoid.run,
    'cylinder_cylinder': cylinder_cylinder,
    'ellipsoid_cylinder': narrowphase_ellipsoid_cylinder.candidates,
    'ellipsoid_ellipsoid': narrowphase_ellipsoid_ellipsoid.candidates,
    'sphere_cylinder': narrowphase_sphere_cylinder.run,
    'sphere_ellipsoid': narrowphase_sphere_ellipsoid.candidates,
}


def run(m, d):
    for family in families(m):
        if family in _WRITERS:
            d = _WRITERS[family](m, d)
    return d
