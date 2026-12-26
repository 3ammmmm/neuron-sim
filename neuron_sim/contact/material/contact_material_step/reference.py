"""Read assembled contacts and compute current-frame normal speed targets."""

import numpy as np

from neuron_sim.contact.material.contact_material_step.static import BINDING as BINDING
from neuron_sim.contact.material.contact_material_step.static import PARAMS, candidate_pairs
from neuron_sim.contact.material.restitution_mix.reference import restitution_mix
from neuron_sim.contact.material.restitution_target.reference import restitution_target
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.types import Data, Model


def run(m: Model, d: Data, *, geom_material, restitution_rule, pair_override=None, enabled=True):
    """Return slot-aligned constraint inputs without modifying Data.

    geom_material and optional pair_override contain (restitution, minimum
    closing speed) per geom and per explicit Model pair, optionally batched.
    The static rule applies to equal priorities. enabled broadcasts to (E,S)
    and gates only the extra separating speed, not the underlying contact.
    cvel and subtree_com must describe the same frame as contact_assemble.
    """
    def table(values, count):
        values = np.asarray(values, dtype=d.dtype)
        if values.shape not in ((count, 2), (d.nenv, count, 2)):
            raise ValueError(f'expected material table (..., {count}, 2)')
        if not np.isfinite(values).all() or np.any(values < 0) or np.any(values[..., 0] > 1):
            raise ValueError('expected restitution in [0,1] and nonnegative finite threshold')
        return np.broadcast_to(values, (d.nenv, count, 2))

    active = (d.contact_cand >= 0) & (d.contact_dist < d.contact_includemargin)
    env, slot = np.nonzero(active)
    cand = d.contact_cand[env, slot]
    geom = d.contact_geom[env, slot]
    layout = make_contact_layout(m)
    pairs = candidate_pairs(m)[cand]
    expected = layout.pair_geom[pairs]
    if not np.all(np.all(geom == expected, axis=1) | np.all(geom == expected[:, ::-1], axis=1)):
        raise ValueError('contact_geom does not match contact_cand')
    explicit_id = layout.pair_id[pairs]
    pair_id = np.full(active.shape, -1, np.int32)
    pair_id[env, slot] = explicit_id

    first, second = geom.T
    materials = table(geom_material, m.ngeom)
    left, right = materials[env, first], materials[env, second]
    higher = m.geom_priority[first] > m.geom_priority[second]
    equal = m.geom_priority[first] == m.geom_priority[second]
    mixed = np.where(higher[:, None], left, right)
    coefficient = restitution_mix(left[:, 0], right[:, 0], equal, restitution_rule)
    mixed[equal, 0] = coefficient[equal]
    mixed[equal, 1] = np.maximum(left[equal, 1], right[equal, 1])
    if pair_override is not None:
        override = table(pair_override, m.npair)
        explicit = explicit_id >= 0
        mixed[explicit] = override[env[explicit], explicit_id[explicit]]

    body = m.geom_bodyid[geom]
    velocity = d.cvel[env[:, None], body]
    offset = d.contact_pos[env, slot, None] - d.subtree_com[env[:, None], m.body_rootid[body]]
    point = velocity[..., 3:] + np.cross(velocity[..., :3], offset)
    normal_velocity = np.zeros(active.shape, d.dtype)
    normal_velocity[env, slot] = np.sum((point[:, 1] - point[:, 0]) * d.contact_frame[env, slot, 0], axis=-1)
    restitution = np.zeros_like(normal_velocity)
    threshold = np.zeros_like(normal_velocity)
    restitution[env, slot], threshold[env, slot] = mixed.T
    target = restitution_target(normal_velocity, restitution, active & (normal_velocity < -threshold), enabled)
    result = dict(contact_cand=np.where(active, d.contact_cand, -1),
                  contact_geom=np.where(active[..., None], d.contact_geom, -1), pair_id=pair_id, active=active)
    for name in PARAMS:
        value = getattr(d, name)
        result[name] = np.where(active if value.ndim == 2 else active[..., None], value, 0)
    return dict(**result, restitution=restitution, threshold=threshold, normal_velocity=normal_velocity,
                restitution_target=target)
