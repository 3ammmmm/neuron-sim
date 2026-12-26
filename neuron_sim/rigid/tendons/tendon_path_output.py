# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_core_smooth.c (MuJoCo 4.1.0).
# Changes: batched tendon path writeback.
"""Stage at most two records per model wrap, then compact each environment's path."""

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.primitives.support import reference as _support
from neuron_sim.rigid.tendons.tendon_chain import reference as _tendon_chain
from neuron_sim.rigid.tendons.tendon_spool import reference as _tendon_spool

OPERATOR = Operator(
    name="tendon_path_output",
    summary="Stage tendon wrap path records per model wrap and compact them per environment.",
    reference=("PathOutput", "chain_segment"),
    kernel=(),
    static=(),
    host=(),
    device_entry=None,
    status="chip",
    internal=True,
)


class PathOutput:
    def __init__(self, m, d, sites, pulleys):
        self.obj = np.zeros((d.nenv, m.nwrap, 2), dtype=np.int32)
        self.pos = np.zeros((*self.obj.shape, 3), dtype=d.dtype)
        self.valid = np.zeros(self.obj.shape, dtype=bool)
        self.obj[:, sites, 0] = -1
        self.pos[:, sites, 0] = d.site_xpos[:, m.wrap_objid[sites]]
        self.obj[:, pulleys, 0] = -2
        self.valid[:, sites, 0] = self.valid[:, pulleys, 0] = True

    def contacts(self, slots, geom, active, entry, exit_point):
        self.obj[:, slots] = geom[..., None]
        self.pos[:, slots, 0] = entry
        self.pos[:, slots, 1] = exit_point
        self.valid[:, slots] = active[..., None]

    def fields(self, m):
        nenv, nwrap, _ = self.obj.shape
        valid = self.valid.reshape(nenv, 2*nwrap)
        prefix = np.pad(np.cumsum(valid, axis=1, dtype=np.int32), ((0, 0), (1, 0)))
        adr = prefix[:, 2*m.tendon_adr]
        num = prefix[:, 2*(m.tendon_adr + m.tendon_num)] - adr
        env, slot = np.nonzero(valid)
        target = env, prefix[env, slot]
        obj = np.zeros_like(valid, dtype=np.int32)
        pos = np.zeros((*valid.shape, 3), dtype=self.pos.dtype)
        obj[target] = self.obj.reshape(valid.shape)[env, slot]
        pos[target] = self.pos.reshape(pos.shape)[env, slot]
        return dict(ten_wrapadr=adr, ten_wrapnum=num, wrap_obj=obj.reshape(self.obj.shape),
                    wrap_xpos=pos.reshape(nenv, nwrap, 6))


def chain_segment(m, d, output, slot, sites, geom, side, bodies, mask, *routing):
    """Use the same unrolled tangent points for writeback, length and moment."""
    origin, frame = d.geom_xpos[:, geom[:1]], d.geom_xmat[:, geom[0]]
    world = np.concatenate((d.site_xpos[:, sites[:1]], d.geom_xpos[:, geom], d.site_xpos[:, sites[1:]]), axis=1)
    points = np.einsum('eki,eij->ekj', world - origin, frame)
    guides = np.einsum('eki,eij->ekj', d.site_xpos[:, side] - origin, frame)
    if len(routing) == 1:
        path = _tendon_chain._wrap_chain(points[..., :2], guides[..., :2], routing[0])
    else:
        joint, qadr, initial, graphs, paid_graph = routing
        prediction = initial + (d.qpos[:, qadr] - m.qpos0[qadr])
        prediction = np.where(np.sum(frame[:, :, 2] * d.xaxis[:, joint], axis=-1) < 0, prediction, -prediction)
        path = _tendon_spool._planar(points[..., :2], guides[..., :2], m.geom_size[geom[0], 0],
                                     prediction, graphs, paid_graph)
    seq, start, end, direction, arc = path
    arc = np.pad(arc, ((0, 0), (1, 0)))
    straight = _tendon_chain._norm(end - start)
    planar = np.sum(straight + arc, axis=1, keepdims=True)
    height = points[:, -1:, 2] - points[:, :1, 2]
    slope = np.where(planar > 1e-15, height / np.where(planar > 1e-15, planar, 1), 0)
    arrival = np.cumsum(arc + straight, axis=1)
    departure = np.pad(arrival[:, :-1], ((0, 0), (1, 0))) + arc
    env = np.arange(d.nenv)[:, None]

    def endpoint(xy, cumulative, index):
        local = np.concatenate((xy, (points[:, :1, 2] + slope * cumulative)[..., None]), axis=-1)
        point = np.einsum('ekj,eij->eki', local, frame) + origin
        point = np.where(((index == 0) | (index == bodies.size - 1))[..., None], world[env, index], point)
        ordered = np.zeros_like(world)
        ordered[env, index] = point
        jac, _ = _support.jac(m, d, ordered, bodies)
        return point, jac[env, index]

    prev, nxt = seq[:, :-1], seq[:, 1:]
    first, jac0 = endpoint(start, departure, prev)
    last, jac1 = endpoint(end, arrival, nxt)
    inner = seq[:, 1:-1]
    output.contacts(slice(slot, slot + geom.size), geom[np.clip(inner - 1, 0, geom.size - 1)],
                    (inner > 0) & (inner <= geom.size), last[:, :-1], first[:, 1:])
    delta = last - first
    distance = _tendon_chain._norm(delta)
    tiny = distance < 1e-15
    stretch = np.hypot(1, slope)
    tangent = np.concatenate((direction, np.broadcast_to(slope, distance.shape)[..., None]), axis=-1)
    tangent = np.einsum('ekj,eij->eki', tangent, frame) / stretch[..., None]
    vec = np.where(tiny[..., None], tangent, delta / np.where(tiny, 1, distance)[..., None])
    moment = np.where(mask[prev] ^ mask[nxt], np.einsum('ekvi,eki->ekv', jac1 - jac0, vec), 0)
    return np.sum(distance + arc * stretch, axis=1), np.sum(moment, axis=1)
