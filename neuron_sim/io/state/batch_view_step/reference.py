"""Coherent host snapshots and Cartesian batch views, without advancing Sim."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.io.state.batch_view_step.static import BINDING, BODY_FIELDS, CONTACT_FIELDS, STATE_AXES
from neuron_sim.io.state.batch_state_view import batch_state_view
from neuron_sim.io.state.joint_ragged_view.reference import joint_ragged_view
from neuron_sim.types import Data, Model, make_data_class

_State = make_data_class(BINDING.reads)
_IDS = ('contact_geom', 'contact_cand')


def _indices(values, size):
    if values is None:
        return np.arange(size)
    ids = np.asarray(values)
    if ids.ndim != 1 or (ids.dtype.kind not in 'iu' and (ids.size or isinstance(values, np.ndarray))):
        raise ValueError('expected a vector of integer IDs')
    if not isinstance(values, np.ndarray) and any(isinstance(item, (bool, np.bool_)) for item in values):
        raise ValueError('boolean ID')
    if np.any(ids < 0) or np.any(ids >= size):
        raise IndexError('ID outside logical axis')
    return ids.astype(np.intp)


@dataclass(frozen=True)
class StateSnapshot:
    """One visible version per logical row. Frame -1 means no readable state."""

    model: Model
    data: Data
    generation: np.ndarray
    frame: np.ndarray
    ready: np.ndarray
    committed: np.ndarray

    def read(self, *, env_ids=None, joint_ids=None, body_ids=None, slot_ids=None):
        """Return independent arrays; None selects all, [] selects none.

        cvel is raw MuJoCo spatial velocity. Joint addresses index the original
        qpos/qvel. Inactive contacts and unavailable rows have zero payloads
        and -1 integer IDs/addresses, never values from a previous slot.
        contact_geom names MJCF geoms, as sim.read does, also on a model with
        decomposed meshes.
        """
        data = self.data
        rows = _indices(env_ids, data.nenv)
        joints = _indices(joint_ids, self.model.njnt)
        bodies = _indices(body_ids, self.model.nbody)
        slots = _indices(slot_ids, data.contact_cand.shape[1])
        ready = self.ready[rows]
        view = dict(env_ids=rows, joint_ids=joints, body_ids=bodies, slot_ids=slots,
                    generation=self.generation[rows], frame=self.frame[rows], ready=ready,
                    committed=self.committed[rows], time=data.time[rows])
        pairs = joint_ragged_view(self.model, data, np.repeat(rows, joints.size), np.tile(joints, rows.size))
        for name in ('qpos', 'qvel'):
            values = getattr(pairs, name)
            shape = (rows.size, joints.size, values.shape[1])
            valid = getattr(pairs, name + '_valid').reshape(shape) & ready[:, None, None]
            view[name] = values.reshape(shape)
            view[name + '_valid'] = valid
            view[name + '_adr'] = np.where(valid, getattr(pairs, name + '_adr').reshape(shape), -1)

        view['body_valid'] = np.broadcast_to(ready[:, None], (rows.size, bodies.size)).copy()
        for name in BODY_FIELDS:
            view[name] = getattr(data, name)[np.ix_(rows, bodies)]
        for name in CONTACT_FIELDS:
            view[name] = getattr(data, name)[np.ix_(rows, slots)]
        geom = view['contact_geom']
        valid = (ready[:, None] & (view['contact_cand'] >= 0)
                 & ((geom >= 0) & (geom < self.model.ngeom)).all(axis=-1)
                 & (view['contact_dist'] < view['contact_includemargin']))
        view['contact_valid'] = valid
        for name in CONTACT_FIELDS:
            view[name][~valid] = -1 if name in _IDS else 0
        if 'geom_source' in self.model.arrays:
            # Decomposed meshes: the step stores piece ids; contacts are reported on the MJCF (source) geoms.
            from neuron_sim.contact.wiring.nonconvex_mesh import source_geoms

            view['contact_geom'] = source_geoms(self.model, view['contact_geom'])
        return view


def _tag(values, nenv):
    tag = np.asarray(values)
    if tag.shape != (nenv,) or tag.dtype.kind != 'i':
        raise ValueError('expected signed integer version per logical environment')
    return tag.astype(np.int64)


def batch_view_step(model, data, *, nenv, frame, ready, generation=None, field_versions=None,
                    previous=None) -> StateSnapshot:
    """Publish from stable Data, excluding padding. No in-place updates.

    Supply logical-row vectors. For independently refreshed fields supply a
    complete name -> (generation, frame) map; otherwise Data is declared to
    be one frame. Mixed or incomplete rows hold their previous publication.
    A newer generation clears the old row even before its first ready frame.
    """
    fields = batch_state_view(data, *BINDING.reads, nenv=nenv)
    if fields['contact_cand'].ndim != 2 or data.dtype not in (np.float32, np.float64):
        raise ValueError('invalid contact axis or state precision')
    sizes = dict(env=nenv, nq=model.nq, nv=model.nv, body=model.nbody, slot=fields['contact_cand'].shape[1])
    for name, value in fields.items():
        shape = tuple(sizes.get(axis, axis) for axis in STATE_AXES[name])
        if value.shape != shape or not (value.dtype.kind == 'i' if name in _IDS else value.dtype == data.dtype):
            raise ValueError(f'invalid {name} layout')
    frame = _tag(frame, nenv)
    generation = np.zeros_like(frame) if generation is None else _tag(generation, nenv)
    ready = np.asarray(ready)
    if ready.shape != (nenv,) or ready.dtype != bool or np.any(generation < 0):
        raise ValueError('expected boolean readiness and nonnegative generation per environment')
    commit = ready & (frame >= 0)
    if field_versions is not None:
        if field_versions.keys() != fields.keys():
            raise ValueError('one version required for every state field')
        for epoch, number in field_versions.values():
            commit &= (_tag(epoch, nenv) == generation) & (_tag(number, nenv) == frame)
    if previous is not None:
        if previous.model is not model or previous.data.nenv != nenv:
            raise ValueError('snapshot model or environment identity changed')
        reset = generation > previous.generation
        commit &= reset | ((generation == previous.generation) & (frame > previous.frame))
        hold = ~reset & ~commit
        generation[hold] = previous.generation[hold]
        frame[hold] = previous.frame[hold]
        for name, value in fields.items():
            old = getattr(previous.data, name)
            if old.shape != value.shape or old.dtype != value.dtype:
                raise ValueError(f'{name} changed layout between publications')
            value[hold] = old[hold]
    else:
        reset = np.ones(nenv, dtype=bool)
    frame[reset & ~commit] = -1
    visible = frame >= 0
    for name, value in fields.items():
        value[~visible] = -1 if name in _IDS else 0
    for array in (*fields.values(), generation, frame, visible, commit):
        array.flags.writeable = False
    return StateSnapshot(model, _State(nenv, data.dtype, **fields), generation, frame, visible, commit)
