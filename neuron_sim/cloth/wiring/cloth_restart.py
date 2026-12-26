"""Save and restore portable checkpoints of the attached cloth step state.

``sim.tool('cloth_restart')`` returns the ``np.savez``-ready arrays of ``cloth_restart.save``.
``sim.tool('cloth_restart', saved=arrays, env_ids=..., src_ids=..., vertex_map=..., face_map=...,
seam_map=...)`` restores the selected environments with ``cloth_restart.restore`` and writes the cloth
state back for the next step; ``env_ids`` and ``src_ids`` are cloth ``env_id`` values (default: every
environment, matched by ``env_id``). A checkpoint holds the base cloth step state only: when
``Options`` declares further cloth fields the tool raises ``NotImplementedError``. Both run on every
device; on trn, where the step owns the cloth fields, the restored rows are stored on the device as
``step_cloth.reset_rows`` stores them.
"""

from neuron_sim.cloth.core import cloth_restart
from neuron_sim.cloth.core import cloth_step_state as state
from neuron_sim.cloth.wiring import _glue
from neuron_sim.runtime import attach

_FIELDS = state.STATE + state.SCRATCH


def run(sim, saved=None, env_ids=None, src_ids=None, vertex_map=None, face_map=None, seam_map=None):
    model, _ = _glue.cloth(sim)
    solver = sim.solver('cloth')
    extra = sorted(set(solver.fields) - set(_FIELDS))
    if extra:
        raise NotImplementedError(f'cloth_restart: a checkpoint holds the base cloth state, not {", ".join(extra)}')
    values = solver.read(*_FIELDS)
    current = model.data_class(len(values['env_id']), model.reference.dtype, **values)
    if saved is None:
        return cloth_restart.save(model, current)
    restored = cloth_restart.restore(model, current, saved, env_ids, src_ids, vertex_map=vertex_map,
                                     face_map=face_map, seam_map=seam_map)
    if sim._device == 'trn':
        rows = sim._env_ids(None)
        for name in _FIELDS:
            sim._store(attach.field(sim, 'cloth', name), rows, getattr(restored, name))
        return None
    attach.write_state(sim, **attach.qualified(sim, 'cloth', {name: getattr(restored, name) for name in _FIELDS}))
    return None
