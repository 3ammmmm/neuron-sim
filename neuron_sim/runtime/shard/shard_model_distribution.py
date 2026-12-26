"""Host descriptors for broadcasting a loaded model and gathering committed overrides."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import prod
from types import MappingProxyType

import numpy as np

from neuron_sim.io.randomization.randomize_step.static import BINDING, INERTIA, MATERIAL, PARAMETERS, parameter_shapes
from neuron_sim.ops.operator import Operator
from neuron_sim.types import Model

OPERATOR = Operator(
    name="shard_model_distribution",
    summary="Describe per-shard views of one shared model with committed randomization overrides.",
    reference=(),
    kernel=(),
    static=(),
    host=("ModelShard", "shard_model_distribution"),
    device_entry=None,
    status="reference",
    internal=False,
)

_FIELDS = (*BINDING.writes, 'model_version', 'model_valid')


@dataclass(frozen=True)
class ModelShard:
    """Local slot i owns global_rows[i] and stable identity env_ids[i]."""

    shared: Model
    global_rows: np.ndarray
    env_ids: np.ndarray
    parameters: Mapping[str, np.ndarray]


def _indices(values, limit):
    array = np.asarray(values)
    if array.ndim != 1 or (array.dtype.kind not in 'iu' and (array.size or isinstance(values, np.ndarray))):
        raise ValueError('expected integer vector')
    if not isinstance(values, np.ndarray) and any(isinstance(item, (bool, np.bool_)) for item in values):
        raise ValueError('boolean index')
    if np.any(array < 0) or np.any(array >= limit):
        raise ValueError('index out of range')
    return array


def _record_rows(model, ids, record):
    if any(not isinstance(record.get(name), np.ndarray) for name in _FIELDS):
        raise ValueError('incomplete versioned randomization record')
    offsets = record['material_offset']
    if offsets.ndim != 3:
        raise ValueError('invalid material_offset')
    shapes = parameter_shapes(offsets.shape[1], model.nbody)
    tails = dict(zip(PARAMETERS, shapes, strict=True))
    tails.update({name: model.arrays[name].shape for name in MATERIAL})
    tensor = (model.nbody, 3, 3)
    tails.update(zip(INERTIA, ((model.nbody,), (model.nbody, 3), tensor, tensor), strict=True))
    tails['words'] = (sum(map(prod, shapes)),)
    types = dict.fromkeys(('seed', 'env_ids', 'episodes', 'channel', 'words'), np.uint32)
    types.update(dict.fromkeys(('counts', 'history_start', 'model_version'), np.uint64))
    types.update(dict.fromkeys(('history_valid', 'applied', 'bad', 'model_valid'), bool))
    for name in _FIELDS:
        value = record[name]
        if value.shape != (ids.size, *tails.get(name, ())) or value.dtype != types.get(name, model.dtype):
            raise ValueError(f'invalid layout for {name}')

    applied = record['applied']
    valid = record['model_valid']
    version = record['model_version']
    if (np.any(applied & (~valid | record['bad'] | (version != record['history_start'])))
            or np.any(valid & ~record['history_valid']) or np.any(~valid & (version != 0))):
        raise ValueError('inconsistent model version')
    source = {int(identity): row for row, identity in enumerate(record['env_ids'])}
    if source.keys() != set(ids):
        raise ValueError('randomization identities differ from global identities')
    return np.array([source[identity] for identity in ids], dtype=np.intp)


def _freeze(array):
    array.flags.writeable = False
    return array


def shard_model_distribution(model, *, env_ids, shard_rows, record=None):
    """Return shards keyed in caller order; shard_rows partitions global row numbers.

    env_ids names global rows. Optional randomize_step output may be in any
    identity order and must include model_version/model_valid (last applied
    draw address and validity, zero/false before first commit). Parameters
    override same-named shared arrays; the shared baseline never gains a batch axis.
    """
    if not isinstance(model, Model):
        raise TypeError('expected a loaded Model')
    ids = _indices(env_ids, 2**32).astype(np.uint32)
    if np.unique(ids).size != ids.size:
        raise ValueError('duplicate environment identity')
    rows = {key: _indices(values, ids.size).astype(np.intp) for key, values in shard_rows.items()}
    covered = np.zeros(ids.size, bool)
    for indices in rows.values():
        covered[indices] = True
    if sum(map(len, rows.values())) != ids.size or not covered.all():
        raise ValueError('shards must partition global rows')
    if record is not None:
        source = _record_rows(model, ids, record)
    shards = {}
    for key, indices in rows.items():
        parameters = {}
        if record is not None:
            local = source[indices]
            parameters = {name: _freeze(record[name][local]) for name in _FIELDS}
        shards[key] = ModelShard(model, _freeze(indices), _freeze(ids[indices]), MappingProxyType(parameters))
    return MappingProxyType(shards)
