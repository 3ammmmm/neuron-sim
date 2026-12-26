"""Per-frame implicit PD bindings for unpadded, stable-ID model shards."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.shard.shard_model_distribution import shard_model_distribution
from neuron_sim.actuation.pd.implicit_pd_loaded_step import static as pd

OPERATOR = Operator(
    name="pd_shard_layout",
    summary="Per-frame implicit PD bindings for unpadded, stable-ID model shards.",
    reference=(),
    kernel=(),
    static=(),
    host=("HISTORY", "FRAME", "PARAMETERS", "VERSION", "PDShard", "build", "validate"),
    device_entry=None,
    status="reference",
    internal=False,
)

HISTORY = ('actuator_force', *pd.HISTORY)
FRAME = tuple(name for name in pd.BINDING.reads if name not in HISTORY)
PARAMETERS = ('body_mass', 'body_ipos', 'body_inertia')
VERSION = ('model_version', 'model_valid')


@dataclass(frozen=True)
class PDShard:
    global_rows: np.ndarray
    env_ids: np.ndarray
    parameters: Mapping[str, np.ndarray]
    inputs: Mapping[str, np.ndarray]
    history: Mapping[str, np.ndarray]
    outputs: tuple[str, ...] = pd.BINDING.writes
    acceleration_inputs: tuple[str, ...] = ('qfrc_actuator', 'qfrc_applied')


def _check(values, names, specs, size):
    if set(values) != set(names):
        raise ValueError(f'unexpected or missing fields: {set(values) ^ set(names)}')
    for name in names:
        shape, dtype = specs[name]
        value = values[name]
        if not isinstance(value, np.ndarray) or value.shape != (size, *shape) or value.dtype != dtype:
            raise ValueError(f'invalid layout for {name}')


def _gather(values, names, rows):
    result = {name: values[name][rows] for name in names}
    for value in result.values():
        value.flags.writeable = False
    return MappingProxyType(result)


def build(model, *, env_ids, shard_rows, inputs, history, record=None):
    """Bind current FRAME rows in env_ids order and previous drive state by ID.

    inputs also tags mass_response with model_version (uint64) and model_valid
    (bool). Zero/false denotes the shared model. history contains env_ids and
    HISTORY only; initialize new identities before binding. No padding is owned.
    """
    parts = shard_model_distribution(model, env_ids=env_ids, shard_rows=shard_rows, record=record)
    size = len(env_ids)
    specs = dict(pd.fields(model), model_version=((), np.uint64), model_valid=((), np.bool_))
    _check(inputs, (*FRAME, *VERSION), specs, size)
    _check(history, ('env_ids', *HISTORY), dict(specs, env_ids=((), np.uint32)), size)
    source = {int(identity): row for row, identity in enumerate(history['env_ids'])}
    if source.keys() != set(env_ids):
        raise ValueError('history identities differ from current frame')

    result = {}
    for key, part in parts.items():
        rows = part.global_rows
        previous = np.fromiter((source[int(identity)] for identity in part.env_ids), dtype=np.intp)
        parameters = {name: part.parameters[name] for name in PARAMETERS} if record is not None else {}
        for name in VERSION:
            expected = part.parameters.get(name, 0)
            if np.any(inputs[name][rows] != expected):
                raise ValueError(f'mass_response disagrees with {name}')
            parameters[name] = inputs[name][rows]
            parameters[name].flags.writeable = False
        result[key] = PDShard(rows, part.env_ids, MappingProxyType(parameters),
                              _gather(inputs, FRAME, rows), _gather(history, HISTORY, previous))
    return MappingProxyType(result)


def _compare(name, actual, expected):
    if (not isinstance(actual, np.ndarray) or actual.dtype != expected.dtype
            or not np.array_equal(actual, expected, equal_nan=True)):
        raise ValueError(f'incorrect shard association for {name}')


def validate(shards, model, **frame):
    """Check a proposed layout against authoritative current inputs and history."""
    expected = build(model, **frame)
    if shards.keys() != expected.keys():
        raise ValueError('incorrect shard keys')
    for key, reference in expected.items():
        actual = shards[key]
        if actual.outputs != reference.outputs or actual.acceleration_inputs != reference.acceleration_inputs:
            raise ValueError('invalid force routing or duplicate commit')
        _compare('global_rows', actual.global_rows, reference.global_rows)
        _compare('env_ids', actual.env_ids, reference.env_ids)
        for group in ('parameters', 'inputs', 'history'):
            values = getattr(actual, group)
            fields = getattr(reference, group)
            if values.keys() != fields.keys():
                raise ValueError(f'incorrect fields in {group}')
            for name, expected_value in fields.items():
                _compare(name, values[name], expected_value)
