"""Field-relative transfers for a general_drive_step frame, without moving data."""

from dataclasses import dataclass
from math import prod
from typing import Literal

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.shard import environment_shards
from neuron_sim.runtime import layout
from neuron_sim.actuation.core.general_drive_step.static import BINDING

OPERATOR = Operator(
    name="actuation_shard_layout",
    summary="Per-actuator field transfers between a whole batch and its environment shards for a drive step.",
    reference=(),
    kernel=(),
    static=(),
    host=("Drive", "Transfer", "ActuationShardLayout", "build"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True)
class Drive:
    ctrl: range
    act: range
    out: range
    actearly: bool


@dataclass(frozen=True)
class Transfer:
    field: str
    version: Literal['input', 'frame', 'committed']
    actuator: int | None
    address: environment_shards.Address


@dataclass(frozen=True)
class ActuationShardLayout:
    placement: environment_shards.EnvironmentShards
    drives: tuple[Drive, ...]

    def _transfers(self, env, field, version, actuators):
        base = self.placement.field(field, env)
        if field in ('qfrc_gravcomp', 'qfrc_actuator'):
            yield Transfer(field, version, None, base)
            return
        stride = prod(self.placement.shapes[field][1:])
        for actuator in actuators:
            drive = self.drives[actuator]
            if field == 'ctrl':
                slots = drive.ctrl
            elif field in ('act', 'act_dot'):
                slots = drive.act
            else:
                slots = drive.out
            if not slots:
                continue
            start, stop = slots.start * stride, slots.stop * stride
            address = environment_shards.Address(
                base.shard,
                slice(base.global_span.start + start, base.global_span.start + stop),
                slice(base.local_span.start + start, base.local_span.start + stop),
            )
            yield Transfer(field, version, actuator, address)

    def inputs(self, env):
        """Gather the previous snapshot, including the incoming derivative."""
        return tuple(move for field in BINDING.reads
                     for move in self._transfers(env, field, 'input', range(len(self.drives))))

    def outputs(self, env):
        """Scatter into a separate snapshot. Only committed act feeds the next history."""
        return tuple(move for field in BINDING.writes
                     for move in self._transfers(env, field, 'committed' if field == 'act' else 'frame',
                                                 range(len(self.drives))))

    def control_updates(self, env, actuators):
        """Gather only the requested raw control blocks, in caller order."""
        ids = tuple(environment_shards._index(value, len(self.drives), 'actuator') for value in actuators)
        if len(set(ids)) != len(ids):
            raise ValueError('duplicate actuator')
        return tuple(self._transfers(env, 'ctrl', 'input', ids))


def _blocks(model, name, capacity):
    addresses = getattr(model, f'actuator_{name}adr')
    widths = getattr(model, f'actuator_{name}num')
    for values in (addresses, widths):
        if values.shape != (model.nactuator,) or values.dtype.kind not in 'iu':
            raise ValueError(f'invalid {name} table')
    used = np.zeros(capacity, dtype=bool)
    blocks = []
    for address, width in zip(addresses, widths, strict=True):
        start, size = int(address), int(width)
        if name == 'act' and (start, size) == (-1, 0):
            blocks.append(range(0))
            continue
        stop = start + size
        if start < 0 or size <= 0 or stop > capacity or used[start:stop].any():
            raise ValueError(f'invalid or overlapping {name} block')
        used[start:stop] = True
        blocks.append(range(start, stop))
    if not used.all():
        raise ValueError(f'incomplete {name} coverage')
    return blocks


def build(model, placement: environment_shards.EnvironmentShards) -> ActuationShardLayout:
    """Bind one model to an existing unpadded global/local environment partition."""
    specs = layout.table(model)
    for field in set(BINDING.reads + BINDING.writes):
        if placement.shapes[field] != layout.field_shapes(specs[field], model)[0]:
            raise ValueError(f'incompatible shard shape: {field}')
    ctrl = _blocks(model, 'ctrl', model.nu)
    act = _blocks(model, 'act', model.na)
    out = _blocks(model, 'out', model.nout)
    drives = tuple(Drive(command, history, force, bool(early))
                   for command, history, force, early in zip(ctrl, act, out, model.actuator_actearly, strict=True))
    return ActuationShardLayout(placement, drives)
