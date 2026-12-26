"""Frame-local FEM advances and rigid consumption spans, in exact integer ticks."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import static as fem_rigid_exchange
from neuron_sim.fem.core import fem_step_state
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="fem_rigid_substep_windows",
    summary="Frame-local FEM advances and rigid consumption spans in exact integer ticks.",
    reference=(),
    kernel=(),
    static=("MATERIAL_INPUTS", "EXCHANGE_INPUTS", "RIGID_INPUTS", "Partition", "StepConfig", "Version", "Advance",
            "Span", "Settlement", "Windows", "build_windows", "validate", "SettlementCursor"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

MATERIAL_INPUTS = fem_step_state.BINDING.reads
EXCHANGE_INPUTS = fem_rigid_exchange.BINDING.reads
RIGID_INPUTS = ('xpos', 'xquat', 'body_velocity', 'omega', 'body_fixed')


def _index(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError('expected a nonnegative integer index')
    return int(value)


@dataclass(frozen=True)
class Partition:
    """Both boundary lists include zero and the full step's final tick."""

    env_id: int
    material: tuple[int, ...]
    rigid: tuple[int, ...]

    def __post_init__(self):
        object.__setattr__(self, 'env_id', _index(self.env_id))
        for name in ('material', 'rigid'):
            edges = tuple(map(_index, getattr(self, name)))
            if len(edges) < 2 or edges[0] or any(left >= right for left, right in pairwise(edges)):
                raise ValueError(f'invalid {name} partition')
            object.__setattr__(self, name, edges)


@dataclass(frozen=True)
class StepConfig:
    timestep: float | np.floating
    ticks: int
    rows: tuple[Partition, ...]

    def __post_init__(self):
        if not isinstance(self.timestep, (float, np.floating, int, np.integer)) or isinstance(self.timestep, bool):
            raise ValueError('expected a real timestep')
        if isinstance(self.timestep, (int, np.integer)):
            object.__setattr__(self, 'timestep', float(self.timestep))
        object.__setattr__(self, 'ticks', _index(self.ticks))
        object.__setattr__(self, 'rows', tuple(self.rows))
        if not np.isfinite(self.timestep) or self.timestep <= 0 or not self.ticks:
            raise ValueError('expected positive finite timestep and tick count')
        if len({row.env_id for row in self.rows}) != len(self.rows):
            raise ValueError('duplicate environment')
        if any(row.material[-1] != self.ticks or row.rigid[-1] != self.ticks for row in self.rows):
            raise ValueError('each partition must cover the full step')


@dataclass(frozen=True)
class Version:
    step: int
    env_id: int
    index: int
    tick: int


@dataclass(frozen=True)
class Advance:
    """Read motion and rigid state at entry; exchange is valid until material commit."""

    material: Version
    rigid: Version
    commit: Version
    dt: float | np.floating

    def input_versions(self) -> tuple[dict[str, Version | float | np.floating], dict[str, Version]]:
        """Resolve FEM step and exchange reads; masks and coefficients use the frame snapshot."""
        frame = Version(self.material.step, self.material.env_id, 0, 0)
        inputs = dict.fromkeys(MATERIAL_INPUTS + EXCHANGE_INPUTS, frame)
        inputs.update(dict.fromkeys(fem_step_state.MOTION, self.material))
        inputs.update(dict.fromkeys(RIGID_INPUTS, self.rigid))
        material = {name: self.dt if name == 'dt' else inputs[name] for name in MATERIAL_INPUTS}
        return material, {name: inputs[name] for name in EXCHANGE_INPUTS}


@dataclass(frozen=True)
class Span:
    """One [start, end) share of a source, not a new exchange sample."""

    source: Advance
    start: int
    end: int
    rigid_commit: Version


@dataclass(frozen=True)
class Settlement:
    step: int
    env_id: int
    spans: tuple[Span, ...]
    commit_tick: int


@dataclass(frozen=True)
class Windows:
    step: int
    config: StepConfig
    advances: tuple[tuple[Advance, ...], ...]
    settlements: tuple[Settlement, ...]


def build_windows(config: StepConfig, step: int) -> Windows:
    """Version zero denotes the current frame's entry snapshot, even after repartitioning."""
    step = _index(step)
    scalar = type(config.timestep)
    ticks = scalar(config.ticks)
    advances, settlements = [], []
    for row in config.rows:
        material = tuple(Version(step, row.env_id, index, tick) for index, tick in enumerate(row.material))
        rigid = tuple(Version(step, row.env_id, index, tick) for index, tick in enumerate(row.rigid))
        moves, spans = [], []
        owner = 0
        for entry, commit in pairwise(material):
            start = entry.tick
            dt = config.timestep * (scalar(commit.tick - start) / ticks)
            move = Advance(entry, rigid[owner], commit, dt)
            moves.append(move)
            while start < commit.tick:
                target = rigid[owner + 1]
                end = min(commit.tick, target.tick)
                spans.append(Span(move, start, end, target))
                if end == target.tick:
                    owner += 1
                start = end
        advances.append(tuple(moves))
        settlements.append(Settlement(step, row.env_id, tuple(spans), config.ticks))
    return Windows(step, config, tuple(advances), tuple(settlements))


def validate(config: StepConfig, step: int, windows: Windows) -> None:
    """Check against the caller's declaration, never the candidate's own schedule."""
    expected = build_windows(config, step)
    if windows != expected or np.asarray(windows.config.timestep).dtype != np.asarray(config.timestep).dtype:
        raise ValueError('incomplete, duplicate or stale FEM/rigid windows')


class SettlementCursor:
    """One cursor per simulation stream; advance only after the entire batch matches."""

    def __init__(self, first_step=0):
        self._next = _index(first_step)

    def commit(self, config: StepConfig, windows: Windows) -> tuple[Settlement, ...]:
        validate(config, self._next, windows)
        self._next += 1
        return windows.settlements
