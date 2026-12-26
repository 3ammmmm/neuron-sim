"""Environment-local PGS transfers. Only committed history persists across steps."""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout, plan
from neuron_sim.runtime.shard.environment_shards import Shard
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.core.iterative_step_state import IterativeStepState
from neuron_sim.solver.pgs.pgs_solve.static import BINDING, EXTENSION, HISTORY
from neuron_sim.types import DisableBit, Model, make_data_class

OPERATOR = Operator(
    name="pgs_shard_layout",
    summary="Environment-local PGS shard transfers of solve fields and committed history.",
    reference=(),
    kernel=(),
    static=(),
    host=("Frame", "PGSLayout", "CopyPlan", "build"),
    device_entry=None,
    status="reference",
    internal=False,
)

_BATCHES = {}


def _batch_class(names):
    if names not in _BATCHES:
        _BATCHES[names] = make_data_class(dict.fromkeys(('global_ids', *names)))
    return _BATCHES[names]


def _check_owner(model, data):
    if getattr(type(data), '_step_owner', None) is not plan.declarations(model):
        raise ValueError('expected PGS batch for this model')


@dataclass(frozen=True)
class Frame:
    """Local rows, responding masks and previous slots (-1 means cold start)."""

    mixed_keys: tuple[tuple[int, int, int], ...]
    contact_ids: np.ndarray
    mixed_valid: np.ndarray
    contact_valid: np.ndarray
    mixed_source: np.ndarray
    contact_source: np.ndarray
    dofs: tuple[tuple[tuple[int, ...], ...], ...]

    def restore(self, batch):
        """Keep old units and contact bases; projection and dt scaling belong to PGS."""
        updates = {'pgs_timestep': batch.pgs_timestep.copy()}
        for names, source in ((HISTORY[:5], self.mixed_source), (HISTORY[6:], self.contact_source)):
            env, slot = np.nonzero(source >= 0)
            for name in names:
                old = getattr(batch, name)
                value = np.zeros_like(old)
                value[env, slot] = old[env, source[env, slot]]
                updates[name] = value
        return batch.replace(**updates)


def _claim(current, live, previous, valid, warm):
    source = np.full(live.shape, -1, dtype=np.intp)
    if warm:
        for env in range(len(live)):
            available = {}
            for slot in np.flatnonzero(valid[env]):
                available.setdefault(tuple(field[env, slot] for field in previous), slot)
            for slot in np.flatnonzero(live[env]):
                key = tuple(field[env, slot] for field in current)
                source[env, slot] = available.pop(key, -1)
    return source


def _live(active, response):
    if response.shape != active.shape or response.dtype != np.bool_:
        raise ValueError('expected one boolean response bit per slot')
    return active & response


@dataclass(frozen=True)
class PGSLayout:
    model: Model
    step: plan.Step
    shapes: MappingProxyType
    mixed_rows: int
    contact_efc_address: tuple[int, ...]

    @property
    def reads(self):
        """Ports the scheduled PGS solve reads, including those a PGS variant adds."""
        return self.step.extension.binding.reads

    @property
    def writes(self):
        """Ports the scheduled PGS solve writes, including the state a PGS variant adds."""
        return self.step.extension.binding.writes

    @property
    def history(self):
        """Committed history: the PGS histories and any state a PGS variant carries from frame to frame."""
        return tuple(spec.name for spec in self.step.extension.state)

    def select(self, nenv, ids, *, G=1):
        """Ordered global IDs map to the live local prefix, never to padding."""
        if isinstance(nenv, bool) or not isinstance(nenv, (int, np.integer)) or nenv < 0:
            raise ValueError('invalid environment count')
        ids = tuple(ids)
        if any(isinstance(env, bool) or not isinstance(env, (int, np.integer)) or not 0 <= env < nenv for env in ids):
            raise ValueError('invalid environment ID')
        if len(set(ids)) != len(ids):
            raise ValueError('duplicate environment ID')
        height, width = layout.tile_shape(EXTENSION.state[0], self.model, G)[:2]
        return CopyPlan(self, nenv, Shard(ids, height * width))

    def describe(self, batch, *, mixed_response, contact_response):
        """Use supplied positive-response bits, not impulse magnitude or activity alone."""
        _check_owner(self.model, batch)
        state = IterativeStepState(self.model, batch)
        mixed = _live(batch.efc_active[:, :self.mixed_rows], mixed_response)
        contacts = _live(state.valid, contact_response)
        fixed = make_constraint_layout(self.model)
        columns = (fixed.efc_type, fixed.efc_id, state.direction)
        keys = tuple(np.broadcast_to(column[:self.mixed_rows], mixed.shape) for column in columns)
        identities = tuple(zip(*(column[:self.mixed_rows] for column in columns), strict=True))
        warm = not self.model.opt.disableflags & DisableBit.WARMSTART
        rows = _claim(keys, mixed, (batch.pgs_type, batch.pgs_id, batch.pgs_direction), batch.pgs_valid, warm)
        slots = _claim((batch.contact_cand,), contacts, (batch.pgs_contact_id,), batch.pgs_contact_valid, warm)
        support = mixed[..., None] & (batch.efc_J[:, :self.mixed_rows] != 0)
        dofs = tuple(tuple(tuple(map(int, np.flatnonzero(row))) for row in env) for env in support)
        return Frame(identities, np.where(contacts, batch.contact_cand, -1), mixed, contacts, rows, slots, dofs)


@dataclass(frozen=True)
class CopyPlan:
    layout: PGSLayout
    nenv: int
    shard: Shard

    def _check(self, data, count, names):
        _check_owner(self.layout.model, data)
        if data.nenv != count:
            raise ValueError('wrong environment count')
        for name in names:
            if getattr(data, name).shape != (count, *self.layout.shapes[name]):
                raise ValueError(f'wrong shape for {name}')

    def gather(self, data):
        """Snapshot solve fields only. Output-only fields start at zero."""
        reads, writes = self.layout.reads, self.layout.writes
        self._check(data, self.nenv, reads)
        ids = np.asarray(self.shard.global_ids, dtype=np.intp)
        fields = {name: getattr(data, name)[ids] for name in reads}
        for name in writes:
            if name not in fields:
                fields[name] = np.zeros((len(ids), *self.layout.shapes[name]), dtype=data.dtype)
        model = self.layout.model
        base = _batch_class((*reads, *writes))
        cls = model.cache(base, lambda: type('PGSBatch', (base,), {'_step_owner': plan.declarations(model)}))
        return cls(nenv=len(ids), dtype=data.dtype, global_ids=ids, **fields)

    def scatter(self, batch, data, *, history_only=False):
        """Replace entire selected histories, including invalid slots and empty frames."""
        names = self.layout.history if history_only else self.layout.writes
        if not np.array_equal(batch.global_ids, self.shard.global_ids):
            raise ValueError('wrong environment order')
        self._check(batch, self.shard.nenv, names)
        self._check(data, self.nenv, names)
        updates = {}
        for name in names:
            target = getattr(data, name).copy()
            value = getattr(batch, name)
            if value.dtype != target.dtype:
                raise ValueError(f'precision or kind changed for {name}')
            target[list(self.shard.global_ids)] = value
            updates[name] = target
        return data.replace(**updates)


def _declared(model):
    """The declared PGS solve: the plain extension or a PGS variant of it (same segment, more ports)."""
    found = [item for item in plan.declarations(model) if isinstance(item, plan.StepExtension)
             and item.phase == EXTENSION.phase and item.binding.segment == EXTENSION.binding.segment]
    if not found:
        raise ValueError('PGS solve extension is not enabled')
    if len(found) > 1:
        raise ValueError('expected one PGS solve extension')
    item, = found
    if (not set(BINDING.reads) <= set(item.binding.reads) or not set(BINDING.writes) <= set(item.binding.writes)
            or tuple(spec.name for spec in item.state[:len(HISTORY)]) != HISTORY):
        raise ValueError('expected the PGS solve ports and histories')
    return item


def build(model):
    """Resolve the scheduled solver and field tails once, without borrowing Data.

    A PGS variant (contact model, warm start, rows, clutches, motors) is accepted: its extra reads and
    state ports are copied with the rest, and its state counts as committed history.
    """
    extension = _declared(model)
    step = next(item for item in plan.build_plan(model).steps if item.extension == extension)
    specs = layout.table(model)
    specs.update((spec.name, spec) for spec in extension.state)
    binding = extension.binding
    shapes = {name: layout.field_shapes(specs[name], model)[0] for name in (*binding.reads, *binding.writes)}
    rows = make_constraint_layout(model)
    return PGSLayout(model, step, MappingProxyType(shapes), rows.ne + rows.nf + rows.nl,
                     tuple(map(int, rows.contact_efc_address)))
