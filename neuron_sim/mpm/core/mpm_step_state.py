"""Field layout and ports of the MPM step state, not a Data extension of its own.

Nodes are flat (z fastest), never frame history.

The base batch needs explicit env_id and particle_id alongside the batch state fields.
Ids, active masks and physical inputs are supplied by the topology owner.
Only history is carried from committed output into the next step; the whole
scratch set is cleared, including node accumulators, stencils and diagnostics.

When the model's step spans more than one partition per environment (the wide step,
``mpm_wide_step.static.partitions``), the particle and node fields of the layout are
``"wide"`` and the plane fields ``"replicated"`` (``mpm_wide_step.static.wide_fields``);
with one partition per environment the fields are unchanged. When that step also keeps its
bucket order itself (``mpm_wide_step.static.rebucketed``), it moves the per-particle inputs
and ``particle_id`` with their particles, so the binding writes them too
(``mpm_wide_step.static.MOVED``) and ``particle_id`` is a wide field as well.
"""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from neuron_sim.mpm.core.mpm_batch_state import static as batch
from neuron_sim.mpm.core.mpm_fiber_batch import static as fiber
from neuron_sim.mpm.core.mpm_wide_step import static as wide
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout import field_shapes
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="mpm_step_state",
    summary="Ports, layout and frame-exchange validation of the MPM step state.",
    reference=(),
    kernel=(),
    static=("STAGES", "FIBER_BINDING", "IDENTITY", "FIELDS", "AXES", "GRID", "CLEAR", "BINDING", "WITH_FIBERS",
            "REBUCKETED", "StepLayout", "build"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

STAGES = ()
FIBER_BINDING = fiber.BINDING
IDENTITY = ('env_id', 'particle_id')
FIELDS = batch.FIELDS + tuple(spec for spec in fiber.FIELDS if spec.name in IDENTITY)
AXES = MappingProxyType({spec.name: fiber.AXES[spec.name] for spec in FIELDS})
GRID = tuple(name for name in batch.SCRATCH if batch.AXES[name][0] == 'node')
CLEAR = batch.SCRATCH


def _binding(identity, history):
    return Binding('mpm_step_state', identity + batch.READ_ONLY + history, history + CLEAR)


BINDING = _binding(IDENTITY, batch.STATE)
WITH_FIBERS = _binding(fiber.IDENTITY, batch.STATE + fiber.HISTORY)
# The binding of a wide step that keeps its bucket order: the moved inputs and identity are written as well.
REBUCKETED = Binding('mpm_step_state', BINDING.reads,
                     BINDING.writes + tuple(name for name in wide.MOVED if name not in BINDING.writes))


def _index(labels, mask):
    slots = {}
    for slot in zip(*np.nonzero(mask), strict=True):
        key = tuple(label[slot[:label.ndim]] for label in labels)
        if min(key) < 0 or key in slots:
            raise ValueError('invalid or duplicate identity')
        slots[key] = slot
    return slots


def _disjoint(writes, first, second):
    for name in writes:
        for other, array in second.items():
            if (first is not second or name != other) and np.shares_memory(first[name], array):
                raise ValueError(f'aliased fields: {name}, {other}')


@dataclass(frozen=True)
class StepLayout:
    dimensions: batch.Dimensions
    ngroup: int
    materials: np.ndarray | None
    binding: Binding
    fields: tuple
    axes: MappingProxyType
    shapes: MappingProxyType
    dtypes: MappingProxyType

    @property
    def history(self):
        return batch.STATE if self.materials is None else batch.STATE + fiber.HISTORY

    @property
    def read_only(self):
        return tuple(name for name in self.binding.reads if name not in self.binding.writes)

    def validate(self, values, axes):
        """Check a complete host frame and producer labels, returning stable slot maps."""
        if values.keys() != self.shapes.keys() or axes.keys() != self.axes.keys():
            raise ValueError('missing or unexpected MPM fields or axes')
        for name, shape in self.shapes.items():
            value = values[name]
            if not isinstance(value, np.ndarray) or value.dtype != self.dtypes[name]:
                raise TypeError(f'{name}: expected {self.dtypes[name]} array')
            if value.shape != shape or tuple(axes[name]) != self.axes[name]:
                raise ValueError(f'{name}: expected {self.axes[name]} {shape}')
        _disjoint(self.binding.writes, values, values)
        nodes = values['node_index'][values['neighbor_valid']]
        if (nodes < 0).any() or (nodes >= self.dimensions.nnode).any():
            raise ValueError('node outside grid')
        env, particle = (values[name] for name in IDENTITY)
        if (env < 0).any() or np.unique(env).size != env.size or (particle < -1).any():
            raise ValueError('invalid environment or particle identity')
        active = values['particle_valid']
        particles = _index((env, particle), active)
        if self.materials is None:
            return (particles,)
        group, material = values['group_id'], values['material_slot']
        live = group != -1
        if ((live & ~active[..., None]).any() or (material[~live] != -1).any()
                or (material[live] < 0).any() or (material[live] >= len(self.materials)).any()):
            raise ValueError('invalid group or material slot')
        fiber.validate_axes(values['reference_direction'][live], values['activation'][live])
        return particles, _index((env, particle, group), live)

    def validate_exchange(self, committed, incoming, axes, incoming_axes=None):
        """Check a frame boundary, not a physics update. New identities have no source."""
        old = self.validate(committed, axes)
        new = self.validate(incoming, axes if incoming_axes is None else incoming_axes)
        if committed is incoming:
            raise ValueError('aliased frames')
        _disjoint(self.binding.writes, incoming, committed)
        _disjoint(self.binding.writes, committed, {name: incoming[name] for name in self.read_only})
        for name in CLEAR:
            if incoming[name].any():
                raise ValueError(f'{name}: scratch carried across frames')
        for source, target, names in zip(old, new, (batch.STATE, fiber.HISTORY)[:len(old)], strict=True):
            for key in source.keys() & target.keys():
                for name in names:
                    if not np.array_equal(committed[name][source[key]], incoming[name][target[key]]):
                        raise ValueError(f'{name}: history mismatch for {key}')


def build(model, nenv, dtype=None):
    """Resolve all capacities from model numerics, before seeing any active slots."""
    if isinstance(nenv, (bool, np.bool_)) or not isinstance(nenv, (int, np.integer)) or nenv < 0:
        raise ValueError('invalid nenv')
    dtype = np.dtype(model.dtype if dtype is None else dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError('expected float32 or float64')
    sizes = batch.dimensions(model)
    raw = model.names.tobytes()
    names = {raw[start:raw.index(b'\0', start)] for start in model.name_numericadr}
    if names & {b'mpm_ngroup', b'mpm_fiber_materials'}:
        count, materials = fiber.group_materials(model, dtype)
        fields, binding = fiber.FIELDS, WITH_FIBERS
    else:
        count, materials = 0, None
        fields, binding = FIELDS, BINDING
        if wide.partitions(model) > 1:
            if wide.rebucketed(model):
                binding = REBUCKETED
                fields = wide.wide_fields(fields, fiber.AXES, ('env_id',))
            else:
                fields = wide.wide_fields(fields, fiber.AXES, IDENTITY)
    kinds = {'real': dtype, 'int': np.dtype(np.int32), 'bool': np.dtype(bool)}
    axes = {spec.name: ('env', *fiber.AXES[spec.name]) for spec in fields}
    shapes = {spec.name: (int(nenv), *field_shapes(spec, model)[0]) for spec in fields}
    dtypes = {spec.name: kinds[spec.kind] for spec in fields}
    return StepLayout(sizes, count, materials, binding, fields, MappingProxyType(axes),
                      MappingProxyType(shapes), MappingProxyType(dtypes))
