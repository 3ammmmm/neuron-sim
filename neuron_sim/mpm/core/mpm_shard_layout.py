"""Same-model MPM transfers between a global device batch and one shard."""

from dataclasses import dataclass
from math import prod
from numbers import Integral

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import step_extension
from neuron_sim.mpm.core import step_mpm
from neuron_sim.mpm.core import step_mpm_fiber
from neuron_sim.runtime.shard.shard_variable_ranges import Transfer
from neuron_sim.mpm.core.mpm_fiber_batch import static as fiber
from neuron_sim.mpm.core import mpm_step_state as state
from neuron_sim.types import Binding
from neuron_sim.runtime.layout import field_shapes

OPERATOR = Operator(
    name="mpm_shard_layout",
    summary="Map MPM field rows between a global device batch and one shard for scatter and gather.",
    reference=(),
    kernel=(),
    static=(),
    host=("Field", "ShardLayout", "build"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True)
class Field:
    name: str
    axes: tuple[str, ...]
    shape: tuple[int, ...]
    dtype: np.dtype
    role: str
    transfers: tuple[Transfer, ...]


@dataclass(frozen=True)
class ShardLayout:
    binding: Binding
    physical_envs: int
    padding: tuple[int, ...]
    copies: tuple[Field, ...]
    rebuild: tuple[Field, ...]


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError('expected a nonnegative integer environment index or count')
    return int(value)


# Data fields an advance may read besides the frame and its added state: {name: shape after env}.
_DATA = {'time': ()}


def _base_names(item):
    """Field names of the state of ``item``, with a qualified field given by its port name."""
    port = {field: name for name, field in item.stored_as}
    return [port.get(spec.name, spec.name) for spec in item.state]


def _extends(extension, expected):
    """Whether ``extension`` is ``expected`` with added state and reads, as the host advance builds it.

    Its binding reads and writes begin with those of ``expected`` and its state begins with the base
    fields; implementation and stored names may differ. A read past the base reads is an added state
    field (by port) or a Data field of ``_DATA``; a write past the base writes is an added state field.
    Any other extra port, such as the last step's grid or a base input written back, is refused.
    """
    binding, base = extension.binding, expected.binding
    count = len(expected.state)
    names = _base_names(extension)
    added = set(names[count:]) - set(names[:count])
    return (extension.phase == expected.phase and binding.segment == base.segment
            and binding.reads[:len(base.reads)] == base.reads and binding.writes[:len(base.writes)] == base.writes
            and names[:count] == [spec.name for spec in expected.state]
            and all(name in added or name in _DATA for name in binding.reads[len(base.reads):])
            and all(name in added for name in binding.writes[len(base.writes):]))


def _binding(model, ports, extension):
    declared = [item for item in step_extension.declarations(model)
                if item.binding.segment in ('mpm_step_entry', 'mpm_step_state')
                or any(spec.name in ports.shapes for spec in item.state)]
    if declared:
        if len(declared) != 1 or (extension is not None and extension != declared[0]):
            raise ValueError('conflicting MPM extensions')
        extension = declared[0]
    if extension is None:
        return ports.binding, None
    expected = step_extension.StepExtension(ports.binding, 'advance', ports.fields)
    if extension.binding.segment == 'mpm_step_entry':
        if ports.materials is not None:
            raise ValueError('elastic entry has no fiber ports')
        expected = step_mpm.extension(ports, stencil=False)
    if extension.binding.segment == 'mpm_fiber_step_entry':
        expected = step_mpm_fiber.extension(ports)
    if extension == expected:
        return extension.binding, None
    if extension.binding.segment in ('mpm_step_entry', 'mpm_fiber_step_entry') and _extends(extension, expected):
        return extension.binding, extension
    raise ValueError('incompatible MPM extension fields or ports')


def _role(name, history):
    if name in fiber.HISTORY:
        return 'fiber_history'
    if name in fiber.IDENTITY:
        return 'identity' if name in state.IDENTITY else 'fiber_declaration'
    if name in ('particle_position', 'particle_velocity'):
        return 'particle_state'
    if name in history:
        return 'material_history'
    return 'input'


def build(model, nenv, physical_envs, mapping, *, extension=None, axes=None, added_axes=None):
    """Map (global, local) rows, not identity values. Holes are padding.

    Shapes and axes exclude env. Transfer.source and .target are half-open
    scalar ranges in separate C-order device fields, reversible for scatter.
    Only read/write ports commit updates. Rebuild write-only fields on mapped
    rows each step; the shared fiber material table never has an env axis.

    The declared advance may be the elastic or fiber advance with added state
    and reads (the host composition, or terms that add fields): each added
    field is copied with role ``added_state`` (shape from its spec, int32 for
    ``int`` and ``bool``, the frame dtype for ``real``; axes from
    ``added_axes``, ``{name: axes after env}``), the Data field ``time`` with
    role ``input`` (one scalar per environment), and writes that are not read
    are rebuilt as scratch.
    """
    nenv, physical_envs = _number(nenv), _number(physical_envs)
    ports = state.build(model, nenv, np.float32)
    binding, extended = _binding(model, ports, extension)
    if axes is not None and axes != ports.axes:
        raise ValueError('incompatible MPM field axes')
    pairs = []
    sources, targets = set(), set()
    for source, target in mapping:
        source, target = _number(source), _number(target)
        if source >= nenv or target >= physical_envs:
            raise ValueError('environment outside batch')
        if source in sources or target in targets:
            raise ValueError('duplicate environment in shard mapping')
        sources.add(source)
        targets.add(target)
        pairs.append((source, target))

    real = ports.dtypes['particle_mass']
    added = {}
    if extended is not None:
        stored = dict(extended.stored_as)
        specs = {spec.name: spec for spec in extended.state[len(ports.fields):]}
        for port in dict.fromkeys(_base_names(extended)[len(ports.fields):]):
            spec = specs[stored.get(port, port)]
            kind = np.dtype(np.int32) if spec.kind in ('int', 'bool') else real
            labels = (added_axes or {}).get(port)
            labels = tuple(f'axis{index}' for index in range(len(spec.shape))) if labels is None else tuple(labels)
            added[port] = (labels, field_shapes(spec, model)[0], kind)
    ranges = {0: ()}

    def field(name, role, copy):
        if name in ports.shapes:
            shape, field_axes = ports.shapes[name][1:], ports.axes[name][1:]
            dtype = np.dtype(np.int32) if ports.dtypes[name] == np.bool_ else ports.dtypes[name]
        elif name in added:
            field_axes, shape, dtype = added[name]
            role = 'added_state' if copy else role
        elif name in _DATA and extended is not None:
            shape, field_axes, dtype = _DATA[name], (), real
            role = 'input' if copy else role
        else:
            raise ValueError(f'unknown MPM extension port {name!r}')
        width = prod(shape) if copy else 0
        if width not in ranges:
            ranges[width] = tuple(Transfer(source, target, width) for source, target in pairs)
        return Field(name, field_axes, shape, dtype, role, ranges[width])

    carried = tuple(name for name in added if name not in binding.reads)
    copies = tuple(field(name, _role(name, ports.history), True) for name in (*binding.reads, *carried))
    rebuild = tuple(field(name, 'grid' if name in state.GRID else 'scratch', False)
                    for name in binding.writes if name not in binding.reads)
    padding = tuple(row for row in range(physical_envs) if row not in targets)
    return ShardLayout(binding, physical_envs, padding, copies, rebuild)

