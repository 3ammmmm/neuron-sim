"""Cable step fields, not a Data extension of their own, and lossless cable_batch_state host exchange.

Declare ncable and capacity as for cable_batch_state empty, never from live IDs. Model
custom numerics are cable_ncable and cable_capacity. Endpoints
are in increasing material order; an edge uses the lower of two successive
live slots even across holes. A moving support is prescribed (fixed during
the solve); its world motion lives on the node, not in a second copy.

For mesh changes pass unpacked snapshots to cable_batch_state restore, then pack its
result with target winch lengths and support flags. cable_batch_state owns the transfer
of extensive quantities and specific temperature; it has no drum history.
Length is available payout, not reference_length, arc difference or current
geometric distance. Neither tension nor projection multipliers warm start.
"""

from dataclasses import dataclass
from functools import partial
from types import MappingProxyType

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout import FieldSpec, field_shapes
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="cable_step_state",
    summary="Field layout of the cable step state, with validation and lossless packing of batch snapshots.",
    reference=(),
    kernel=(),
    static=("STAGES", "Dimensions", "dimensions", "AXES", "FIELDS", "BATCH", "STATE", "READ_ONLY", "SCRATCH",
            "BINDING", "validate", "nonfinite_rows", "CONTROLS", "check_controls", "refuse_nonfinite_target",
            "with_rows", "pack", "unpack"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

STAGES = ()


@dataclass(frozen=True)
class Dimensions:
    ncable: int
    capacity: int

    def __post_init__(self):
        for size in (self.ncable, self.capacity):
            if (isinstance(size, bool) or not isinstance(size, (int, np.integer))
                    or not 0 <= size <= np.iinfo(np.int32).max):
                raise ValueError('invalid cable capacity')

    @property
    def nsegment(self):
        return max(0, int(self.capacity) - 1)


def _parse(model):
    names = model.names.tobytes()
    sizes = {}
    for slot, address in enumerate(model.name_numericadr):
        name = names[address:names.index(b'\0', address)].decode()
        if name not in ('cable_ncable', 'cable_capacity'):
            continue
        if model.numeric_size[slot] != 1 or name in sizes:
            raise ValueError(f'invalid {name}')
        value = model.numeric_data[model.numeric_adr[slot]]
        if not np.isfinite(value) or value != np.floor(value):
            raise ValueError(f'invalid {name}')
        sizes[name] = int(value)
    if len(sizes) != 2:
        raise ValueError('declare cable_ncable and cable_capacity')
    return Dimensions(sizes['cable_ncable'], sizes['cable_capacity'])


def dimensions(model):
    if isinstance(model, Dimensions):
        return model
    return model.cache(__name__, lambda: _parse(model))


def _extent(name, model):
    return getattr(dimensions(model), name)


_BATCH = (
    ('int', '', 'cable_id'), ('bool', '', 'reverse'),
    ('int', 'node', 'node_id'), ('real', 'node', 'arc'), ('bool', 'node', 'fixed'),
    ('real', 'node component', 'position velocity'),
    ('real', 'segment', 'reference_length mass'), ('real', 'segment component', 'momentum'),
    ('real', 'segment', 'plastic_stretch internal_extension temperature'),
)
_EXTRA = (('real', 'segment', 'length'), ('bool', 'endpoint', 'moving'))
_INPUT = (('int', 'endpoint', 'endpoint_id'), ('bool', 'endpoint', 'endpoint_fixed'))
_OUTPUT = (
    ('real', 'segment', 'actual_length tension actual_change work'), ('bool', 'segment', 'no_response'),
    ('real', 'node component', 'predicted_position node_force reaction'),
)
_GROUPS = _BATCH + _EXTRA + _INPUT + _OUTPUT
_SIZE = dict(cable=partial(_extent, 'ncable'), node=partial(_extent, 'capacity'),
             segment=partial(_extent, 'nsegment'), endpoint=2, component=3)
AXES = MappingProxyType({name: ('cable', *tail.split()) for _, tail, names in _GROUPS for name in names.split()})
FIELDS = tuple(
    FieldSpec(name, tuple(_SIZE[axis] for axis in AXES[name]), kind, 'cable', name,
              zero=-1 if name.endswith('_id') else 0)
    for kind, _, names in _GROUPS for name in names.split()
)


def _names(groups):
    return tuple(name for _, _, names in groups for name in names.split())


BATCH = _names(_BATCH)
STATE = BATCH + _names(_EXTRA)
READ_ONLY = _names(_INPUT)
SCRATCH = _names(_OUTPUT)
BINDING = Binding('cable_step_state', STATE + READ_ONLY, STATE + SCRATCH)


def _endpoints(data, finite=True):
    for index, key in np.ndenumerate(data['cable_id']):
        ids = data['node_id'][index]
        slots = np.flatnonzero(ids >= 0)
        if key == -1 and slots.size:
            raise ValueError('node without cable')
        if np.unique(ids[slots]).size != slots.size:
            raise ValueError('duplicate node identity')
        edges = slots[:-1]
        if data['reverse'][index]:
            slots = slots[::-1]
        arc = data['arc'][index][slots]
        known = np.isfinite(arc).all()
        if (finite and not known) or (known and np.any(arc[1:] <= arc[:-1])):
            raise ValueError('invalid material interval')
        for name in (*BATCH[5:], 'length'):
            values = data[name][index][slots if name in ('position', 'velocity') else edges]
            if finite and not np.isfinite(values).all():
                raise ValueError(f'invalid {name}')
            # without ``finite`` a non-finite value passes; the sign checks see the finite ones
            values = values[np.isfinite(values)]
            if name == 'reference_length' and np.any(values <= 0):
                raise ValueError(f'invalid {name}')
            if name in ('mass', 'plastic_stretch', 'internal_extension', 'length') and np.any(values < 0):
                raise ValueError(f'negative {name}')
        if slots.size:
            ends = slots[[0, -1]]
            yield index, ids[ends], data['fixed'][index][ends]
        else:
            yield index, (-1, -1), (False, False)


def _check(model, data, initialize, finite=True):
    if data.keys() != AXES.keys():
        raise ValueError('unexpected cable fields')
    arc = data['arc']
    if arc.ndim != 3 or arc.dtype not in (np.float32, np.float64):
        raise ValueError('invalid arc')
    seen = []
    for spec in FIELDS:
        value = data[spec.name]
        shape = (len(arc), *field_shapes(spec, model)[0])
        dtype = bool if spec.kind == 'bool' else arc.dtype
        valid = value.dtype.kind == 'i' if spec.kind == 'int' else value.dtype == dtype
        if value.shape != shape or not valid:
            raise ValueError(f'invalid shape or dtype for {spec.name}')
        if (not value.flags.c_contiguous or not value.flags.writeable
                or any(np.shares_memory(value, old) for old in seen)):
            raise ValueError(f'aliased or non-contiguous {spec.name}')
        seen.append(value)
    if np.any(data['node_id'] < -1) or np.any(data['cable_id'] < -1) or np.any(data['fixed'] & (data['node_id'] < 0)):
        raise ValueError('invalid ID or anchor')
    for row in data['cable_id']:
        live = row[row >= 0]
        if np.unique(live).size != live.size:
            raise ValueError('duplicate cable identity')
    for index, ids, fixed in _endpoints(data, finite):
        if initialize:
            data['endpoint_id'][index] = ids
            data['endpoint_fixed'][index] = fixed
        elif (not np.array_equal(data['endpoint_id'][index], ids)
              or not np.array_equal(data['endpoint_fixed'][index], fixed)):
            raise ValueError('endpoint mismatch')
    if np.any(data['moving'] & ~data['endpoint_fixed']):
        raise ValueError('moving support must be constrained')


def validate(model, data, *, finite=True):
    """Check exact axes, independent writable rows, identities and support order.

    With ``finite`` (default) every live material arc, node and segment value must also be finite. With
    ``finite=False`` the structure only is checked: a row whose cable diverged (NaN or Inf) passes, so a
    snapshot of the batch can still be read and that row reset (:func:`nonfinite_rows` finds it).
    """
    _check(model, data, False, finite)


def nonfinite_rows(data):
    """``(env,)`` bool: the rows with a live cable whose material arc, node state (``position``,
    ``velocity``) or segment state (``reference_length``, ``mass``, ``momentum``, ``plastic_stretch``,
    ``internal_extension``, ``temperature``, ``length``) holds a NaN or an Inf. Empty slots are not looked
    at; a segment is on the lower of two successive live slots."""
    nodes = np.asarray(data['node_id']) >= 0
    # a live slot with a live slot after it carries a segment
    later = np.flip(np.logical_or.accumulate(np.flip(nodes, -1), axis=-1), -1)
    edges = nodes[..., :-1] & later[..., 1:]
    bad = np.zeros(len(nodes), bool)
    for name in ('arc', *BATCH[5:], 'length'):
        finite = np.isfinite(np.asarray(data[name]))
        if finite.ndim > 3:
            finite = finite.all(axis=tuple(range(3, finite.ndim)))
        live = nodes if name in ('arc', 'position', 'velocity') else edges
        bad |= (live & ~finite).any(axis=(1, 2))
    return bad


# The frame controls of ``cable_step_entry.bind`` (its keyword parameters but ``previous``), in its order. Per node:
# inv_mass and bending_stiffness (env, cable, node), external_force and rest_position (env, cable, node, 3); per
# segment (env, cable, node - 1): the others. This module imports no device toolchain, so a host path that runs
# without one (the cable-rigid link on device "reference") checks the same controls.
CONTROLS = ('inv_mass', 'external_force', 'rest_position', 'stiffness', 'damping', 'bending_stiffness', 'speed',
            'min_length', 'max_length')
_NODE_CONTROLS = ('inv_mass', 'bending_stiffness')
_VECTOR_CONTROLS = ('external_force', 'rest_position')
# controls whose values must be nonnegative; every control must be finite but max_length, which may be +inf
_NONNEGATIVE = ('inv_mass', 'stiffness', 'damping', 'bending_stiffness', 'min_length')


def check_controls(target, controls, *, label='cable Options.controls', kept=None):
    """Check the frame controls ``controls`` for the grid ``target`` before any frame is bound.

    The names are :data:`CONTROLS`. Each value must convert to float32 and broadcast to the shape
    ``cable_step_entry.bind`` writes it into: per node ``(env, cable, node)`` for ``inv_mass`` and
    ``bending_stiffness``, ``(env, cable, node, 3)`` for ``external_force`` and ``rest_position``, per segment
    ``(env, cable, node - 1)`` for the others. Values in float32 must be finite (``max_length`` may be +inf),
    ``inv_mass``, ``stiffness``, ``damping``, ``bending_stiffness`` and ``min_length`` nonnegative, and
    ``min_length <= max_length``.

    Parameters
    ----------
    target : mapping
        The cable grid the controls are bound with; only the shape of ``target['arc']`` is read.
    controls : mapping
        The controls by name, as given.
    label : str
        The start of every message (``errors.options_label``), such as ``'cable Options.controls'``.
    kept : mapping, optional
        The ``min_length`` and ``max_length`` already bound, used for the one of the pair that ``controls`` leaves
        out (a write keeps the controls it does not name); left out, the defaults 0 and +inf.

    Returns
    -------
    dict
        The checked controls as float32 arrays of the shapes above, by name.

    Raises
    ------
    OptionsError
        A control is unknown, does not convert or broadcast, or has a value outside its range; the message
        names the control and the value.
    """
    from neuron_sim.errors import OptionsError

    if 'previous' in controls:
        raise OptionsError(f"{label}: controls['previous'] is resident history, not a control")
    unknown = sorted(set(controls) - set(CONTROLS))
    if unknown:
        raise OptionsError(f'{label}: unknown controls {unknown}; controls are {", ".join(CONTROLS)}')
    node = tuple(np.shape(target['arc']))
    if len(node) != 3:
        raise OptionsError(f'{label}: target arc must be an (env, cable, node) array, got shape {node}')
    segment = (*node[:-1], max(node[-1] - 1, 0))

    def converted(name, value):
        shape = (*node, 3) if name in _VECTOR_CONTROLS else node if name in _NODE_CONTROLS else segment
        try:
            with np.errstate(over='ignore'):
                return np.broadcast_to(np.asarray(value, np.float32), shape)
        except (TypeError, ValueError, OverflowError):
            raise OptionsError(f'{label}: controls[{name!r}] must be float values that broadcast to {shape}, '
                               f'got {value!r}') from None

    values = {}
    for name, value in controls.items():
        array = converted(name, value)
        bad = np.isnan(array) | (np.isinf(array) if name != 'max_length' else np.isneginf(array))
        if name in _NONNEGATIVE:
            bad |= array < 0
        if bad.any():
            rule = 'finite and nonnegative' if name in _NONNEGATIVE else (
                'finite or +inf' if name == 'max_length' else 'finite')
            raise OptionsError(f'{label}: controls[{name!r}] must be {rule} in float32, got '
                               f'{array[bad].flat[0]!r}')
        values[name] = array
    if 'min_length' in values or 'max_length' in values:
        kept = kept or {}
        low = values['min_length'] if 'min_length' in values else converted(
            'min_length', kept.get('min_length', 0))
        high = values['max_length'] if 'max_length' in values else converted(
            'max_length', kept.get('max_length', np.inf))
        wrong = low > high
        if np.any(wrong):
            raise OptionsError(f'{label}: controls min_length must not exceed max_length; got min_length '
                               f'{low[wrong].flat[0]!r} > max_length {high[wrong].flat[0]!r}')
    return values


def refuse_nonfinite_target(wrong, owner='cable target'):
    """Raise ValueError naming the environments ``wrong`` ((env,) bool): rows of a target that hold a NaN or an
    Inf while their last commit is finite, a user error on every device. A row whose commit diverged may be
    held as it is (a grid from ``read``) and is not passed here."""
    wrong = np.asarray(wrong, bool)
    if wrong.any():
        raise ValueError(f'{owner}: environments {np.flatnonzero(wrong).tolist()} hold NaN or Inf '
                         'but their last commit is finite')


def with_rows(values, source, rows):
    """A copy of the mapping ``values`` whose rows ``rows`` ((env,) bool) come from ``source``; arrays without
    one row per environment are kept."""
    result = {}
    for name, value in values.items():
        value = np.array(value, copy=True)
        other = np.asarray(source.get(name, value))
        if value.ndim and other.shape == value.shape and len(value) == len(rows):
            value[rows] = other[rows]
        result[name] = value
    return result


def pack(model, state, *, length, moving=None, **outputs):
    """Copy a cable_batch_state snapshot and optional current-step outputs, without broadcasting."""
    if outputs.keys() - set(SCRATCH):
        raise ValueError('unknown step output')
    model = dimensions(model)
    if state.arc.ndim != 3 or state.arc.shape[1:] != (model.ncable, model.capacity):
        raise ValueError('invalid arc shape for declared capacity')
    source = {name: getattr(state, name) for name in BATCH}
    source.update(length=length, **outputs)
    if moving is not None:
        source['moving'] = moving
    data = {}
    kinds = {'real': state.arc.dtype, 'int': state.node_id.dtype, 'bool': bool}
    for spec in FIELDS:
        if spec.name in source:
            data[spec.name] = source[spec.name].copy(order='C')
        else:
            shape = (len(state.arc), *field_shapes(spec, model)[0])
            data[spec.name] = np.full(shape, spec.zero, kinds[spec.kind])
    _check(model, data, True)
    return data


def unpack(model, data):
    """Independent keyword arguments for cable_batch_state.State; omit scratch."""
    validate(model, data)
    return {name: data[name].copy() for name in BATCH}
