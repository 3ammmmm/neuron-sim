"""Cell-sorted SPH advance for Sim: one scene too large for the all-pairs step of ``step_sph``.

The all-pairs step keeps every particle pair and every (particle, boundary sample) pair of an environment, in one
SBUF partition on the simulator and trainium. The cell-sorted step (docs/design/device-scene-size.md, sections
5.10 to 5.12) keeps one padded neighbour list per particle and turns the boundary samples into boundary particles,
so its size grows with the particles, not with their pairs. ``build_sph`` picks it for a scene whose all-pairs
step does not fit; a scene that fits keeps ``step_sph``, unchanged.

Sizes and model values: :class:`Config` (``sph_sorted_step.static.SortedDimensions`` and the viscosity).

What a user sees (:func:`state`, :func:`read_state`, :func:`write`, ``sim.solver('sph')``): today's field names in
slot order. The fluid particles are ``pos``, ``vel``, ``mass``, ``material_params``, ``valid`` and
``external_force``, shape ``(nenv, nparticle, ...)``; the boundary samples are ``boundary_pos``,
``boundary_mass``, ``boundary_valid`` and ``wall_id`` (``(nenv, nboundary, ...)``); ``support``, ``skin``, ``dt``
and the walls ``wall_center``, ``wall_vel``, ``wall_omega`` are inputs. After a step the per-particle
diagnostics (``density``, ``pressure``, the forces, ``bad_mass``, ...) are read the same way; ``overflow`` says
that a list or a block of candidate cells was cut short, ``rebuild`` that the lists were built again. The cache
fields (``order``, ``key``, ``start``, ``neighbor``, ``count``, ``cache_pos``, ``cache_active``) and the optional
pair outputs are given as stored, in cell order.

What the step stores: the fields of ``sph_sorted_step.static.sorted_fields`` under ``sph_<name>``, every per-slot
field in cell order (sorted position ``i`` holds slot ``order[i]``). :func:`store` lays a snapshot out that way and
sorts it once on the host, so the first step finds a valid cache; :func:`load` takes it back to slot order. A write
sorts again and keeps the last diagnostics.

Devices (:func:`advance` declares the step and registers its segment module):

- cpu: :func:`run`, the reference model ``sph_sorted_step.reference.run`` on the stored fields.
- simulator: :func:`build`, the wide kernels of ``sph_wide_step`` at 128 partitions per environment, one
  environment per launch, on the host data.
- trainium: the same stage kernels as one resident program on the device fields, declared as a single step
  extension (:func:`_plan`; ``sph_resident.sorted_program`` builds the same program in a scope of its own);
  :func:`prepare` stores the fields at 128 partitions per environment.

On the simulator and trainium the external force must be the same for every particle of an environment
(:func:`check_device`): the sort of the stage kernels does not carry a force per particle yet. The per-list-slot
pair outputs (``Config.pair_outputs``) run on cpu only: the stage kernels do not write them, and the simulator and
trainium refuse such a Config when it is attached.

Not on this path (refused when attached, with the reason): terms, step variants, term state, the moving frame,
queries and tools that read the all-pairs fields, and the sph-rigid link.
"""

from dataclasses import dataclass, field, replace
from math import isfinite
from types import ModuleType

import numpy as np

from neuron_sim import ops
from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import layout, step_extension
from neuron_sim.runtime.layout import field_shapes
from neuron_sim.sph.core.sph_sorted_step import reference as sorted_reference
from neuron_sim.sph.core.sph_sorted_step import static as sorted_static
from neuron_sim.types import Binding, make_data_class

OPERATOR = Operator(
    name="step_sph_sorted",
    summary="Enable the cell-sorted SPH advance for a scene too large for the all-pairs step, and read or write "
            "its state in slot order.",
    reference=(),
    kernel=(),
    static=(),
    host=("PARTICLES", "SAMPLES", "INPUTS", "WRITABLE", "DIAGNOSTICS", "Config", "segment", "binding", "fields",
          "state", "check_state", "store", "load", "view", "view_fields", "run", "build", "advance", "prepare",
          "check_device", "read_state", "write"),
    device_entry=None,
    status="reference",
    internal=False,
    pattern="host",
)

PARTICLES = ('pos', 'vel', 'mass', 'material_params', 'valid', 'external_force')
"""Per fluid particle fields of the user view, ``(nenv, nparticle, ...)``, slot order."""
SAMPLES = ('boundary_pos', 'boundary_mass', 'boundary_valid', 'wall_id')
"""Per boundary sample fields of the user view, ``(nenv, nboundary, ...)``, sample order."""
INPUTS = ('support', 'skin', 'dt', 'wall_center', 'wall_vel', 'wall_omega')
"""Per environment and per wall inputs of the user view."""
WRITABLE = PARTICLES + SAMPLES + INPUTS
"""Fields :func:`write` takes."""
DIAGNOSTICS = ('density', 'pressure', 'degree', 'pressure_force', 'viscous_force', 'force', 'total_force',
               'density_increment', 'boundary_density', 'boundary_pressure', 'boundary_pressure_force',
               'boundary_viscous_force', 'bad_mass')
"""Per fluid particle outputs of the last step, ``(nenv, nparticle, ...)``, slot order."""
_ENV_OUTPUTS = ('overflow', 'rebuild')
_WALL_OUTPUTS = ('reaction', 'torque')
_CELL = ('order', 'key', 'start', 'neighbor', 'count', 'cache_pos', 'cache_active', 'cache_support', 'cache_skin')
# Per-slot stored fields that follow the sort (cell order); ``order`` maps them back to slots.
_PER_SLOT = ('pos', 'vel', 'mass', 'material_params', 'valid', 'boundary', 'wall', 'external_force',
             *DIAGNOSTICS)
_SEGMENT = 'step_sph_sorted'


@dataclass(frozen=True)
class Config(sorted_static.SortedDimensions):
    """Sizes, cell grid and viscosity of one cell-sorted SPH scene (``ns.sph.SortedConfig``).

    The sizes and grid are those of ``sph_sorted_step.static.SortedDimensions`` (``nparticle`` fluid particles,
    ``nboundary`` boundary samples on ``nwall`` walls, ``neighbors`` list slots per particle, the cell grid
    ``grid_shape`` from ``origin`` with cubes of ``cell_size``, ``nparam`` material channels, ``pair_outputs``);
    ``pair_outputs=True`` runs on cpu only (the stage kernels of the simulator and trainium do not write the
    per-list-slot pair outputs; :func:`check_device` and :func:`advance` refuse it there).
    ``viscosity`` is the fluid's, nonnegative (default 0). ``sources`` is how many blocks of 128 sorted slots
    the stage kernels of the simulator and trainium read as neighbour candidates of one such block
    (``sph_wide_step.static.layout``; None, the default, takes ``min(DEFAULT_SOURCES, rows)``); a block that needs
    more sets ``overflow``. cpu ignores it. ``sph_sorted_step.static.plan`` gives the sizes of a scene;
    ``build_sph`` makes the Config of the scenes it builds, ``sources`` from their initial state.

    Raises
    ------
    ValueError
        A size, the grid, the viscosity or ``sources`` is invalid, or the cells or slots leave the float32-exact
        range.
    """

    viscosity: float = 0.
    sources: int | None = None

    def __post_init__(self):
        super().__post_init__()
        viscosity = float(self.viscosity)
        if not isfinite(viscosity) or viscosity < 0:
            raise ValueError(f'viscosity must be finite and nonnegative, got {self.viscosity!r}')
        object.__setattr__(self, 'viscosity', viscosity)
        sources = self.sources
        if sources is not None:
            if isinstance(sources, (bool, np.bool_)) or not isinstance(sources, (int, np.integer)) or sources < 1:
                raise ValueError(f'sources must be None or a positive integer, got {sources!r}')
            object.__setattr__(self, 'sources', int(sources))


@dataclass(frozen=True, kw_only=True)
class _Advance(step_extension.StepExtension):
    config: Config
    kernel: object = field(default=None, compare=False, repr=False)


# --------------------------------------------------------------------------------------------- layout

def segment(config):
    """Segment name of the advance of ``config``: one per field set (with or without the pair outputs)."""
    return _SEGMENT + ('_pairs' if config.pair_outputs else '')


def _names(config):
    outputs = sorted_static.SORTED_OUTPUT + (sorted_static.SORTED_PAIR_OUTPUTS if config.pair_outputs else ())
    # external_force is per slot and stored in cell order, so a new sort moves it: the advance writes it back.
    return (sorted_static.SORTED_STATE + sorted_static.SORTED_CACHE + sorted_static.SORTED_INPUT,
            sorted_static.SORTED_STATE + sorted_static.SORTED_CACHE + ('external_force',) + outputs)


def binding(config):
    """Binding of the cpu and simulator advance (``sph_`` names).

    Reads the state, cache and inputs; writes the state, cache, ``external_force`` (stored in cell order, so it
    follows a new sort) and outputs.
    """
    reads, writes = _names(config)
    return Binding(segment(config), tuple('sph_' + name for name in reads), tuple('sph_' + name for name in writes))


def fields(config):
    """The stored FieldSpecs of ``config`` (``sph_sorted_step.static.sorted_fields``), named ``sph_<name>``, shapes
    resolved.

    Placements on the device are the wide kernels' (``sph_wide_step``); the specs here keep the contract's.
    """
    specs = []
    for spec in sorted_static.sorted_fields(config):
        name = 'sph_' + spec.name
        specs.append(replace(spec, name=name, put=name, shape=field_shapes(spec, config)[0]))
    return tuple(specs)


def _dtype(spec, dtype):
    return {'real': np.dtype(dtype), 'bool': np.dtype(bool), 'int': np.dtype(np.int32)}[spec.kind]


_Snapshot = make_data_class(WRITABLE)


def state(config, nenv=1, dtype=np.float32):
    """Initial user snapshot of ``config``: every fluid particle valid with unit mass, no boundary sample valid.

    ``support`` is the whole list radius ``sph_sorted_step.static.plan`` makes the cell for (the cell over
    ``1 + max(CELL_MARGIN, 2 x cell_rounding)``, inside ``list_radius_limit``), ``skin`` 0, ``dt`` 1, the first
    material parameter 1. Set the fields, then pass it as ``ns.sph.Options(config, state)``.

    Parameters
    ----------
    config : Config
        Sizes of the scene.
    nenv : int, optional
        Number of environments (default 1); must match the simulation's.
    dtype : dtype, optional
        Floating dtype of the real fields (default float32); must match the simulation's.

    Returns
    -------
    Snapshot
        The fields of ``WRITABLE``, environment axis first.
    """
    if not isinstance(config, Config):
        raise TypeError(f'expected a cell-sorted SPH Config, got {type(config).__name__}')
    dtype = np.dtype(dtype)
    n, b, w = config.nparticle, config.nboundary, config.nwall
    values = dict(pos=np.zeros((nenv, n, 3), dtype), vel=np.zeros((nenv, n, 3), dtype), mass=np.ones((nenv, n), dtype),
                  material_params=np.zeros((nenv, n, config.nparam), dtype), valid=np.ones((nenv, n), bool),
                  external_force=np.zeros((nenv, n, 3), dtype), boundary_pos=np.zeros((nenv, b, 3), dtype),
                  boundary_mass=np.zeros((nenv, b), dtype), boundary_valid=np.zeros((nenv, b), bool),
                  wall_id=np.full((nenv, b), -1, np.int32),
                  support=np.full(nenv, _plan_radius(config), dtype),
                  skin=np.zeros(nenv, dtype), dt=np.ones(nenv, dtype),
                  wall_center=np.zeros((nenv, w, 3), dtype), wall_vel=np.zeros((nenv, w, 3), dtype),
                  wall_omega=np.zeros((nenv, w, 3), dtype))
    values['material_params'][..., 0] = 1
    return _Snapshot(nenv, dtype, **values)


def _plan_radius(config):
    """The list radius ``sph_sorted_step.static.plan`` widens into the cell of ``config``."""
    margin = max(sorted_static.CELL_MARGIN, 2 * sorted_static.cell_rounding(config.grid_shape))
    return config.cell_size / (1 + margin)


def _shapes(config):
    n, b, w, p = config.nparticle, config.nboundary, config.nwall, config.nparam
    return dict(pos=((n, 3), 'real'), vel=((n, 3), 'real'), mass=((n,), 'real'), material_params=((n, p), 'real'),
                valid=((n,), 'bool'), external_force=((n, 3), 'real'), boundary_pos=((b, 3), 'real'),
                boundary_mass=((b,), 'real'), boundary_valid=((b,), 'bool'), wall_id=((b,), 'int'),
                support=((), 'real'), skin=((), 'real'), dt=((), 'real'), wall_center=((w, 3), 'real'),
                wall_vel=((w, 3), 'real'), wall_omega=((w, 3), 'real'))


def check_state(config, snapshot):
    """Validate a user snapshot of ``config``: shapes, dtypes, the inputs and the wall ids.

    Raises
    ------
    ValueError
        A field has another shape or dtype; ``support`` is not positive and finite, ``skin`` not finite and
        nonnegative, or their sum wider than the cell allows; ``dt`` is negative or not finite; a valid sample
        names a wall outside ``0 .. nwall - 1``.
    """
    for name, (tail, kind) in _shapes(config).items():
        value = getattr(snapshot, name)
        dtype = {'real': np.dtype(snapshot.dtype), 'bool': np.dtype(bool), 'int': np.dtype(np.int32)}[kind]
        if not isinstance(value, np.ndarray) or value.shape != (snapshot.nenv, *tail) or value.dtype != dtype:
            raise ValueError(f'invalid {name}: expected shape {(snapshot.nenv, *tail)} and dtype {dtype}, got '
                             f'{getattr(value, "shape", None)} and {getattr(value, "dtype", type(value).__name__)}')
    support, skin, dt = (np.asarray(getattr(snapshot, name), np.float64) for name in ('support', 'skin', 'dt'))
    if not np.isfinite(support).all() or (support <= 0).any() or not np.isfinite(skin).all() or (skin < 0).any():
        raise ValueError('support must be finite and positive and skin finite and nonnegative')
    # The sum in the snapshot's dtype, as reference.build forms it, against the limit build refuses above.
    radius = np.asarray(snapshot.support) + np.asarray(snapshot.skin)
    widest, limit = float(np.max(radius, initial=0)), sorted_static.list_radius_limit(config)
    if widest > limit:
        raise ValueError(f'support + skin ({widest:.6g} m) is wider than the cell of {config.cell_size:.6g} m '
                         f'allows on this grid ({limit:.6g} m with the float32 rounding of the cell coordinates); '
                         'the lists would miss neighbours two cells away')
    if bad := np.flatnonzero(~np.isfinite(dt) | (dt < 0)).tolist():
        raise ValueError(f'invalid SPH dt in environments {bad}: expected a finite nonnegative time step')
    owners = snapshot.wall_id[snapshot.boundary_valid]
    if ((owners < 0) | (owners >= config.nwall)).any():
        raise ValueError(f'a valid boundary sample names a wall outside 0 .. {config.nwall - 1}')


def _slots(config, snapshot):
    """Slot fields (``static.merge``, fluid first) of a user snapshot, with the material and the external force."""
    slots = sorted_static.merge(snapshot.pos, snapshot.vel, snapshot.mass, snapshot.valid,
                                *((snapshot.boundary_pos, snapshot.boundary_mass, snapshot.boundary_valid,
                                   snapshot.wall_id) if config.nboundary else ()))
    nenv, extra = snapshot.nenv, config.nboundary
    pad = np.zeros((nenv, extra, config.nparam), snapshot.material_params.dtype)
    slots['material_params'] = np.concatenate([snapshot.material_params, pad], axis=1)
    # Boundary slots take the first particle's force: a boundary particle never moves, so the value is unused, and a
    # force the same for every particle stays the same at every sorted position (check_device).
    force = snapshot.external_force
    first = force[:, :1] if config.nparticle else np.zeros((nenv, 1, 3), force.dtype)
    slots['external_force'] = np.concatenate([force, np.broadcast_to(first, (nenv, extra, 3))], axis=1)
    return slots


def _to_cells(values, order):
    """``values`` ``(E, S, ...)`` in slot order -> cell order (sorted position ``i`` holds slot ``order[i]``)."""
    values = np.asarray(values)
    index = np.asarray(order, np.int64).reshape(*order.shape, *(1,) * (values.ndim - 2))
    return np.take_along_axis(values, index, axis=1)


def _to_slots(values, order):
    """``values`` ``(E, S, ...)`` in cell order -> slot order."""
    values = np.asarray(values)
    result = np.empty_like(values)
    index = np.asarray(order, np.int64).reshape(*order.shape, *(1,) * (values.ndim - 2))
    np.put_along_axis(result, index, values, axis=1)
    return result


def _widen(config, values):
    """Fluid outputs ``(E, n, ...)`` as slot outputs ``(E, nslot, ...)``, zero for the boundary particles."""
    values = np.asarray(values)
    pad = np.zeros((values.shape[0], config.nboundary, *values.shape[2:]), values.dtype)
    return np.concatenate([values, pad], axis=1)


def _zero_outputs(config, nenv, dtype):
    specs = {spec.name: spec for spec in sorted_static.sorted_fields(config)}
    result = {}
    for name in (*DIAGNOSTICS, *_ENV_OUTPUTS, *_WALL_OUTPUTS):
        spec = specs[name]
        shape = field_shapes(spec, config)[0]
        if name in DIAGNOSTICS:
            shape = (config.nparticle, *shape[1:])
        result[name] = np.zeros((nenv, *shape), _dtype(spec, dtype))
    return result


def store(config, snapshot, outputs=None, device=None):
    """The stored fields (``sph_<name>`` -> array) of a user snapshot, sorted once on the host.

    The slots are sorted by cell and listed (``sph_sorted_step.reference.build``) at ``support + skin``, so the
    first step finds a valid cache. ``outputs`` (the diagnostics of :func:`view`: per particle in slot order,
    ``overflow``, ``rebuild``, ``reaction``, ``torque``) are laid out in the new order; None stores zeros. The pair
    outputs, which belong to the old order, are stored as zeros. ``device`` (``'reference'``, ``'sim'`` or ``'trn'``;
    None checks nothing) adds :func:`check_device`.

    Raises
    ------
    TypeError
        ``config`` is not a :class:`Config`.
    ValueError
        :func:`check_state` or :func:`check_device` refuses the snapshot.
    """
    if not isinstance(config, Config):
        raise TypeError(f'expected a cell-sorted SPH Config, got {type(config).__name__}')
    check_state(config, snapshot)
    check_device(config, snapshot, device)
    nenv, dtype = snapshot.nenv, np.dtype(snapshot.dtype)
    slots = _slots(config, snapshot)
    cache = sorted_reference.build(slots, sorted_reference.active(slots), snapshot.support, snapshot.skin, config)
    values = dict(slots)
    values.update(outputs or _zero_outputs(config, nenv, dtype))
    inputs = {name: getattr(snapshot, name) for name in INPUTS}
    return _pack(config, nenv, dtype, values, inputs, cache, None)


def _pack(config, nenv, dtype, values, inputs, cache, pairs):
    """Stored fields from slot-order values, per-environment inputs and a cache (``reference.Cache``)."""
    specs = {spec.name: spec for spec in sorted_static.sorted_fields(config)}
    order = np.asarray(cache.order)
    stored = {}
    for name in _PER_SLOT:
        value = _widen(config, values[name]) if name in DIAGNOSTICS else values[name]
        stored[name] = _to_cells(value, order)
    cell = dict(order=cache.order, key=cache.key, start=cache.start, neighbor=cache.neighbor, count=cache.count,
                cache_pos=cache.pos, cache_active=cache.active, cache_support=cache.support, cache_skin=cache.skin)
    stored.update(cell)
    stored.update(inputs)
    for name in (*_ENV_OUTPUTS, *_WALL_OUTPUTS):
        stored[name] = values[name]
    if config.pair_outputs:
        for name in sorted_static.SORTED_PAIR_OUTPUTS:
            shape = (nenv, *field_shapes(specs[name], config)[0])
            stored[name] = np.zeros(shape, dtype) if pairs is None else pairs[name]
    result = {}
    for name, spec in specs.items():
        shape = (nenv, *field_shapes(spec, config)[0])
        result['sph_' + name] = np.ascontiguousarray(np.broadcast_to(stored[name], shape), _dtype(spec, dtype))
    return result


def _plain(stored):
    """``{name: array}`` without the ``sph_`` prefix, from a mapping or an object with ``sph_<name>`` attributes."""
    if isinstance(stored, dict):
        return {name.removeprefix('sph_'): value for name, value in stored.items()}
    names = (sorted_static.SORTED_STATE + sorted_static.SORTED_CACHE + sorted_static.SORTED_INPUT
             + sorted_static.SORTED_OUTPUT + sorted_static.SORTED_PAIR_OUTPUTS)
    return {name: getattr(stored, 'sph_' + name) for name in names if hasattr(stored, 'sph_' + name)}


def load(config, stored):
    """``(slots, cache)`` of stored fields: every per-slot field in slot order, and the ``reference.Cache``."""
    values = _plain(stored)
    order = np.asarray(values['order'], np.int64)
    slots = {name: _to_slots(values[name], order) for name in _PER_SLOT}
    cache = sorted_reference.Cache(values['order'], values['key'], values['start'], values['neighbor'],
                                   values['count'], values['cache_pos'], values['cache_active'],
                                   values['cache_support'], values['cache_skin'])
    return slots, cache


def view(config, stored):
    """The user view of stored fields: ``{name: array}`` of ``WRITABLE``, ``DIAGNOSTICS``, the per-environment and
    wall outputs, and the cache and pair fields as stored (cell order).

    An invalid boundary sample reads back ``wall_id`` -1, whatever wall it was given (``static.merge`` stores no
    wall for it).
    """
    values = _plain(stored)
    slots, _ = load(config, values)
    n = config.nparticle
    result = {name: slots[name][:, :n] for name in PARTICLES + DIAGNOSTICS}
    result.update(boundary_pos=slots['pos'][:, n:], boundary_mass=slots['mass'][:, n:],
                  boundary_valid=slots['valid'][:, n:], wall_id=slots['wall'][:, n:])
    result.update({name: values[name] for name in INPUTS + _ENV_OUTPUTS + _WALL_OUTPUTS + _CELL})
    if config.pair_outputs:
        result.update({name: values[name] for name in sorted_static.SORTED_PAIR_OUTPUTS})
    return {name: np.array(value) for name, value in result.items()}


def view_fields(config, dtype=np.float32):
    """``{name: (tail, dtype)}`` of every field of :func:`view`, without the environment axis."""
    kinds = {'real': np.dtype(dtype), 'bool': np.dtype(bool), 'int': np.dtype(np.int32)}
    result = {name: (tail, kinds[kind]) for name, (tail, kind) in _shapes(config).items()}
    names = DIAGNOSTICS + _ENV_OUTPUTS + _WALL_OUTPUTS + _CELL
    names += sorted_static.SORTED_PAIR_OUTPUTS if config.pair_outputs else ()
    for spec in sorted_static.sorted_fields(config):
        if spec.name in names:
            tail = field_shapes(spec, config)[0]
            if spec.name in DIAGNOSTICS:
                tail = (config.nparticle, *tail[1:])
            result[spec.name] = (tail, _dtype(spec, dtype))
    return result


def _snapshot(nenv, dtype, values):
    return _Snapshot(nenv, dtype, **{name: values[name] for name in WRITABLE})


# --------------------------------------------------------------------------------------------- the step

def _config(model):
    for item in step_extension.declarations(model):
        if isinstance(item, (_Advance, _Resident)):
            return item.config
    raise ValueError('the cell-sorted SPH advance is not enabled')


def run(model, data):
    """One cell-sorted step on the stored fields: ``sph_sorted_step.reference.run``, then the new cell order.

    The reference device's step (cpu). The cache stored by the last step (or by :func:`store`) is kept until a slot
    moves more than half the skin or the active set, support or skin changes (``reference.rebuild_mask``).
    """
    config = _config(model)
    values = _plain(data)
    slots, cache = load(config, values)
    n = config.nparticle
    entry = dict(pos=slots['pos'][:, :n], vel=slots['vel'][:, :n], mass=slots['mass'][:, :n],
                 valid=slots['valid'][:, :n], material_params=slots['material_params'][:, :n],
                 external_force=slots['external_force'][:, :n], dt=values['dt'])
    if config.nboundary:
        entry.update(boundary_pos=slots['pos'][:, n:], boundary_mass=slots['mass'][:, n:],
                     boundary_valid=slots['valid'][:, n:], wall_id=slots['wall'][:, n:],
                     **{name: values[name] for name in ('wall_center', 'wall_vel', 'wall_omega')})
    result = sorted_reference.run(config, entry, values['support'], values['skin'], config.viscosity, cache)
    moved = dict(slots)
    moved['pos'] = np.concatenate([result['pos'], slots['pos'][:, n:]], axis=1)
    moved['vel'] = np.concatenate([result['vel'], slots['vel'][:, n:]], axis=1)
    moved.update({name: result[name] for name in DIAGNOSTICS})
    moved.update(overflow=result['overflow'], rebuild=result['rebuild'])
    walls = config.nwall if config.nboundary else 0
    for name in _WALL_OUTPUTS:
        moved[name] = result[name] if walls else np.zeros_like(values[name])
    inputs = {name: values[name] for name in INPUTS}
    pairs = {name: result[name] for name in sorted_static.SORTED_PAIR_OUTPUTS} if config.pair_outputs else None
    stored = _pack(config, data.nenv, data.dtype, moved, inputs, result['cache'], pairs)
    writes = binding(config).writes
    return data.replace(**{name: value for name, value in stored.items() if name in writes})


# Stage kernels of the simulator and trainium (``sph_wide_step``): one environment over 128 partitions.

def _kernels(model, config):
    """The ``sph_wide_step.kernel`` kernels of ``config``, one per stage in ``STAGES`` order, built once per model.

    Needs the NKI toolchain (devices simulator and trainium only).
    """
    return model.cache((__name__, 'wide', config), lambda: _wide_kernels(config))


def _run_stages(config, kernels, data, launch):
    """Run the stage kernels in order on host ``data`` (``sph_<name>`` fields), one environment per pass.

    Each input port reads the field of its name, laid out by the kernel's placement (``Kernel.placement``:
    ``layout.Placement.spread``), or the output of an earlier stage of the same pass (the scratch tables and the
    fields an earlier stage wrote), as the resident program's values do on the chip. The fields the binding writes
    are joined back (``Placement.join``) from the last stage that wrote them; a written field no stage writes
    (``reaction`` and ``torque`` of a scene without boundary particles) keeps its value.
    """
    if data.dtype != np.float32:
        raise TypeError('kernel simulation requires float32 Data')
    writes = binding(config).writes
    chunks = {name: [] for name in writes}
    for env in range(data.nenv):
        values, placements = {}, {}
        for kernel in kernels:
            args = []
            for port, shape, dtype in zip(kernel.reads, kernel.shapes, kernel.input_dtypes, strict=True):
                if port not in values:
                    host = np.asarray(getattr(data, 'sph_' + port)[env:env + 1]).astype(dtype)
                    values[port] = kernel.placement(port).spread(host)
                args.append(np.ascontiguousarray(values[port], dtype).reshape(shape))
            outputs = launch(kernel, *args)
            if not isinstance(outputs, tuple):
                outputs = (outputs,)
            for port, array in zip(kernel.writes, outputs, strict=True):
                values[port], placements[port] = np.asarray(array), kernel.placement(port)
        for name in writes:
            port, host = name.removeprefix('sph_'), getattr(data, name)
            if port in placements:
                joined = placements[port].join(values[port], 1, host.shape[1:])
            else:
                joined = host[env:env + 1]
            chunks[name].append(np.asarray(joined).astype(host.dtype, copy=False))
    return data.replace(**{name: np.concatenate(parts) if parts else getattr(data, name).copy()
                           for name, parts in chunks.items()})


def build(model, G=1):
    """The simulator step: a ``conv.LocalPlan`` that launches the stage kernels of ``sph_wide_step`` in order.

    The same kernels as the trainium program (:func:`_plan`), one environment per launch at 128 partitions per
    environment (:func:`_run_stages`); ``G`` must be 1.
    """
    from neuron_sim.runtime.conv import LocalPlan

    if G != 1:
        raise ValueError('the cell-sorted SPH step keeps one environment over 128 partitions; expected G=1')
    config = _config(model)
    kernels = _kernels(model, config)
    return LocalPlan(lambda data, launch: _run_stages(config, kernels, data, launch))


@dataclass(frozen=True, kw_only=True)
class _Resident(step_extension.StepExtension):
    """The trainium advance of the cell-sorted step: one resident program over the stage kernels (``kernels``)."""

    config: Config
    kernels: tuple = field(default=(), compare=False, repr=False)


def _wide_kernels(config):
    """The ``sph_wide_step.kernel`` kernels of ``config``, one per stage in ``STAGES`` order (NKI toolchain)."""
    from neuron_sim.sph.core.sph_wide_step import kernel as wide

    return tuple(wide.build(config, stage, config.viscosity, config.sources) for stage in wide.STAGES)


_RULE_TILE = ('nslot', 'nstart')


def _wide_fields(specs, kernels):
    """``specs`` (:func:`fields`) as the stage kernels store them.

    Each field takes the tile and fill of the kernel ports that read or write it (``Kernel.port_tiles`` and
    ``port_fills``); a field no port touches (the walls of a scene without boundary particles) is ``"wide"`` per
    slot or cell and ``"replicated"`` otherwise. The scratch tables between the stages are not fields: they are
    private values of the resident program (:func:`_plan`).

    Raises
    ------
    ValueError
        Two stages lay out one port differently.
    """
    tiles, fills = {}, {}
    for kernel in kernels:
        for port in kernel.reads + kernel.writes:
            placement = kernel.placement(port)
            if tiles.setdefault(port, placement.tile) != placement.tile:
                raise ValueError(f'the wide SPH stages lay out {port} as {tiles[port]!r} and {placement.tile!r}')
            if fills.setdefault(port, placement.fill) != placement.fill:
                raise ValueError(f'the wide SPH stages pad {port} with {fills[port]!r} and {placement.fill!r}')
    contract = {spec.name: spec for spec in sorted_static.sorted_fields(kernels[0].layout.dims)}
    result = []
    for spec in specs:
        port = spec.name.removeprefix('sph_')
        rule = 'wide' if contract[port].shape and contract[port].shape[0] in _RULE_TILE else 'replicated'
        tile = tiles.get(port, rule)
        result.append(replace(spec, tile=tile, tile_fill=fills.get(port) if tile == 'wide' else None))
    return tuple(result)


def _plan(config, kernels):
    """``(reads, writes, plan)``: the resident program of the stage kernels as one ``resident_plan.Plan``.

    The stages run in ``kernels`` order. A stage reads a contract field (``sph_sorted_step.static.sorted_fields``, by
    its unprefixed name) from the stored field until an earlier stage wrote it, then that stage's value; ``reads`` are
    the contract fields read before any stage writes them, the plan's inputs. ``writes`` are the contract fields
    some stage writes; the plan commits the last stage's value of each. The scratch tables
    (``sph_wide_step.static.SCRATCH``) are private values (``resident_plan.Tensor`` of
    ``static.scratch_shapes`` with the kernel's placement, declared as each stage's ``auxiliary`` ports), never
    stored fields.

    Raises
    ------
    ValueError
        A stage reads a scratch table no earlier stage wrote, or has a port that is neither a contract field nor a
        scratch table.
    """
    from neuron_sim.runtime import resident_plan as resident
    from neuron_sim.sph.core.sph_wide_step import static as wide_static

    contract = {spec.name for spec in sorted_static.sorted_fields(config)}
    shapes = wide_static.scratch_shapes(kernels[0].layout)
    scratch = {}

    def tensor(kernel, port):
        if port not in scratch:
            tail, dtype = shapes[port]
            dtype = np.float32 if np.dtype(dtype) == np.float32 else np.int32
            scratch[port] = resident.Tensor(tuple(tail), dtype, kernel.placement(port))
        return scratch[port]

    current, roots, values, stages = {}, [], {}, []
    for kernel in kernels:
        name = kernel.segment.removeprefix('sph_wide_')
        auxiliary = {}
        for port in kernel.reads:
            if port in shapes:
                if port not in current:
                    raise ValueError(f'{name}: reads the scratch table {port} before any stage writes it')
                auxiliary[port] = scratch[port]
            elif port not in contract:
                raise ValueError(f'{name}: port {port} is neither a contract field nor a scratch table')
            elif port not in current:
                current[port] = port
                roots.append(port)
        outputs = {port: f'{name}_{port}' for port in kernel.writes}
        for port, local in outputs.items():
            if port in shapes:
                values[local] = auxiliary[port] = tensor(kernel, port)
            elif port in contract:
                values[local] = port
            else:
                raise ValueError(f'{name}: port {port} is neither a contract field nor a scratch table')
        stages.append(resident.Stage(name, kernel, {port: current[port] for port in kernel.reads}, outputs,
                                     auxiliary=auxiliary))
        current.update(outputs)
    commits = {port: local for port, local in current.items() if port in contract and local != port}
    plan = resident.Plan({port: port for port in roots}, values, tuple(stages), commits)
    return tuple(roots), tuple(commits), plan


def _build_resident(model, G=1):
    """The ``build_resident`` of the trainium advance: :func:`_plan` of the declared config and kernels."""
    if G != 1:
        raise ValueError('expected G=1 for the resident cell-sorted SPH step')
    item = next((item for item in step_extension.declarations(model) if isinstance(item, _Resident)), None)
    if item is None:
        raise ValueError('the cell-sorted SPH advance is not enabled')
    return _plan(item.config, item.kernels)[2]


def _resident(config, kernels):
    """The trainium advance: one step extension whose ``build_resident`` gives the program of all the stages.

    One extension, not one per stage: the sort and the force stage both write ``pos`` and ``vel``, and two
    extensions may not commit one field. Its binding reads and writes the contract fields of :func:`_plan`,
    stored under ``sph_<port>``; it declares every field of :func:`fields` as the kernels lay them out
    (:func:`_wide_fields`). The segment is ``step_sph_sorted_wide_1`` when the force stage reads walls (the scene
    has boundary particles), else ``step_sph_sorted_wide_0``; scenes of other sizes share its module, which
    finds the kernels on the model's declaration.
    """
    reads, writes, _ = _plan(config, kernels)
    name = f'{segment(config)}_wide_{int(bool(config.nboundary and config.nwall))}'
    link = Binding(name, reads, writes)
    ports = tuple(dict.fromkeys(reads + writes))
    item = _Resident(link, 'advance', _wide_fields(fields(config), kernels), exclusive='sph',
                     stored_as=tuple((port, 'sph_' + port) for port in ports), config=config, kernels=kernels)
    module = ModuleType(ops.label(name, 'kernel'))
    module.BINDING, module.build_resident = link, _build_resident
    registered = ops.provide(name, 'kernel', module)
    if registered.BINDING != link or getattr(registered, 'build_resident', None) is not _build_resident:
        raise RuntimeError(f'conflicting implementation: {ops.label(name, "kernel")}')
    return item


def advance(config, device, kernels=None):
    """The step extensions of the cell-sorted advance of ``config`` on ``device``, its segment module registered.

    - ``'reference'`` (cpu): one advance with :func:`binding`, whose ``reference`` module runs :func:`run`.
    - ``'sim'``: the same advance, whose ``kernel`` module builds :func:`build` (the stage kernels, launched on
      the host data).
    - ``'trn'``: one resident advance over the stage kernels (:func:`_resident`); the model must store its
      fields at 128 partitions per environment (:func:`prepare`). ``kernels`` (the stage kernels in ``STAGES``
      order) defaults to building them (NKI toolchain).

    Raises
    ------
    ValueError
        An unknown device, or ``config.pair_outputs`` on ``'sim'`` or ``'trn'`` (:func:`_check_pair_outputs`).
    RuntimeError
        Another module is registered for the segment.
    """
    _check_pair_outputs(config, device)
    if device == 'trn':
        return (_resident(config, _wide_kernels(config) if kernels is None else tuple(kernels)),)
    if device not in ('reference', 'sim'):
        raise ValueError(f"unknown device {device!r}; expected 'reference', 'sim' or 'trn'")
    link = binding(config)
    role, entry = ('reference', 'run') if device == 'reference' else ('kernel', 'build')
    module = ModuleType(ops.label(link.segment, role))
    module.BINDING = link
    setattr(module, entry, run if device == 'reference' else build)
    registered = ops.provide(link.segment, role, module)
    if registered.BINDING != link or getattr(registered, entry, None) is not getattr(module, entry):
        raise RuntimeError(f'conflicting implementation: {ops.label(link.segment, role)}')
    return (_Advance(link, 'advance', fields(config), exclusive='sph', config=config),)


def prepare(model, device):
    """``model`` storing its fields at the 128 partitions per environment of the stage kernels, on trainium.

    The simulator and cpu run on host data and return ``model`` itself.

    Raises
    ------
    ValueError
        The model already stores its fields with another P > 1, chosen for another topic's kernels.
    """
    from neuron_sim.sph.core.sph_wide_step import static as wide_static

    if device != 'trn':
        return model
    stored = layout.partitions(model)
    if stored not in (1, wide_static.PARTITIONS):
        raise ValueError(f'the cell-sorted SPH step spans {wide_static.PARTITIONS} partitions per environment, but '
                         f'the model already stores its fields with {stored}, chosen for another topic; one model '
                         'stores one P')
    return layout.with_partitions(model, wide_static.PARTITIONS)


def _check_pair_outputs(config, device):
    """Refuse ``config.pair_outputs`` on the simulator and trainium: the stage kernels do not write them."""
    if device in ('sim', 'trn') and config.pair_outputs:
        raise ValueError(f'the cell-sorted SPH step on {device!r} does not write the per-list-slot pair outputs; '
                         'pair_outputs=True runs on cpu only')


def check_device(config, snapshot, device):
    """Refuse a snapshot the stage kernels of ``device`` would step differently from the reference.

    The sort of the stage kernels moves the state to the new cell order, but not ``external_force``, which the force
    stage reads by sorted position. :func:`store` pads the boundary slots with the first particle's force, so a
    force the same for every particle of an environment (gravity) is the same at every position whatever the order.
    On the simulator and trainium a force that differs between particles is refused; cpu takes any (its advance
    writes ``external_force`` back in the new order, :func:`binding`). The stage kernels do not write the
    per-list-slot pair outputs either, so ``config.pair_outputs`` is refused there too.

    Raises
    ------
    ValueError
        ``device`` is ``'sim'`` or ``'trn'`` and the particles of an environment have different external forces,
        or ``config.pair_outputs`` is set.
    """
    _check_pair_outputs(config, device)
    if device not in ('sim', 'trn') or not config.nparticle:
        return
    force = np.asarray(snapshot.external_force)
    if bad := np.flatnonzero(~(force == force[:, :1]).all(axis=(1, 2))).tolist():
        raise ValueError(f'environments {bad}: the cell-sorted SPH step on {device!r} takes one external force for '
                         'every particle of an environment (its sort does not carry a force per particle yet); '
                         'run per-particle forces on cpu or with a scene the all-pairs step fits')


def read_state(sim):
    """The user view of the current state (:func:`view`): copies, slot order, every environment."""
    config = _config(sim._model)
    return view(config, step_extension.read_state(sim, 'sph'))


def write(sim, **updates):
    """Replace fields of ``WRITABLE`` for the whole batch, all or nothing, then sort the slots again.

    The new state is sorted and listed on the host (:func:`store`), so the next step starts from a fresh cache; the
    diagnostics of the last step are kept, laid out in the new order.

    Raises
    ------
    ValueError
        A name is not in ``WRITABLE``, or :func:`check_state` or :func:`check_device` refuses the new state.
    """
    from neuron_sim.runtime import attach

    config = _config(sim._model)
    if unknown := sorted(updates.keys() - set(WRITABLE)):
        raise ValueError(f'not writable cell-sorted SPH fields: {unknown}; writable: {", ".join(WRITABLE)}')
    current = read_state(sim)
    nenv, dtype = sim._data.nenv, np.dtype(sim._data.dtype)
    snapshot = _snapshot(nenv, dtype, current).replace(**updates)
    outputs = {name: current[name] for name in (*DIAGNOSTICS, *_ENV_OUTPUTS, *_WALL_OUTPUTS)}
    stored = store(config, snapshot, outputs, sim._device)
    names = step_extension.qualified_names(sim, 'sph')
    attach.write_state(sim, **{names.get(name, name): value for name, value in stored.items()})

