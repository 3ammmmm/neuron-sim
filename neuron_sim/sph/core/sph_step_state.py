"""Field layout of the SPH step state, not a Data extension of its own. All FieldSpec tails exclude the environment.

STATE enters and leaves the step (including any claims/releases). INPUT is
supplied afresh, including boundary sample pairs: regenerate them after particle
motion, slot changes or boundary updates, never carry wall reactions forward.
Only CACHE can survive from an earlier search. Refilter it at every entry;
cell pairs and periodic minimum images are always rebuilt. All diagnostics
refer to the entry, not the returned positions. Never import a reset snapshot's
cache. Material history follows (environment, particle_id, generation), not
the local slot; the cell-list particle_id is only a cell ordering of local slots.

Use fields(batch.FIELDS) with Dimensions as the model for field_shapes. The
shared origin and optional box_size are xyz vectors, cell_size and viscosity
are scalars, eos is linear. Nonperiodic steps leave crossings unchanged and
do not require a box. Only outputs of the selected path are meaningful.
"""

from dataclasses import dataclass, replace

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout import FieldSpec, field_shapes
from neuron_sim.types import Binding

OPERATOR = Operator(
    name="sph_step_state",
    summary="Field layout, sizes and exchange checks of the SPH step state.",
    reference=(),
    kernel=(),
    static=("STAGES", "Dimensions", "STATE", "CACHE", "MODEL_INPUTS", "FLUID_NAMES", "BATCH_NAMES", "PERIODIC_NAMES",
            "BOUNDARY_OUTPUTS", "INPUT", "SCRATCH", "BINDING", "fields", "check_layout", "check_fluid_pairs",
            "check_batch_pairs", "rebuild_mask"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

STAGES = ()


@dataclass(frozen=True)
class Dimensions:
    """Model-only sizes. capacity truncates the cell pairs, never the cached candidates or the periodic pairs."""

    nparticle: int
    capacity: int
    nparam: int = 2
    nboundary: int = 0
    nwall: int = 0
    nboundary_pair: int = 0
    periodic: tuple[bool, bool, bool] = (False, False, False)

    def __post_init__(self):
        for name in ('nparticle', 'capacity', 'nparam', 'nboundary', 'nwall', 'nboundary_pair'):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, np.integer))
                    or not 0 <= value <= np.iinfo(np.int32).max):
                raise ValueError(f'invalid {name}')
            object.__setattr__(self, name, int(value))
        if self.nparam < 2 or (self.nboundary and not self.nwall):
            raise ValueError('expected two material channels and a wall for boundary samples')
        if not self.nboundary and self.nboundary_pair:
            raise ValueError('boundary pairs require samples')
        if len(self.periodic) != 3 or not all(isinstance(flag, (bool, np.bool_)) for flag in self.periodic):
            raise ValueError('expected xyz periodic flags')
        object.__setattr__(self, 'periodic', tuple(self.periodic))

    @property
    def npair(self):
        """Number of unordered particle pairs, ``nparticle * (nparticle - 1) // 2``."""
        return self.nparticle * (self.nparticle - 1) // 2


STATE = ('pos', 'vel', 'mass', 'temperature', 'smoothing_length', 'material_id', 'material_params',
         'particle_id', 'generation', 'valid', 'next_id', 'crossings')
CACHE = ('cache_pos', 'cache_particle_id', 'cache_valid', 'cache_smoothing_length', 'cache_skin',
         'cache_pair', 'cache_generation')
MODEL_INPUTS = ('origin', 'cell_size', 'capacity', 'viscosity', 'eos', 'periodic', 'box_size')
FLUID_NAMES = {'particle_id': 'cell_particle'}
BATCH_NAMES = {'pair_valid': 'cache_pair_valid'}
PERIODIC_NAMES = {'pair': 'periodic_pair', 'pair_valid': 'periodic_pair_valid', 'count': 'degree'}
BOUNDARY_OUTPUTS = ('density_increment', 'boundary_density', 'boundary_pressure', 'boundary_pressure_force',
                    'boundary_viscous_force', 'reaction', 'torque')
_INPUT = (
    ('real', (), 'support skin dt'),
    ('real', ('nparticle', 3), 'external_force'),
    ('real', ('nboundary', 3), 'boundary_pos'),
    ('real', ('nboundary',), 'boundary_mass'),
    ('bool', ('nboundary',), 'boundary_valid'),
    ('int', ('nboundary',), 'wall_id'),
    ('real', ('nwall', 3), 'wall_center wall_vel wall_omega'),
    ('int', ('nboundary_pair', 2), 'boundary_pair'),
    ('bool', ('nboundary_pair',), 'boundary_pair_valid'),
)
_OUTPUT = (
    ('int', ('nparticle', 3), 'cell'),
    ('int', ('nparticle',), 'cell_particle degree'),
    ('int', ('capacity', 2), 'pair'),
    ('bool', ('capacity',), 'pair_valid'),
    ('int', (), 'count'),
    ('bool', (), 'overflow rebuild'),
    ('bool', ('nparticle',), 'bad_mass'),
    ('real', ('capacity', 2, 3), 'pressure_pair viscous_pair'),
    ('real', ('capacity',), 'viscosity_weight'),
    ('real', ('nparticle', 3), 'pressure_force viscous_force total_force'),
    ('real', ('nparticle',), 'density_increment boundary_density boundary_pressure'),
    ('real', ('nparticle', 3), 'boundary_pressure_force boundary_viscous_force'),
    ('real', ('nwall', 3), 'reaction torque'),
    ('real', ('nparticle', 3), 'wrapped_pos'),
    ('int', ('npair', 2), 'periodic_pair'),
    ('bool', ('npair',), 'periodic_pair_valid'),
    ('real', ('npair', 3), 'displacement grad_i'),
    ('real', ('npair', 2, 3), 'pair_force'),
)


def _names(groups):
    return tuple(name for _, _, names in groups for name in names.split())


INPUT = _names(_INPUT)
SCRATCH = ('density', 'pressure', 'force', 'cache_pair_valid', *_names(_OUTPUT))
BINDING = Binding('sph_step_state', STATE + CACHE + INPUT, STATE + CACHE + SCRATCH)
_LOCAL = ('pair', 'cache_pair', 'periodic_pair', 'boundary_pair', 'cell_particle', 'wall_id', 'degree')


def fields(batch_fields):
    """Extend the batch-state FIELDS without importing a reference module into the static layer.

    The cell-list smoothing_length is support (shared within a call), not particle
    smoothing_length. EOS inputs are material_params[..., 0] and [..., 1].
    The boundary stage consumes density as fluid_density. The periodic count maps to degree.
    """
    base = tuple(replace(spec, name='cache_pair_valid', put='cache_pair_valid')
                 if spec.name == 'pair_valid' else spec for spec in batch_fields)
    extra = tuple(FieldSpec(name, shape, kind, 'sph', name, zero=-1 if name in _LOCAL and name != 'degree' else 0)
                  for kind, shape, names in (('int', ('nparticle', 3), 'crossings'), *_INPUT, *_OUTPUT)
                  for name in names.split())
    specs = base + extra
    if sorted(spec.name for spec in specs) != sorted(STATE + CACHE + INPUT + SCRATCH):
        raise ValueError('incomplete or duplicate SPH fields')
    return specs


def check_layout(model, specs, data):
    """Validate an exchange snapshot, including inactive and zero-width tails.

    The time step dt of every environment is finite and nonnegative; dt = 0 holds that
    environment's particles still for the step.
    """
    for spec in specs:
        value = getattr(data, spec.name)
        dtype = {'real': data.dtype, 'bool': bool, 'int': np.int32 if spec.name in _LOCAL else np.int64}[spec.kind]
        if value.shape != (data.nenv, *field_shapes(spec, model)[0]) or value.dtype != dtype:
            raise ValueError(f'invalid {spec.name} shape or dtype')
    if (not np.isfinite(data.support + data.skin).all() or (data.support <= 0).any() or (data.skin < 0).any()):
        raise ValueError('invalid support or skin')
    if bad := np.flatnonzero(~np.isfinite(data.dt) | (data.dt < 0)).tolist():
        raise ValueError(f'invalid SPH dt in environments {bad}: expected a finite nonnegative time step')
    for env, mask in enumerate(data.valid):
        ids = data.particle_id[env, mask]
        if (np.unique(ids).size != ids.size or (ids < 0).any() or (data.generation[env, mask] < 0).any()
                or data.next_id[env] <= ids.max(initial=-1)):
            raise ValueError('invalid particle identity')
    owners = data.wall_id[data.boundary_valid]
    if ((owners < 0) | (owners >= model.nwall)).any():
        raise ValueError('invalid wall_id')
    pairs = data.boundary_pair[data.boundary_pair_valid]
    if (pairs < 0).any() or (pairs >= (model.nparticle, model.nboundary)).any():
        raise ValueError('invalid boundary_pair')


def _inside(pos, pairs, radius):
    delta = pos[pairs[:, 0]] - pos[pairs[:, 1]]
    return np.sum(delta * delta, axis=1) < radius * radius


def _audit_pairs(pos, mask, radius, pairs):
    slots = np.flatnonzero(mask)
    candidates = slots[np.column_stack(np.triu_indices(len(slots), 1))]
    expected = candidates[_inside(pos, candidates, radius)]
    count = len(expected)
    if not np.array_equal(pairs[:count], expected[:len(pairs)]) or (pairs[count:] != -1).any():
        raise ValueError('invalid pair endpoints or padding')
    return count


def check_fluid_pairs(model, entry, result):
    """Audit the cell-pair exchange against the *entry* snapshot, not exit positions.

    This is a host contract check, not a search used to advance the solver.
    Check exact slot provenance even when count, degree or IDs coincide.
    """
    active = entry.valid & np.isfinite(entry.mass) & (entry.mass > 0)
    for env, mask in enumerate(active):
        count = _audit_pairs(entry.pos[env], mask, entry.support[env], result.pair[env])
        if result.count[env] != count or result.overflow[env] != (count > model.capacity):
            raise ValueError('invalid count or overflow')
        if not np.array_equal(result.pair_valid[env], np.arange(model.capacity) < count):
            raise ValueError('invalid pair_valid')


def check_batch_pairs(model, entry, result):
    """Audit cached candidates at build time and their filtered bits at entry."""
    if not np.array_equal(result.rebuild, rebuild_mask(model, entry)):
        raise ValueError('invalid rebuild mask')
    active = entry.valid & np.isfinite(entry.mass) & (entry.mass > 0)
    for env, mask in enumerate(active):
        reference = entry.pos[env] if result.rebuild[env] else entry.cache_pos[env]
        if (not np.array_equal(result.cache_valid[env], mask)
                or not np.array_equal(result.cache_pos[env, mask], reference[mask])
                or not np.array_equal(result.cache_particle_id[env, mask], entry.particle_id[env, mask])
                or not np.array_equal(result.cache_generation[env, mask], entry.generation[env, mask])
                or result.cache_smoothing_length[env] != entry.support[env]
                or result.cache_skin[env] != entry.skin[env]):
            raise ValueError('invalid cache reference')
        pairs = result.cache_pair[env]
        count = _audit_pairs(reference, mask, entry.support[env] + entry.skin[env], pairs)
        valid = _inside(entry.pos[env], pairs[:count], entry.support[env])
        flags = result.cache_pair_valid[env]
        if not np.array_equal(flags[:count], valid) or flags[count:].any():
            raise ValueError('invalid cache_pair_valid')


def rebuild_mask(model, data):
    """Cached candidate invalidation per environment, relative to the build frame.

    A Cartesian cache cannot certify minimum-image neighbors. Boundary-only
    changes do not invalidate fluid candidates; boundary pairs are fresh INPUT.
    """
    if any(model.periodic):
        return np.ones(data.nenv, bool)
    active = data.valid & np.isfinite(data.mass) & (data.mass > 0)
    changed = (data.particle_id != data.cache_particle_id) | (data.generation != data.cache_generation)
    rebuild = np.any((active != data.cache_valid) | (active & changed), axis=1)
    rebuild |= (data.support != data.cache_smoothing_length) | (data.skin != data.cache_skin)
    delta = np.zeros_like(data.pos)
    np.subtract(data.pos, data.cache_pos, out=delta, where=active[..., None])
    distance = np.max(np.linalg.norm(delta, axis=-1), axis=1, initial=0)
    return rebuild | (2 * distance > data.skin)
