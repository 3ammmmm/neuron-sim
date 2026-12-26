"""Shared tetrahedral mesh and material table, and the environment-first FEM state record.

Indices in tets and material_index are local slots, never stable IDs. Model
slots have complete geometry even when no environment enables an element.
FEM batch snapshots expand this mesh; remeshing/reordering belongs to restore.
parameters rows are (lambda, mu, branch_lambda, branch_mu, tau) for Maxwell
or (bulk, shear, yield_stress, hardening, unused) for J2. History belongs to
each element, not to the shared material. Temperature is carried unchanged.

TERM_FIELDS is the state of the terms and step options of ``ns.fem.Options``. It is not part
of FemData: the advance declares it only when a selected term or option uses it, with the
initial values of term_initial. external_force (env, node, 3) is the load the next elastic
advance adds to the consistent body load and then sets to zero; the other fields belong to
the term or option that reads them. The model sizes nfem_cavity, nfem_pair and nfem_branch are 0
unless a selected term sets them. They have their own names so they never meet a size of the
base model (a loaded model already has npair, its predefined geom pairs).
"""

from types import MappingProxyType

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout import FIELDS as _LAYOUT_FIELDS, FieldSpec, field_shapes
from neuron_sim.types import Binding, make_data_class

OPERATOR = Operator(
    name="fem_step_state",
    summary="Shared tetrahedral mesh and material table with the per-environment FEM state fields.",
    reference=(),
    kernel=(),
    static=("STAGES", "MOTION", "HISTORY", "STATE", "ELASTIC", "AXES", "MODEL_FIELDS", "FIELDS", "TERM_FIELDS",
            "FemData", "ACCUMULATED", "BINDING", "HISTORY_BINDING", "READ_ONLY", "SCRATCH", "validate",
            "elastic_inputs", "term_initial", "elastic_outputs", "batch_fields", "batch_dt", "batch_outputs"),
    host=(),
    device_entry=None,
    status="chip",
    internal=False,
)

STAGES = ()
MOTION = ('position', 'velocity')
HISTORY = ('history', 'plastic_strain', 'equivalent_plastic_strain')
STATE = MOTION + ('temperature',) + HISTORY
ELASTIC = ('lame_lambda', 'lame_mu', 'bulk', 'shear')
_SIZES = dict(node='nnode', element='ntet', material='nmaterial', corner=4, parameter=5, xyz=3, row=3, column=3,
              cavity='nfem_cavity', pair='nfem_pair', branch='nfem_branch')
_GROUPS = (
    ('model', 'int', 'node', 'node_id source_id'),
    ('model', 'real', 'node xyz', 'reference'),
    ('model', 'int', 'element corner', 'tets'),
    ('model', 'int', 'element', 'element_id material_index material_id'),
    ('model', 'int', 'material', 'material_key'),
    ('model', 'real', 'material', 'lame_lambda lame_mu bulk shear'),
    ('model', 'bool', 'material', 'plastic'),
    ('model', 'real', 'material parameter', 'parameters'),
    ('data', 'int', '', 'env_id'),
    ('data', 'bool', 'node', 'fixed'),
    ('data', 'bool', 'element', 'valid'),
    ('data', 'real', 'element', 'density equivalent_plastic_strain element_mass'),
    ('data', 'real', 'node', 'temperature dt inv_mass nodal_mass'),
    ('data', 'real', 'node xyz', 'position velocity acceleration nodal_load internal_force total_force reaction'),
    ('data', 'real', 'element row column', 'history plastic_strain stress strain second_piola first_piola'),
    ('data', 'real', 'element corner xyz', 'elastic_force viscous_force element_force element_load'),
    ('term', 'real', 'node xyz', 'external_force target_position'),
    ('term', 'bool', 'node xyz', 'constrained'),
    ('term', 'real', 'element', 'activation fiber_ctrl element_pressure previous_equivalent_plastic_strain'),
    ('term', 'real', 'element row column', 'creep_strain relaxation_strain'),
    ('term', 'real', 'element branch row column', 'relaxation_history'),
    ('term', 'real', 'node', 'enthalpy pending_heat'),
    ('term', 'real', 'cavity', 'gas_energy gas_volume'),
    ('term', 'real', 'pair', 'interface_opening interface_damage'),
    ('term', 'real', '', 'remaining_dt clock_time pending_dt next_thermal_time'),
)
AXES = MappingProxyType({name: (() if owner == 'model' else ('env',)) + tuple(axes.split())
                         for owner, _, axes, names in _GROUPS for name in names.split()})


def _specs(owner):
    return tuple(FieldSpec(name, tuple(_SIZES[axis] for axis in axes.split()), kind, 'fem', name,
                           zero=-1 if kind == 'int' else 0)
                 for group, kind, axes, names in _GROUPS if group == owner for name in names.split())


MODEL_FIELDS = _specs('model')
FIELDS = _specs('data')
TERM_FIELDS = _specs('term')
# The step extension refuses a state field that shares a name with a simulation field (Sim.attach raises).
_CLASH = sorted({spec.name for spec in FIELDS + TERM_FIELDS} & {spec.name for spec in _LAYOUT_FIELDS})
if _CLASH:
    raise ImportError(f'FEM state fields clash with simulation fields: {_CLASH}')
FemData = make_data_class(spec.name for spec in FIELDS)
FemData.__doc__ = ('Environment-first FEM state record of ``ns.fem.Options(state=...)``: one array per spec of '
                   '``FIELDS``.\n\nParameters\n----------\nnenv : int\n    Number of environments.\n'
                   'dtype : dtype\n    Floating dtype of the real fields.\n'
                   + ''.join(f'{spec.name} : ndarray\n    {spec.kind} array of axes ({", ".join(AXES[spec.name])}).\n'
                             for spec in FIELDS))
ACCUMULATED = ('nodal_mass', 'nodal_load', 'internal_force')
_COMMON = MOTION + ('valid', 'fixed', 'dt')
BINDING = Binding('fem_step_state', _COMMON + ('density', 'acceleration'),
                  MOTION + ('strain', 'second_piola', 'first_piola', 'elastic_force', 'viscous_force',
                            'element_mass', 'element_load', 'inv_mass', *ACCUMULATED, 'total_force', 'reaction'))
HISTORY_BINDING = Binding('fem_history_step', _COMMON + HISTORY + ('inv_mass',),
                          MOTION + HISTORY + ('stress', 'element_force', 'internal_force'))
READ_ONLY = ('env_id', 'valid', 'fixed', 'dt', 'density', 'acceleration')
SCRATCH = tuple(spec.name for spec in FIELDS if spec.name not in STATE + READ_ONLY + ('inv_mass',))


def _check_fields(obj, specs, model, dtype, prefix):
    for spec in specs:
        value = getattr(obj, spec.name, None)
        if not isinstance(value, np.ndarray) or value.shape != prefix + field_shapes(spec, model)[0]:
            raise ValueError(f'invalid or missing {spec.name}')
        if not {'real': value.dtype == dtype, 'bool': value.dtype == bool, 'int': value.dtype.kind == 'i'}[spec.kind]:
            raise TypeError(f'invalid dtype: {spec.name}')


def validate(model, data):
    """Check the logical (unpadded) batch before gathering any indexed fields."""
    _check_fields(model, MODEL_FIELDS, model, data.dtype, ())
    _check_fields(data, FIELDS, model, data.dtype, (data.nenv,))
    for ids in (model.node_id, model.element_id, model.material_key, data.env_id):
        if np.any(ids < 0) or np.unique(ids).size != ids.size:
            raise ValueError('missing or duplicate identity')
    roots = {key: slot for slot, key in enumerate(model.node_id) if key == model.source_id[slot]}
    for slot, key in enumerate(model.source_id):
        if key not in roots or not np.array_equal(model.reference[slot], model.reference[roots[key]]):
            raise ValueError('invalid source_id')
    for indices, limit in ((model.tets, model.nnode), (model.material_index, model.nmaterial)):
        if np.any(indices < 0) or np.any(indices >= limit):
            raise ValueError('slot index out of bounds')
    corners = model.reference[model.tets]
    edges = corners[:, 1:] - corners[:, :1]
    volume6 = np.sum(edges[:, 0] * np.cross(edges[:, 1], edges[:, 2]), axis=-1)
    if not np.isfinite(volume6).all() or np.any(volume6 == 0):
        raise ValueError('invalid reference tetrahedron')
    if not np.array_equal(model.material_key[model.material_index], model.material_id):
        raise ValueError('material identity mismatch')
    _check_dt(data)
    _check_history(data, tuple(spec.name for spec in FIELDS))


def _check_dt(data):
    """Refuse a negative or non-finite ``dt``: the elastic advance would move the nodes by it, backward or to NaN.

    A zero ``dt`` (either sign) holds the node, as ``fem_nodal_step`` says.
    """
    if not np.isfinite(data.dt).all() or np.any(data.dt < 0):
        raise ValueError('expected finite nonnegative dt: the FEM dt must be finite and nonnegative')


def _check_history(data, names):
    for name in HISTORY:
        value = getattr(data, name)
        if not value.flags.c_contiguous or any(np.shares_memory(value, getattr(data, other))
                                               for other in names if other != name):
            raise ValueError(f'aliased or non-dense history: {name}')


def elastic_inputs(model, data):
    validate(model, data)
    return dict(reference=model.reference, tets=model.tets,
                **{name: getattr(model, name)[model.material_index] for name in ELASTIC},
                **{name: getattr(data, name) for name in BINDING.reads})


def term_initial(model, data, **values):
    """Initial TERM_FIELDS arrays: each given value broadcast to its field's (env, ...) shape, else zero.

    ``model`` carries the term sizes; ``data`` gives nenv and the real dtype.
    """
    unknown = sorted(set(values) - {spec.name for spec in TERM_FIELDS})
    if unknown:
        raise ValueError(f'unknown term fields: {", ".join(unknown)}')
    arrays = {}
    for spec in TERM_FIELDS:
        shape = (data.nenv, *field_shapes(spec, model)[0])
        dtype = np.bool_ if spec.kind == 'bool' else data.dtype
        value = np.asarray(values.get(spec.name, spec.zero), dtype=dtype)
        arrays[spec.name] = np.array(np.broadcast_to(value, shape))
    return arrays


def _commit(data, binding, values):
    updates = {}
    for name in binding.writes:
        value = values[name]
        if value.shape != getattr(data, name).shape or value.dtype != data.dtype:
            raise ValueError(f'invalid output: {name}')
        updates[name] = value.copy()
    for name in HISTORY:
        if name not in updates:
            updates[name] = getattr(data, name).copy()
    return data.replace(**updates)


def elastic_outputs(data, step):
    """Replace scratch, never add prior forces or feed support reaction into motion."""
    values = dict(strain=step.strain, second_piola=step.second_piola, first_piola=step.first_piola,
                  elastic_force=step.elastic_force, viscous_force=step.viscous.element_force, reaction=step.reaction,
                  **step.nodal._asdict())
    values.update({name: getattr(step.mass_load, name) for name in ('element_mass', 'element_load', 'inv_mass',
                                                                  'nodal_mass', 'nodal_load')})
    return _commit(data, BINDING, values)


def _snapshot(model, data):
    validate(model, data)
    values = {name: getattr(data, name) for name in ('env_id', 'fixed', 'inv_mass', *STATE)}
    for name in ('node_id', 'source_id', 'reference', 'tets', 'material_id', 'plastic', 'parameters'):
        value = getattr(model, name)
        if name in ('plastic', 'parameters'):
            value = value[model.material_index]
        values[name] = np.broadcast_to(value, (data.nenv, *value.shape))
    values['element_id'] = np.where(data.valid, model.element_id, -1)
    return values


def batch_fields(model, data):
    """Private FEM batch snapshot fields. A disabled element becomes an unused (-1) slot."""
    return {name: value.copy() for name, value in _snapshot(model, data).items()}


def batch_dt(data):
    """The FEM batch snapshot takes a single scalar rather than the elastic step's per-node timestep."""
    if data.dt.size and not np.all(data.dt == data.dt.flat[0]):
        raise ValueError('expected uniform dt')
    return data.dt.flat[0] if data.dt.size else 0


def batch_outputs(model, data, step):
    """Only accept history in the same environment, corner and material order.

    A carried real field compares NaN equal to NaN: a diverged row keeps its NaN temperature (the
    history step carries temperature unchanged) and must not refuse the other environments.
    """
    snapshot = _snapshot(model, data)
    _check_history(step.state, snapshot)
    for name, expected in snapshot.items():
        if name not in HISTORY_BINDING.writes and not np.array_equal(
                getattr(step.state, name), expected, equal_nan=expected.dtype.kind == 'f'):
            raise ValueError(f'incompatible snapshot: {name}')
    values = {name: getattr(step.state, name) for name in MOTION + HISTORY}
    values.update(stress=step.stress, element_force=step.element_force, internal_force=step.nodal_force)
    return _commit(data, HISTORY_BINDING, values)
