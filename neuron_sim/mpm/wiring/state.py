"""Per-particle and per-environment state that selected MPM operators add to the frame.

``ADDED`` maps a field to ``(axes, kind, initial, line)``: frame axes after ``env`` (``particle``,
``node``, ``component``, ``row``, ``column``, a fixed int or an axis of ``CONSTANT_AXES``), kind
``real``, ``int`` or ``bool``, the initial value of every element (a number, ``'identity'`` for
(3, 3) tensors, ``('frame', name)``: a copy of that field of ``Options.state``, or a function of
``Options.state`` that returns the value of each environment) and the line
that documents the field in ``ns.mpm.Options``. ``NEEDS`` maps an operator to the added fields it
reads or writes. ``CONSTANT_AXES`` maps an axis to the operators
whose constants give its length. The axis ``history`` has one entry per history column of the
resampling record (``neuron_sim.mpm.wiring._resample``): the base columns and every needed
per-particle added field other than ``material_id`` and the port fields (``PORT``). The fields
the selected operators need are declared as state of the MPM advance; their initial arrays come
from ``Options(added=...)`` or from the initial value.
"""

from types import MappingProxyType

import numpy as np

from neuron_sim.mpm.core.mpm_batch_state import static as batch
from neuron_sim.runtime.layout import FieldSpec

__all__ = ['ADDED', 'CONSTANT_AXES', 'NEEDS', 'PORT', 'QUEUE', 'fields', 'initial', 'specs']

ADDED = MappingProxyType({
    'material_id': (('particle',), 'int', 0,
                    'material_id           material (phase) index of each particle; 0'),
    'temperature': (('particle',), 'real', 0,
                    'temperature           particle temperature, K; 0'),
    'reference_axes': (('particle', 'row', 'column'), 'real', 'identity',
                       'reference_axes        orthonormal material axes (rows) in the reference configuration; '
                       'identity'),
    'contact_heat_history': (('node', 'material', 'material'), 'real', 0,
                             'contact_heat_history  cumulative contact heat per node and material pair '
                             '(mpm_contact_heat_network); 0'),
    'enthalpy': (('particle',), 'real', 0,
                 'enthalpy              total particle enthalpy, J (m (c T + L f), or the heat-capacity curve); 0'),
    'liquid_fraction': (('particle',), 'real', 0,
                        'liquid_fraction       liquid fraction f recovered from the enthalpy; 0'),
    'specific_energy': (('particle',), 'real', 0,
                        'specific_energy       internal energy per mass, J/kg; 0'),
    'subcycle_history': (('particle',), 'real', 0,
                         'subcycle_history      cumulative heat received by each particle in the thermal '
                         'substeps, J; 0'),
    'reference_gradient': (('particle', 'row', 'column'), 'real', 'identity',
                           'reference_gradient    deformation gradient at solidification; identity'),
    'has_reference': (('particle',), 'bool', False,
                      'has_reference         reference_gradient holds a solidification state; False'),
    'previous_volume_ratio': (('particle',), 'real', ('frame', 'volume_ratio'),
                              'previous_volume_ratio J at the start of the previous step; the frame\'s '
                              'volume_ratio'),
    'plastic_strain': (('particle', 'row', 'column'), 'real', 0,
                       'plastic_strain        small-strain plastic strain tensor (traceless, tensor shear); 0'),
    'equivalent_plastic_strain': (('particle',), 'real', 0,
                                  'equivalent_plastic_strain accumulated equivalent plastic strain; 0'),
    'damage_energy': (('particle',), 'real', 0,
                      'damage_energy         peak tensile energy density reached, Pa; 0'),
    'cyclic_previous': (('particle',), 'real', 0,
                        'cyclic_previous       directional strain of the last step; 0'),
    'cyclic_direction': (('particle',), 'int', 0,
                         'cyclic_direction      sign of the last strain change, -1, 0 or 1; 0'),
    'cyclic_reversal': (('particle',), 'real', 0,
                        'cyclic_reversal       directional strain at the last turning point; 0'),
    'cyclic_last_amplitude': (('particle',), 'real', 0,
                              'cyclic_last_amplitude range of the last closed strain cycle; 0'),
    'cyclic_sum_squared': (('particle',), 'real', 0,
                           'cyclic_sum_squared    sum of the squared closed cycle ranges; 0'),
    'cyclic_damage': (('particle',), 'real', 0,
                      'cyclic_damage         fatigue damage in [0, 1]; 0'),
    'plastic_shear': (('particle',), 'real', 0,
                      'plastic_shear         accumulated engineering plastic shear; 0'),
    'trial_stress': (('particle', 'row', 'column'), 'real', 0,
                     'trial_stress          corrected Cauchy stress of the last step, from which the next trial '
                     'is formed, Pa; 0'),
    'elastic_stress': (('particle', 'row', 'column'), 'real', 0,
                       'elastic_stress        elastic (StVK) Cauchy stress of the last step\'s F, Pa; 0'),
    'internal_strain': (('particle', 'row', 'column'), 'real', 0,
                        'internal_strain       Green strain history of the Maxwell branch; 0'),
    'branch_strain': (('particle', 'branch', 'row', 'column'), 'real', 0,
                      'branch_strain         Green strain history of each Maxwell branch (branches = last axis '
                      'of the branch_modulus constant); 0'),
    'reduced_time': (('particle',), 'real', 0,
                     'reduced_time          temperature-shifted clock of the Maxwell branches, s; 0'),
    'species_fraction': (('particle',), 'real', 0,
                         'species_fraction      mass fraction of the dissolved species, in [0, 1]; 0'),
    'reference_area': (('particle', 'component'), 'real', 0,
                       'reference_area        oriented surface area of each particle in the reference '
                       'configuration; 0'),
    'porosity': (('particle',), 'real', 0,
                 'porosity              porosity of the porous solid particles, written by each step; 0'),
    'inlet_remaining': (('inlet',), 'real', 0,
                        'inlet_remaining       mass supplied but not yet released by each inlet, kg; 0'),
    'inlet_cursor': (('inlet',), 'int', 0,
                     'inlet_cursor          next sample position of each inlet; 0'),
    'thermal_inlet_remaining_mass': (('thermal_inlet',), 'real', 0,
                                     'thermal_inlet_remaining_mass mass supplied but not yet released by each '
                                     'thermal inlet, kg; 0'),
    'thermal_inlet_remaining_enthalpy': (('thermal_inlet',), 'real', 0,
                                         'thermal_inlet_remaining_enthalpy enthalpy of that mass, J; 0'),
    'thermal_inlet_cursor': (('thermal_inlet',), 'int', 0,
                             'thermal_inlet_cursor  next sample position of each thermal inlet; 0'),
    'thermal_inlet_generation': (('thermal_inlet',), 'int', 0,
                                 'thermal_inlet_generation source generation the stock belongs to; 0'),
    'thermal_inlet_stock_material': (('thermal_inlet',), 'int', 0,
                                     'thermal_inlet_stock_material material of the stock of each thermal inlet; 0'),
    'port_start_position': (('particle', 'component'), 'real', ('frame', 'particle_position'),
                            'port_start_position   particle position at the start of the step, m; the frame\'s '
                            'particle_position'),
    'port_generation': (('particle',), 'int', 0,
                        'port_generation       number of times each slot was refilled through a port; 0'),
    'port_last_step': ((), 'int', -1,
                       'port_last_step        last step index the ports settled; -1'),
    'port_remaining': (('request',), 'int', 0,
                       'port_remaining        particles requested at each open port and not yet placed; 0'),
    'recirculation_position': (('queue', 'component'), 'real', 0,
                               'recirculation_position return position of each queued particle, m; 0'),
    'recirculation_velocity': (('queue', 'component'), 'real', 0,
                               'recirculation_velocity return velocity of each queued particle, m/s; 0'),
    'recirculation_mass': (('queue',), 'real', 0,
                           'recirculation_mass    mass of each queued particle, kg; 0'),
    'recirculation_volume': (('queue',), 'real', 0,
                             'recirculation_volume  reference volume of each queued particle; 0'),
    'recirculation_material': (('queue',), 'int', 0,
                               'recirculation_material material of each queued particle; 0'),
    'recirculation_valid': (('queue',), 'bool', False,
                            'recirculation_valid   queue entry holds a particle; False'),
    'recirculation_deformation_gradient': (('queue', 'row', 'column'), 'real', 0,
                                           'recirculation_deformation_gradient F of each queued particle; 0'),
    'recirculation_affine': (('queue', 'row', 'column'), 'real', 0,
                             'recirculation_affine  affine velocity of each queued particle; 0'),
    'recirculation_history': (('queue', 'history'), 'real', 0,
                              'recirculation_history the other per-particle fields of each queued particle '
                              '(history columns); 0'),
    'recirculation_identity': (('queue',), 'int', -1,
                               'recirculation_identity particle_id of each queued particle; -1'),
    'recirculation_due': (('queue',), 'int', -1,
                          'recirculation_due     step index at which each queued particle returns; -1'),
    'recirculation_outlet': (('queue',), 'int', -1,
                             'recirculation_outlet  face each queued particle left through; -1'),
    'recirculation_inlet': (('queue',), 'int', -1,
                            'recirculation_inlet   face each queued particle returns through; -1'),
    'recirculation_momentum': (('queue', 'component'), 'real', 0,
                               'recirculation_momentum momentum of each queued particle at departure; 0'),
    'frame_origin': (('component',), 'real', lambda frame: np.asarray(frame['grid_position'])[:, 0],
                     'frame_origin          world position of node (0, 0, 0) of the moving grid at the start of '
                     'the step, m; the frame\'s grid_position origin'),
    'frame_quat': ((4,), 'real', lambda frame: (1, 0, 0, 0),
                   'frame_quat            orientation of the moving grid (local to world, wxyz) at the start of '
                   'the step; identity'),
    'half_axes': (('particle', 'row', 'column'), 'real', 0,
                  'half_axes             half-axis columns of each particle\'s box, m; 0 (give it)'),
    'reference_half_axes': (('particle', 'row', 'column'), 'real', 0,
                            'reference_half_axes   reference half-axis columns of each particle\'s domain, '
                            'convected by F, m; 0 (give it)'),
    'origin_cell': (('component',), 'int', 0,
                    'origin_cell           lattice cell of the first node of the grid window; 0'),
    'crossings': (('particle', 'component'), 'int', 0,
                  'crossings             signed count of periodic wraps of each particle along each axis; 0'),
    'half_width': (('particle', 'component'), 'real', 0,
                   'half_width            half widths of each particle\'s box along the grid axes, m; 0 (the '
                   'point limit: trilinear hats)'),
    'active_key': (('active', 4), 'int', -1,
                   'active_key            material and node (x, y, z) of each row of the active node table '
                   '(rows = the capacity constant); -1'),
    'active_count': ((), 'int', 0,
                     'active_count          live rows of the active node table; 0'),
    'active_revoked': (('active',), 'bool', False,
                       'active_revoked        rows of the previous active node table no longer touched; False'),
})
PORT = ('port_start_position', 'port_generation', 'port_last_step')
QUEUE = tuple(name for name in ADDED if name.startswith('recirculation_'))
NEEDS = MappingProxyType({
    'mpm_heat_transfer': ('temperature',),
    'mpm_directional_heat': ('temperature', 'reference_axes'),
    'mpm_gap_conductance': ('material_id', 'temperature'),
    'mpm_contact_heat_network': ('material_id', 'temperature', 'contact_heat_history'),
    'mpm_radiative_boundary': ('temperature',),
    'mpm_thermoelastic': ('temperature',),
    'mpm_aniso_expansion': ('temperature', 'reference_axes'),
    'mpm_yield_fluid': ('temperature',),
    'mpm_phase_enthalpy': ('enthalpy', 'temperature', 'liquid_fraction'),
    'mpm_combined_heat_boundary': ('material_id', 'enthalpy', 'temperature', 'liquid_fraction'),
    'mpm_convective_heat': ('enthalpy', 'temperature', 'liquid_fraction'),
    'mpm_moving_heat': ('material_id', 'enthalpy', 'temperature', 'liquid_fraction'),
    'mpm_source_boundary_path': ('material_id', 'enthalpy', 'temperature'),
    'mpm_thermal_subcycle': ('enthalpy', 'temperature', 'liquid_fraction', 'subcycle_history'),
    'mpm_thermal_boundary': ('specific_energy',),
    'mpm_phase_stress': ('enthalpy', 'liquid_fraction', 'reference_gradient', 'has_reference'),
    'mpm_gas_energy': ('specific_energy',),
    'mpm_pressure_work': ('specific_energy', 'previous_volume_ratio'),
    'mpm_plastic_heat': ('specific_energy', 'plastic_strain'),
    'mpm_deviatoric_plasticity': ('plastic_strain', 'equivalent_plastic_strain'),
    'mpm_damage': ('damage_energy',),
    'mpm_cyclic_material': ('cyclic_previous', 'cyclic_direction', 'cyclic_reversal', 'cyclic_last_amplitude',
                            'cyclic_sum_squared', 'cyclic_damage'),
    'mpm_frictional_yield': ('material_id', 'plastic_shear', 'trial_stress', 'elastic_stress'),
    'mpm_interface_dissipation': ('material_id', 'temperature'),
    'mpm_viscoelastic_history': ('material_id', 'internal_strain'),
    'mpm_thermo_relaxation': ('material_id', 'temperature', 'branch_strain', 'reduced_time'),
    'mpm_thermo_visco': ('material_id', 'temperature', 'reference_axes', 'branch_strain', 'reduced_time'),
    'mpm_species_transport': ('material_id', 'species_fraction'),
    'mpm_species_partition': ('material_id', 'species_fraction'),
    'mpm_solutal_strain': ('material_id', 'species_fraction'),
    'mpm_surface_traction': ('reference_area',),
    'mpm_porosity_evolution': ('material_id', 'porosity'),
    'mpm_multimaterial': ('material_id',),
    'mpm_phase_exchange': ('material_id',),
    'mpm_inlet_spawn': ('inlet_remaining', 'inlet_cursor'),
    'mpm_thermal_inlet': ('temperature', 'enthalpy', 'thermal_inlet_remaining_mass',
                          'thermal_inlet_remaining_enthalpy', 'thermal_inlet_cursor', 'thermal_inlet_generation',
                          'thermal_inlet_stock_material'),
    'mpm_open_port': (*PORT, 'port_remaining'),
    'mpm_recirculation': (*PORT, *QUEUE),
    'mpm_moving_grid': ('frame_origin', 'frame_quat'),
    'mpm_moving_domain': ('frame_origin', 'frame_quat', 'half_axes'),
    'mpm_convected_domain': ('reference_half_axes',),
    'mpm_grid_recenter': ('origin_cell',),
    'mpm_periodic_transfer': ('crossings',),
    'mpm_particle_domain': ('half_width',),
    'mpm_active_grid': ('material_id', 'active_key', 'active_count', 'active_revoked'),
})
def _last_axis(value):
    """The length of the last axis of a constant that has one entry per axis slot."""
    shape = np.shape(value)
    if not shape:
        raise ValueError('must be an array with one entry per slot on its last axis, not a scalar')
    return int(shape[-1])


def _branches(value):
    """The branch count of a scalar, (branch,) or (material, branch) modulus table."""
    return int(np.atleast_2d(value).shape[-1])


def _capacity(value):
    """A table capacity: an int (not bool) of at least zero."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError('must be an int table capacity')
    if value < 0:
        raise ValueError('must be at least zero')
    return int(value)


# axis -> {operator: (constant, length)}: ``length(value)`` measures the axis from the constant and raises
# ValueError for a value it cannot measure
CONSTANT_AXES = MappingProxyType({
    'material': MappingProxyType({
        'mpm_contact_heat_network': ('resistance', _last_axis),
    }),
    'branch': MappingProxyType({
        'mpm_thermo_relaxation': ('branch_modulus', _branches),
        'mpm_thermo_visco': ('branch_modulus', _branches),
    }),
    'inlet': MappingProxyType({
        'mpm_inlet_spawn': ('mass_rate', _last_axis),
    }),
    'thermal_inlet': MappingProxyType({
        'mpm_thermal_inlet': ('mass_rate', _last_axis),
    }),
    'request': MappingProxyType({
        'mpm_open_port': ('count', _last_axis),
    }),
    'queue': MappingProxyType({
        'mpm_recirculation': ('capacity', _capacity),
    }),
    'active': MappingProxyType({
        'mpm_active_grid': ('capacity', _capacity),
    }),
})

_KINDS = {'real': None, 'int': np.dtype(np.int32), 'bool': np.dtype(bool)}


def fields(operators):
    """Names of the added fields the given operators need, in table order."""
    needed = {name for operator in operators for name in NEEDS.get(operator, ())}
    return tuple(name for name in ADDED if name in needed)


def _constant_axes(operators, constants):
    """Lengths of the ``CONSTANT_AXES`` axes, from the constants of the selected operators."""
    from neuron_sim.errors import OptionsError

    constants = constants or {}
    sizes = {}
    for axis, sources in CONSTANT_AXES.items():
        for operator in operators:
            if operator not in sources:
                continue
            key, length = sources[operator]
            given = constants.get(operator, {})
            if key not in given:
                raise OptionsError(f'mpm Options.terms: {operator!r} constants: missing {[key]}, unknown []')
            try:
                size = length(given[key])
            except (TypeError, ValueError) as error:
                raise OptionsError(f'mpm Options.terms: {operator!r} constant {key} {error}, '
                                   f'got {given[key]!r}') from None
            if sizes.setdefault(axis, size) != size:
                raise OptionsError(f'mpm Options.terms: the {axis} axis has {sizes[axis]} entries for one selected '
                                   f'operator and {size} for {operator!r}')
    names = fields(operators)
    if any('history' in ADDED[name][0] for name in names):
        from neuron_sim.mpm.wiring import _resample

        width = len(_resample.HISTORY)
        for name in names:
            axes = ADDED[name][0]
            if axes[:1] == ('particle',) and name != 'material_id' and name not in PORT:
                width += int(np.prod([_size(axis, sizes) for axis in axes[1:]], dtype=np.intp))
        sizes['history'] = width
    return sizes


def _size(axis, sizes):
    if isinstance(axis, str) and (axis in CONSTANT_AXES or axis == 'history'):
        return sizes[axis]
    return batch._SIZES.get(axis, 3) if isinstance(axis, str) else axis


def _extent(axis, model, sizes):
    size = _size(axis, sizes)
    return size(model) if callable(size) else size


def specs(operators, constants=None):
    """``FieldSpec`` of each added field the given operators need.

    ``constants`` maps an operator to the constants it was selected with; they give the lengths of
    the ``CONSTANT_AXES`` axes.
    """
    sizes = _constant_axes(operators, constants)
    return tuple(FieldSpec(name, tuple(_size(axis, sizes) for axis in ADDED[name][0]), ADDED[name][1], 'mpm', name)
                 for name in fields(operators))


def initial(operators, given, model, nenv, dtype, constants=None, frame=None):
    """Initial arrays of the needed added fields: ``given[name]`` when present, else the initial value.

    ``given`` (``Options.added``) may hold only needed fields; each given array must have the
    field's shape and dtype. ``frame`` (``Options.state``) gives the initial value ``('frame', name)``.
    """
    from neuron_sim.errors import OptionsError

    given = dict(given or {})
    names = fields(operators)
    unknown = sorted(set(given) - set(names))
    if unknown:
        raise OptionsError('mpm Options.added: added fields not needed by the selected operators: '
                           f'{", ".join(unknown)}')
    sizes = _constant_axes(operators, constants)
    arrays = {}
    for spec in specs(operators, constants):
        axes, kind, value, _ = ADDED[spec.name]
        shape = (int(nenv), *(_extent(axis, model, sizes) for axis in axes))
        expected = np.dtype(dtype) if kind == 'real' else _KINDS[kind]
        if spec.name in given:
            array = given[spec.name]
            if not isinstance(array, np.ndarray) or array.shape != shape or array.dtype != expected:
                raise ValueError(f'{spec.name}: expected {expected} array of shape {shape}')
            arrays[spec.name] = array.copy()
        elif isinstance(value, tuple):
            arrays[spec.name] = np.array(np.broadcast_to(np.asarray(frame[value[1]], expected), shape))
        elif callable(value):
            arrays[spec.name] = np.array(np.broadcast_to(np.asarray(value(frame), expected), shape))
        elif isinstance(value, str) and value == 'identity':
            arrays[spec.name] = np.broadcast_to(np.eye(3, dtype=expected), shape).copy()
        else:
            arrays[spec.name] = np.full(shape, value, expected)
    return arrays
