"""The constants of the force and velocity inserts are checked when the topic is attached (``STAGE_CHECKS``).

mpm_pressure_work used to switch itself off for every particle on a bad specific_heat; NaN loads went into the
grid force; a negative half extent made a load region hold nothing; shape and material errors failed every
environment at the first step with a raw IndexError or ValueError. Each is now refused at attach with an
OptionsError that names the field, the insert and the constant.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.errors import OptionsError
from neuron_sim.mpm import solver

NENV, NPARTICLE, NNODE = 2, 3, 5
SIM = SimpleNamespace(_data=SimpleNamespace(nenv=NENV, dtype=np.float32))
VALID = np.array([[True, True, True], [True, True, False]])
OPTIONS = SimpleNamespace(state={'particle_valid': VALID, 'grid_position': np.zeros((NENV, NNODE, 3))})
LOAD = dict(center=np.array([[.5, .25, .25]]), half_extent=np.full((1, 3), 10.), region_velocity=np.zeros((1, 3)),
            acceleration=np.array([[0, 0, 2.]]), gradient=np.zeros((1, 3, 3)), region_material=np.array([-1]),
            enabled=np.array([True]))
POROUS = dict(center=np.array([[.5, .25, .25]]), half_extent=np.full((1, 3), 10.), rotation=np.eye(3)[None],
              region_velocity=np.zeros((1, 3)), drag=np.array([[2, 4, 8.]]), enabled=np.array([True]))
GOOD = {
    'mpm_pressure_work': dict(specific_heat=2, thermal_pressure_coefficient=.125),
    'mpm_spatial_load': LOAD,
    'mpm_porous_region': POROUS,
    'mpm_surface_traction': dict(pressure=2, traction=[0, 0, 1]),
    'mpm_velocity_constraints': dict(direction=np.array([[0, 0, 1.]]), wall_velocity=np.zeros((1, 3)),
                                     enabled=np.ones((NNODE, 1), bool)),
    'mpm_plastic_heat': dict(heat_fraction=.9, specific_heat=2),
    'mpm_interface_dissipation': dict(nphase=2, specific_heat=2, impulse_limit=10),
}


def _check(name, **changes):
    solver.STAGE_CHECKS[name](SIM, OPTIONS, {**GOOD[name], **changes})


@pytest.mark.parametrize('name', sorted(GOOD))
def test_the_documented_constants_are_taken(name):
    _check(name)


def test_shared_and_per_environment_tables_and_masks_are_taken():
    _check('mpm_spatial_load', **{key: np.broadcast_to(value, (NENV, *np.shape(value))) for key, value in LOAD.items()})
    # a disabled region may hold anything, as the operators skip it
    _check('mpm_porous_region', enabled=np.array([False]), half_extent=np.full((1, 3), -1.),
           rotation=np.zeros((1, 3, 3)))
    # an inactive particle may hold any specific heat
    heat = np.full((NENV, NPARTICLE), 2.)
    heat[1, 2] = np.nan
    _check('mpm_pressure_work', specific_heat=heat)
    _check('mpm_interface_dissipation', impulse_limit=np.inf)
    _check('mpm_velocity_constraints', direction=np.zeros((1, 3)), enabled=np.zeros((NNODE, 1), bool))


@pytest.mark.parametrize('name, changes, match', [
    ('mpm_pressure_work', dict(specific_heat=0), 'force_terms: mpm_pressure_work specific_heat: expected finite '
                                                 'values > 0, got 0.0'),
    ('mpm_pressure_work', dict(thermal_pressure_coefficient=np.nan), 'mpm_pressure_work thermal_pressure_coefficient: '
                                                                     'expected finite values'),
    ('mpm_pressure_work', dict(specific_heat=np.ones(4)), r'specific_heat: expected a value broadcastable to '
                                                          r'\(2, 3\)'),
    ('mpm_spatial_load', dict(half_extent=np.full((1, 3), -1.)), 'mpm_spatial_load half_extent: expected finite '
                                                                  'values >= 0'),
    ('mpm_spatial_load', dict(acceleration=np.array([[0, np.nan, 0]])), 'mpm_spatial_load acceleration: expected '
                                                                        'finite values'),
    ('mpm_spatial_load', dict(center=np.zeros((2, 3))), r'mpm_spatial_load center: expected 1 regions \(as enabled '
                                                        r'gives\), got 2'),
    ('mpm_spatial_load', dict(gradient=np.zeros((3, 1, 3, 3))), r'mpm_spatial_load gradient: expected one shared '
                                                                r'table'),
    ('mpm_spatial_load', dict(gradient=np.zeros((1, 3))), r'mpm_spatial_load gradient: expected real numbers with '
                                                          r'3 or 4 axes'),
    ('mpm_spatial_load', dict(region_material=np.array([-2])), 'region_material: expected whole numbers >= -1'),
    ('mpm_spatial_load', dict(material=-1), 'mpm_spatial_load material: expected whole numbers >= 0'),
    ('mpm_porous_region', dict(drag=np.array([[2, -4, 8.]])), 'velocity_terms: mpm_porous_region drag: expected '
                                                               'finite values >= 0'),
    ('mpm_porous_region', dict(rotation=np.diag([1., 1, -1])[None]), 'mpm_porous_region rotation: expected '
                                                                     'orthonormal right-handed box axes'),
    ('mpm_porous_region', dict(rotation=2 * np.eye(3)[None]), 'mpm_porous_region rotation: expected orthonormal'),
    ('mpm_surface_traction', dict(pressure=np.inf), 'mpm_surface_traction pressure: expected finite values'),
    ('mpm_surface_traction', dict(traction=[0, np.nan, 1]), 'mpm_surface_traction traction: expected finite values'),
    ('mpm_surface_traction', dict(material=np.array([[0, -1, 0], [0, 0, 0]])), 'mpm_surface_traction material: '
                                                                               'expected whole numbers >= 0; row 0'),
    ('mpm_velocity_constraints', dict(direction=np.zeros((1, 3))), 'mpm_velocity_constraints direction: expected '
                                                                   'finite nonzero directions'),
    ('mpm_velocity_constraints', dict(wall_velocity=np.full((1, 3), np.nan)), 'wall_velocity: expected finite values'),
    ('mpm_velocity_constraints', dict(direction=np.ones((NENV + 1, 1, 3))), 'direction: expected \\(constraint, 3\\)'),
    ('mpm_velocity_constraints', dict(enabled=np.ones((NENV + 1, NNODE, 1), bool)), r'enabled: expected \(nnode, '
                                                                                    r'constraint\)'),
    ('mpm_plastic_heat', dict(heat_fraction=1.5), r'mpm_plastic_heat heat_fraction: expected values in \[0, 1\]'),
    ('mpm_plastic_heat', dict(specific_heat=-2), 'mpm_plastic_heat specific_heat: expected finite values > 0'),
    ('mpm_interface_dissipation', dict(nphase=0), 'mpm_interface_dissipation nphase: expected a whole number >= 1'),
    ('mpm_interface_dissipation', dict(impulse_limit=np.nan), 'impulse_limit: expected values >= 0'),
    ('mpm_interface_dissipation', dict(impulse_limit=np.ones(NNODE + 1)), r'impulse_limit: expected a value '
                                                                          r'broadcastable to \(2, 5\)'),
])
def test_bad_constants_are_refused_by_name(name, changes, match):
    with pytest.raises(OptionsError, match=rf'^mpm Options\..*{match}'):
        _check(name, **changes)


def test_every_force_and_velocity_insert_is_checked():
    inserts = {name for field in ('force_terms', 'velocity_terms', 'particle_terms')
               for name in solver._OPTION_GLUE[field]}
    assert inserts <= set(solver.STAGE_CHECKS)
