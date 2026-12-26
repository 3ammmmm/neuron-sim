"""Every cable term with constants checks them when the topic is attached (``Solver.CONSTANT_CHECKS``).

The wirings run the operators once per chain group, a group mixing environments, so a constant is shared by all
environments: a scalar, a vector of fixed length or one row per cable end, slider, wrap, guide or attachment slot.
A per-environment array, a NaN or a value out of the operator's range is refused at attach with an OptionsError
naming the term and the constant; before, a NaN was applied silently and a per-environment table was spread over
the chains of a group or failed every environment at the first step.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.cable import solver
from neuron_sim.errors import OptionsError

NENV, NCABLE, NSLOT = 3, 2, 4
SIM = SimpleNamespace(_data=SimpleNamespace(nenv=NENV, dtype=np.float32))
OPTIONS = SimpleNamespace(
    target={'node_id': np.zeros((NENV, NCABLE, NSLOT), np.int64)},
    state={'cable_slider_arc': np.zeros((NENV, 2)), 'cable_attachment': np.zeros((NENV, 1, 4)),
           'cable_junction_temperature': np.zeros((NENV, 2)), 'cable_wrap_rest_length': np.ones((NENV, 1, 2))})

# {term: constants} the wiring tests attach with (tests/cable/wiring), with their shapes.
GOOD = {
    'cable_bending_heat': dict(damping=0.25, heat_capacity=0.5),
    'cable_convection': dict(flow=(0.5, 0, -0.25), radius=0.05, ambient_temperature=280, heat_capacity=2,
                             axial_transfer=1.5, transverse_transfer=6),
    'cable_dissipation_heat': dict(expansion=0.001, reference_temperature=300, heat_capacity=0.5),
    'cable_plastic_heat': dict(yield_tension=0.005, hardening=0.0625, heat_capacity=0.5, heat_fraction=0.9,
                               expansion=0.001, reference_temperature=300),
    'cable_radiation': dict(radius=0.05, emissivity=0.5, radiation_temperature=(250, 350), visibility=(0.25, 0.5),
                            heat_capacity=2),
    'cable_twist': dict(stiffness=0.5, damping=0.125, inv_inertia=2.0),
    'cable_twist_dissipation': dict(damping=0.25, inv_inertia=2.0, heat_capacity=0.5),
    'cable_extension_twist': dict(axial_stiffness=2.0, torsional_stiffness=0.5, coupling=0.25, rest_twist=0.125),
    'cable_shear': dict(stiffness=(0.5, 0.25), damping=(0.125, 0.0625)),
    'cable_section_motion': dict(inertia=(0.5, 0.75, 0.25), endpoint_torque=((0, 0, 0.125), (0, -0.0625, 0)),
                                 offset=0, force=0),
    'cable_thermal_bend': dict(stiffness=(0.25, 0.125), expansion=0.015625),
    'cable_mass_load': dict(density=0.5, edge_load=(0, 0, -0.25), endpoint_load=((0.125, 0, 0), (0, 0.125, 0)),
                            acceleration=(0, 0, -9.75)),
    'cable_tapered_section': dict(radius=(0.0625, 0.03125), density=8, young=(2048, 1024), edge_load=(0, 0.25, 0),
                                  endpoint_load=((0, 0, -0.125), (0.125, 0, 0)), acceleration=(0, 0, -9.75)),
    'cable_rotary_support': dict(support=np.eye(3, dtype=np.float32), support_omega=0, stiffness=(0.5, 0.5, 0.25),
                                 damping=(0.125, 0.125, 0.0625), lower=(-0.25, -0.25, -0.5),
                                 upper=(0.25, 0.25, 0.5)),
    'cable_release': dict(binding_force=(0, 0, -0.25), threshold=(0.001, 0.5), duration=0.5),
    'cable_distributed_mass': dict(rate=(0.25, 0.25, 0, 0), velocity_in=(0, 0, 0.5), velocity_out=(0, 0, 0)),
    'cable_sliding_mass': dict(external_force=(0.125, 0, -0.5)),
    'cable_reel_slider': dict(external_force=(0.125, 0, -0.5)),
    'cable_reel_handoff': dict(end=(0, 1), cable_force=(0, 0, 0), external_force=(0.125, 0, -0.5)),
    'cable_slider_stop': dict(travel=(0.5, 0.75), stiffness=(2.0, 3.0), damping=(0.25, 0.125)),
    'cable_slider_train': dict(min_spacing=0.75, iterations=4, external_force=(0.125, 0, -0.5)),
    'cable_capstan': dict(wraps=((0, 0, -1),), center=(1.5, 3, 0.5), axis=(0, 0, 1), radius=0.25, winding=1,
                          friction=0.3, stiffness=(2, 2)),
    'cable_guide': dict(guides=((0, 0, -1),), guide_position=(1.5, 2, 1), guide_velocity=(0, 0, 0),
                        target_length=3.0, stiffness=2.0, damping=0.5, target_rate=0.0),
    'cable_dynamic_pulley': dict(ends=((0, 0), (0, 1)), center=(1.5, 1, 3), center_velocity=(0, 0, 0),
                                 guide_offset=((-0.25, 0, 0), (0.25, 0, 0)), radius=0.25, inertia=0.5,
                                 drive_torque=0.125, min_length=None, max_length=None),
    'cable_end_buffer': dict(ends=(False, True), origin=(3, 0, 0), axis=(1, 0, 0), mass=2.0, stiffness=0.5,
                             damping=0.25, lower=-0.5, upper=0.5),
    'cable_layered_spool': dict(ends=(False, True), drive_torque=0.0625, core_radius=0.125, width=0.0625,
                                diameter=0.0125, layers=3, inertia=0.25),
    'cable_thermal_junction': dict(branches=np.array([[0, 0, 0], [0, 1, 1]], np.int32), node_capacity=2,
                                   junction_capacity=5, resistance=4),
}


def _check(term, **changes):
    solver.Solver.CONSTANT_CHECKS[term](SIM, OPTIONS, {**GOOD[term], **changes})


def _terms_with_constants():
    """The cable terms (before, after) whose OPERATORS row names constants."""
    return {name for name, stage in solver.OPERATORS.items() if stage.mode in ('before', 'after') and stage.constants}


def test_every_cable_term_with_constants_has_a_check():
    assert _terms_with_constants() <= set(solver.Solver.CONSTANT_CHECKS)
    for term in solver.Solver.CONSTANT_CHECKS:
        assert solver.OPERATORS[term].mode in ('before', 'after'), term


@pytest.mark.parametrize('term', sorted(GOOD))
def test_the_documented_constants_are_taken(term):
    _check(term)
    assert set(GOOD[term]) == set(solver.OPERATORS[term].constants), term


@pytest.mark.parametrize('term, changes, match', [
    ('cable_mass_load', dict(acceleration=np.zeros((NENV, 3))), r'acceleration: expected a value broadcastable to '
                                                                r'\(3,\), got shape \(3, 3\)'),
    ('cable_mass_load', dict(acceleration=(0, np.nan, 0)), r'acceleration: expected finite values; entry \(1,\)'),
    ('cable_mass_load', dict(density=-1.), 'density: expected finite values >= 0'),
    ('cable_bending_heat', dict(heat_capacity=0.), 'heat_capacity: expected finite values > 0'),
    ('cable_convection', dict(flow=np.ones((NENV, 3))), r'flow: expected a value broadcastable to \(3,\)'),
    ('cable_convection', dict(radius=np.full(NENV, 0.05)), r'radius: expected a value broadcastable to \(\)'),
    ('cable_plastic_heat', dict(heat_fraction=1.5), r'heat_fraction: expected values in \[0, 1\]'),
    ('cable_radiation', dict(visibility=(0.75, 0.5)), 'visibility: expected visible fractions summing to at most 1'),
    ('cable_radiation', dict(emissivity=1.5), r'emissivity: expected values in \[0, 1\]'),
    ('cable_radiation', dict(radiation_temperature=np.ones((NENV, 2))), 'radiation_temperature: expected real '
                                                                        'numbers with 0 or 1 axes'),
    ('cable_twist', dict(inv_inertia=np.nan), 'inv_inertia: expected finite values >= 0'),
    ('cable_extension_twist', dict(coupling=2.0), r'coupling: expected coupling\*\*2 < axial_stiffness \* '
                                                  r'torsional_stiffness'),
    ('cable_shear', dict(stiffness=(np.nan, 1)), 'stiffness: expected finite values'),
    ('cable_section_motion', dict(inertia=(1, 0, 1)), 'inertia: expected finite values > 0'),
    ('cable_tapered_section', dict(radius=(0.1, 0)), 'radius: expected finite values > 0'),
    ('cable_rotary_support', dict(lower=0.5), 'lower: expected lower <= upper'),
    ('cable_release', dict(threshold=np.ones((NENV, NCABLE, 2))), r'threshold: expected a value broadcastable to '
                                                                  r'\(2, 2\)'),
    ('cable_distributed_mass', dict(rate=np.ones((2, 4))), r'rate: expected a value broadcastable to \(1, 4\)'),
    ('cable_sliding_mass', dict(external_force=np.ones((NENV, 2, 3))), 'external_force: expected a value '
                                                                       r'broadcastable to \(2, 3\)'),
    ('cable_reel_handoff', dict(end=(0, 2)), 'end: expected values 0 or 1'),
    ('cable_slider_stop', dict(travel=(-1, 1)), 'travel: expected finite values >= 0'),
    ('cable_slider_train', dict(iterations=0), 'iterations: expected whole numbers >= 1'),
    ('cable_capstan', dict(winding=0.5), r'winding: expected values \+1 or -1'),
    ('cable_capstan', dict(wraps=((5, 0, -1),)), r'wraps: expected a cable index 0\.\.1 in column 0; row 0 has 5'),
    ('cable_capstan', dict(wraps=((0, 0, -1), (1, 0, 1))), r'wraps: expected one row per wrap'),
    ('cable_capstan', dict(stiffness=(2, 0)), 'stiffness: expected finite values > 0'),
    ('cable_guide', dict(target_length=-1.), 'target_length: expected finite values >= 0'),
    ('cable_guide', dict(guides=((0, 0.5, -1),)), 'guides: expected whole-number indices'),
    ('cable_dynamic_pulley', dict(ends=((0, 0), (0, 2))), r'ends: expected an end 0\.\.1 in column 1'),
    ('cable_dynamic_pulley', dict(ends=(0, 0, 0)), r'ends: expected \(side, 2\)'),
    ('cable_dynamic_pulley', dict(radius=0.), 'radius: expected finite values > 0'),
    ('cable_dynamic_pulley', dict(min_length=2., max_length=1.), 'min_length: expected min_length <= max_length'),
    ('cable_end_buffer', dict(axis=(0, 0, 0)), 'axis: expected a nonzero axis on every buffered end'),
    ('cable_end_buffer', dict(lower=0.5), 'lower: expected lower < upper'),
    ('cable_end_buffer', dict(mass=np.nan), 'mass: expected finite values > 0'),
    ('cable_layered_spool', dict(layers=2.5), 'layers: expected whole numbers >= 1'),
    ('cable_layered_spool', dict(width=0.001), 'diameter: expected diameter <= width'),
    ('cable_thermal_junction', dict(branches=np.array([[0, 0, 2]], np.int32)), r'branches: expected a junction '
                                                                                r'index 0\.\.1 in column 2'),
    ('cable_thermal_junction', dict(resistance=np.nan), r'resistance: expected values > 0 \(inf insulates\)'),
    ('cable_thermal_junction', dict(node_capacity=np.ones((NENV, 3))), 'node_capacity: expected a value '
                                                                       r'broadcastable to \(3, 8\)'),
])
def test_bad_constants_are_refused_by_name(term, changes, match):
    with pytest.raises(OptionsError, match=rf'^cable Options\.terms: {term} {match}'):
        _check(term, **changes)


def test_ends_that_are_not_buffered_are_not_checked():
    """The end-buffer and spool wirings run their operators on the selected ends only."""
    _check('cable_end_buffer', mass=(0., 2.), axis=((0, 0, 0), (1, 0, 0)))
    _check('cable_layered_spool', layers=(0, 3))


def test_junction_constants_may_differ_by_environment():
    """The junction exchange runs over all environments at once, so a row per environment is taken."""
    _check('cable_thermal_junction', node_capacity=np.full((NENV, 1), 2.), resistance=np.full((NENV, 2), np.inf))


def test_checks_without_options_check_values_only():
    """The runtime table test passes no options; the shape along a counted axis is then left to the wiring."""
    solver.Solver.CONSTANT_CHECKS['cable_release'](SIM, None, dict(threshold=np.ones(7)))
    with pytest.raises(OptionsError, match='cable_release threshold: expected finite values >= 0'):
        solver.Solver.CONSTANT_CHECKS['cable_release'](SIM, None, dict(threshold=-1.))
