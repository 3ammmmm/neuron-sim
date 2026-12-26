"""PBD terms and one environment that cannot step: the row keeps its state, the other rows step on.

A row whose nodes went non-finite, a gas cavity whose boundary work exceeds its energy, or a chamber
shell that is inverted holds its position, velocity and carried fields for the step; the other rows
match a run in which nothing went wrong. Also here: a term that writes its carried fields may be listed
only once, and ``sim.configure`` refuses the constants that name the slots of a term's history.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.pbd.core.test_pbd_step_state import MIXED, scene
from tests.pbd.wiring import test_pbd_anchor_budget as anchor_budget
from tests.pbd.wiring import test_pbd_axial_creep as axial_creep
from tests.pbd.wiring import test_pbd_axial_relaxation as axial_relaxation
from tests.pbd.wiring import test_pbd_bilayer_curvature as bilayer_curvature
from tests.pbd.wiring import test_pbd_chamber_valves as chamber_valves
from tests.pbd.wiring import test_pbd_cluster_damping as cluster_damping
from tests.pbd.wiring import test_pbd_cluster_joint as cluster_joint
from tests.pbd.wiring import test_pbd_cluster_targets as cluster_targets
from tests.pbd.wiring import test_pbd_crease_strip as crease_strip
from tests.pbd.wiring import test_pbd_distance_plastic as distance_plastic
from tests.pbd.wiring import test_pbd_frame_alignment as frame_alignment
from tests.pbd.wiring import test_pbd_gas_cavity as gas_cavity
from tests.pbd.wiring import test_pbd_guide_ring as guide_ring
from tests.pbd.wiring import test_pbd_inertia_shape as inertia_shape
from tests.pbd.wiring import test_pbd_membrane_plasticity as membrane_plasticity
from tests.pbd.wiring import test_pbd_momentum_restore as momentum_restore
from tests.pbd.wiring import test_pbd_reel_chain as reel_chain
from tests.pbd.wiring import test_pbd_region_twist as region_twist
from tests.pbd.wiring import test_pbd_surface_growth as surface_growth
from tests.pbd.wiring import test_pbd_surface_slider as surface_slider
from tests.pbd.wiring import test_pbd_thermal_strain as thermal_strain
from tests.pbd.wiring import test_pbd_travelling_mass as travelling_mass
from tests.pbd.wiring import test_pbd_velocity_tangent as velocity_tangent
from tests.pbd.wiring import test_pbd_volume_relaxation as volume_relaxation
from tests.pbd.wiring import test_pbd_weave_lock as weave_lock
from tests.pbd.wiring import test_pbd_woven_response as woven_response
from tests.pbd.wiring.test_pbd_axial_creep import start
from tests.pbd.wiring.test_pbd_shape_matching import FIXED_MASS
from tests.runtime.test_step_extension_behaviour import XML

NENV = 2
BAD, GOOD = 0, 1
BOTH = np.ones(NENV, bool)


def _cluster(module):
    return dict(fixed_mass=FIXED_MASS, **module.CONSTANTS)


# term -> (constants, carried) on the mixed scene of test_pbd_step_state
TERMS = {
    'pbd_anchor_budget': (anchor_budget.CONSTANTS, anchor_budget.CARRIED),
    'pbd_axial_relaxation': (axial_relaxation.CONSTANTS, axial_relaxation.CARRIED),
    'pbd_bilayer_curvature': (bilayer_curvature.CONSTANTS, bilayer_curvature.CARRIED),
    'pbd_cluster_damping': (_cluster(cluster_damping), None),
    'pbd_cluster_joint': (_cluster(cluster_joint), None),
    'pbd_cluster_targets': (_cluster(cluster_targets), None),
    'pbd_crease_strip': (crease_strip.CONSTANTS, crease_strip.CARRIED),
    'pbd_frame_alignment': (frame_alignment.CONSTANTS, None),
    'pbd_inertia_shape': (_cluster(inertia_shape), None),
    'pbd_momentum_restore': (momentum_restore.CONSTANTS, None),
    'pbd_region_twist': (region_twist.CONSTANTS, region_twist.CARRIED),
    'pbd_surface_slider': (surface_slider.CONSTANTS, surface_slider.CARRIED),
    'pbd_thermal_strain': (thermal_strain.CONSTANTS, thermal_strain.CARRIED),
    'pbd_travelling_mass': (travelling_mass.CONSTANTS, travelling_mass.CARRIED),
    'pbd_velocity_tangent': (velocity_tangent.CONSTANTS, None),
    'pbd_weave_lock': (weave_lock.CONSTANTS, None),
    'pbd_woven_response': (woven_response.CONSTANTS, None),
}


def _mixed(terms=(), carried=None, poison=False):
    """Both environments of the mixed scene advanced; ``poison`` puts a NaN on a dynamic node of row BAD."""
    inputs = {key: value for key, value in scene(NENV).items() if key != 'timestep'}
    if poison:
        position = inputs['position'].copy()
        position[BAD, 1] = np.nan
        inputs['position'] = position
    sim = Sim(XML, nenv=NENV, dtype=np.float64)
    sim.attach(ns.pbd.Options(MIXED, **inputs, enabled=BOTH, terms=terms, carried=carried))
    return sim


def _both(sim):
    sim.solver('pbd').write(enabled=BOTH)
    return sim


def check_rows(held, clean, plain, names, kept):
    """Row BAD of ``held`` equals ``plain`` (position, velocity) and ``kept``; row GOOD equals ``clean``."""
    actual = held.solver('pbd').read(*names)
    expected = clean.solver('pbd').read(*names)
    alone = plain.solver('pbd').read('position', 'velocity')
    for name in names:
        value, target = actual[name][GOOD], expected[name][GOOD]
        if value.dtype.kind == 'f':
            assert_allclose(value, target, rtol=1e-12, atol=1e-14, err_msg=name)
        else:
            assert_array_equal(value, target, err_msg=name)
    for name in ('position', 'velocity'):
        assert_array_equal(actual[name][BAD], alone[name][BAD], err_msg=name)
    for name, value in kept.items():
        assert_array_equal(actual[name][BAD], np.asarray(value)[BAD], err_msg=name)


@pytest.mark.parametrize('name', sorted(TERMS))
def test_a_diverged_row_keeps_its_state_and_the_others_step_on(name):
    constants, carried = TERMS[name]
    term = (ops.Use(name, **constants),)
    held, clean, plain = _mixed(term, carried, poison=True), _mixed(term, carried), _mixed(poison=True)
    for _ in range(2):
        for sim in (held, clean, plain):
            sim.step()
    assert np.isnan(held.solver('pbd').read('position')['position'][BAD]).any()
    check_rows(held, clean, plain, ('position', 'velocity', *(carried or {})), dict(carried or {}))


def test_anchor_budget_holds_a_row_whose_balance_is_not_finite():
    term = (ops.Use('pbd_anchor_budget', **anchor_budget.CONSTANTS),)
    held, clean, plain = (_mixed(term, anchor_budget.CARRIED), _mixed(term, anchor_budget.CARRIED), _mixed())
    balance = anchor_budget.CARRIED['anchor_balance'].copy()
    balance[BAD] = np.nan
    held.solver('pbd').write(anchor_balance=balance)
    for sim in (held, clean, plain):
        sim.step()
    kept = dict(anchor_balance=balance, anchor_previous=anchor_budget.CARRIED['anchor_previous'])
    check_rows(held, clean, plain, ('position', 'velocity', *anchor_budget.CARRIED), kept)


def test_gas_cavity_holds_a_row_whose_boundary_work_exceeds_its_energy():
    velocity = np.zeros_like(chamber_valves.POSITION)
    velocity[:, 3, 2] = .05
    velocity[BAD, 3, 2] = 8.
    term = (ops.Use('pbd_gas_cavity', **gas_cavity.CONSTANTS),)
    held = _both(chamber_valves.shells(*term, carried=gas_cavity.CARRIED, velocity=velocity))
    clean = _both(chamber_valves.shells(*term, carried=gas_cavity.CARRIED))
    plain = _both(chamber_valves.shells(velocity=velocity))
    for sim in (held, clean, plain):
        sim.step()
    with pytest.raises(ValueError, match='boundary work exceeds internal energy'):
        ops.reference('pbd_gas_cavity')(**start(plain.solver('pbd').read()), **gas_cavity.CONSTANTS,
                                        internal_energy=gas_cavity.CARRIED['gas_internal_energy'])
    check_rows(held, clean, plain, ('position', 'velocity', 'gas_internal_energy'), gas_cavity.CARRIED)


def test_chamber_valves_hold_a_row_whose_shell_is_inverted():
    position = chamber_valves.POSITION.copy()
    position[BAD, 3, 2] = -1.
    term = (ops.Use('pbd_chamber_valves', **chamber_valves.CONSTANTS),)
    held = _both(chamber_valves.shells(*term, carried=chamber_valves.CARRIED, position=position))
    clean = _both(chamber_valves.shells(*term, carried=chamber_valves.CARRIED))
    plain = _both(chamber_valves.shells(position=position))
    for sim in (held, clean, plain):
        sim.step()
    with pytest.raises(ValueError, match='nondegenerate outward shells'):
        ops.reference('pbd_chamber_valves')(**start(plain.solver('pbd').read()), **chamber_valves.CONSTANTS,
                                            inventory=chamber_valves.CARRIED['chamber_inventory'],
                                            opening=chamber_valves.CARRIED['valve_opening'])
    check_rows(held, clean, plain, ('position', 'velocity', *chamber_valves.CARRIED), chamber_valves.CARRIED)


def test_volume_relaxation_holds_a_diverged_row():
    """A NaN node used to write NaN into the carried material volume, and the next step refused every row."""
    position = chamber_valves.POSITION.copy()
    position[BAD, 3, 2] = np.nan
    term = (ops.Use('pbd_volume_relaxation', **volume_relaxation.CONSTANTS),)
    held = _both(chamber_valves.shells(*term, carried=volume_relaxation.CARRIED, position=position))
    clean = _both(chamber_valves.shells(*term, carried=volume_relaxation.CARRIED))
    plain = _both(chamber_valves.shells(position=position))
    for _ in range(2):
        for sim in (held, clean, plain):
            sim.step()
    check_rows(held, clean, plain, ('position', 'velocity', *volume_relaxation.CARRIED), volume_relaxation.CARRIED)


def test_volume_relaxation_keeps_the_material_of_a_non_finite_cell():
    """The operator alone: a NaN predicted volume no longer counts as oriented, so the cell keeps its material."""
    position = chamber_valves.POSITION.copy()
    position[BAD, 3, 2] = np.nan
    state = chamber_valves.shells_advanced(position=position)
    material = volume_relaxation.CARRIED['relaxation_material_volume']
    result = ops.reference('pbd_volume_relaxation')(**start(state), **volume_relaxation.CONSTANTS,
                                                    material_volume=material,
                                                    reset=np.zeros(material.shape, bool))
    assert np.isfinite(result.material_volume).all()
    assert_array_equal(result.material_volume[BAD, 0], material[BAD, 0])


def test_surface_slider_holds_a_row_whose_carried_weights_are_not_finite():
    term = (ops.Use('pbd_surface_slider', **surface_slider.CONSTANTS),)
    held, clean, plain = (_mixed(term, surface_slider.CARRIED), _mixed(term, surface_slider.CARRIED), _mixed())
    weights = surface_slider.CARRIED['slider_weights'].copy()
    weights[BAD] = np.nan
    held.solver('pbd').write(slider_weights=weights)
    for sim in (held, clean, plain):
        sim.step()
    kept = dict(surface_slider.CARRIED, slider_weights=weights)
    check_rows(held, clean, plain, ('position', 'velocity', *surface_slider.CARRIED), kept)


def test_chamber_valves_still_refuse_a_wrong_topology():
    constants = dict(chamber_valves.CONSTANTS, face_chamber=np.zeros_like(chamber_valves.LABELS))
    sim = chamber_valves.shells(ops.Use('pbd_chamber_valves', **constants), carried=chamber_valves.CARRIED)
    with pytest.raises(ValueError):
        sim.step()


def test_a_term_that_writes_its_carried_fields_is_refused_twice():
    creep = ops.Use('pbd_axial_creep', **axial_creep.CONSTANTS)
    with pytest.raises(ValueError, match='pbd_axial_creep is listed more than once in terms'):
        axial_creep.attached(creep, creep, carried=axial_creep.CARRIED)
    budget = ops.Use('pbd_anchor_budget', **anchor_budget.CONSTANTS)
    with pytest.raises(ValueError, match='its carried fields hold one copy'):
        axial_creep.attached(budget, budget, carried=anchor_budget.CARRIED)
    lock = ops.Use('pbd_weave_lock', **weave_lock.CONSTANTS)
    axial_creep.attached(lock, lock)
    thermal = ops.Use('pbd_thermal_strain', **thermal_strain.CONSTANTS)
    axial_creep.attached(thermal, thermal, carried=thermal_strain.CARRIED)


# term -> (module of its wiring test, builder, constants naming its history slots, fields that clear it)
IDENTITY = {
    'pbd_axial_relaxation': (axial_relaxation, 'attached', ('endpoints',), 'relaxation_history'),
    'pbd_crease_strip': (crease_strip, 'attached', ('hinges',), 'crease_angle_valid'),
    'pbd_distance_plastic': (distance_plastic, 'attached', ('endpoints',), 'plastic_rest_length'),
    'pbd_guide_ring': (guide_ring, 'attached', ('chains',), 'ring_cursor'),
    'pbd_membrane_plasticity': (membrane_plasticity, 'attached', ('triangles',),
                                'membrane_rest, membrane_dissipation, membrane_failed'),
    'pbd_reel_chain': (reel_chain, 'attached', ('chains',), 'reel_available_length'),
    'pbd_region_twist': (region_twist, 'attached', ('membership', 'axis', 'rest_position'), 'twist_angle_valid'),
    'pbd_surface_growth': (surface_growth, 'attached', ('triangles',), 'growth_material'),
    'pbd_surface_slider': (surface_slider, 'attached', ('triangles', 'points'), 'slider_face, slider_weights'),
    'pbd_thermal_strain': (thermal_strain, 'attached', ('endpoints',), 'plastic_rest_length'),
    'pbd_volume_relaxation': (volume_relaxation, 'shells', ('endpoints',), 'relaxation_material_volume'),
}


@pytest.mark.parametrize('name', sorted(IDENTITY))
def test_configure_refuses_the_constants_that_name_history_slots(name):
    from neuron_sim.errors import OptionsError

    module, builder, constants, fields = IDENTITY[name]
    build = axial_creep.attached if builder == 'attached' else chamber_valves.shells
    sim = build(ops.Use(name, **module.CONSTANTS), carried=module.CARRIED)
    for constant in constants:
        with pytest.raises(OptionsError, match=f'{constant}.*{fields}'):
            sim.configure(name, **{constant: module.CONSTANTS[constant]})
    sim.configure(name, iterations=1)
