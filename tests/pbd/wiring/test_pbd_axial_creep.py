"""pbd_axial_creep as a term of the PBD step, against the operator on the continued step.

The helpers here build the two-environment PBD scene (the second environment disabled) and are
imported by the other wiring tests.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.pbd.wiring.common import continued
from neuron_sim.sim import Sim
from tests.pbd.core.test_pbd_step_state import MIXED, scene
from tests.runtime.test_step_extension_behaviour import XML

NENV = 2
ENABLED = np.array([True, False])
EDGES = MIXED.endpoints('distance')
HINGES = np.array([[2, 1, 0, 3]])


def rows(values, dtype=np.float64):
    """``values`` repeated for every environment."""
    return np.repeat(np.asarray(values, dtype)[None], NENV, axis=0)


def attached(*terms, carried=None):
    """A Sim with the PBD advance and ``terms`` switched on; the second environment is disabled."""
    inputs = scene(NENV)
    del inputs['timestep']
    sim = Sim(XML, nenv=NENV, dtype=np.float64)
    sim.attach(ns.pbd.Options(MIXED, **inputs, terms=terms, carried=carried))
    sim.solver('pbd').write(enabled=ENABLED)
    return sim


def advanced():
    """The PBD state after one step without terms: the state a term starts from."""
    sim = attached()
    sim.step()
    return sim.solver('pbd').read()


def start(state):
    """Node inputs of an operator that continues the step just taken."""
    step, position, velocity, acceleration = continued(state['timestep'], state['position'],
                                                       state['original_position'])
    return dict(timestep=step, position=position, velocity=velocity, acceleration=acceleration,
                inv_mass=state['inv_mass'], valid=state['valid'])


def compare(sim, expected, unchanged):
    """The enabled environment holds ``expected``, the disabled one ``unchanged`` (field -> batch array)."""
    actual = sim.solver('pbd').read(*expected)
    for name, value in expected.items():
        if actual[name].dtype.kind == 'f':
            assert_allclose(actual[name][ENABLED], value[ENABLED], rtol=1e-12, atol=1e-14)
        else:
            assert_array_equal(actual[name][ENABLED], value[ENABLED])
        assert_array_equal(actual[name][~ENABLED], unchanged[name][~ENABLED])


CONSTANTS = dict(original_length=rows([2, 3]), compliance=rows([1e-3, 0]), endpoints=EDGES,
                 constraint_valid=rows([True, True], bool), iterations=2, material_id=rows([0, 0], np.int64),
                 threshold=rows([.5, .5]), creep_time=rows([2, 2]), min_ratio=rows([.5, .5]),
                 max_ratio=rows([1.5, 1.5]))
CARRIED = dict(creep_rest_length=rows([2, 3]), creep_accumulated=rows([0, 0]), creep_stress=rows([2, -1]))


def test_axial_creep_continues_the_step():
    state = advanced()
    sim = attached(ops.Use('pbd_axial_creep', **CONSTANTS), carried=CARRIED)
    sim.step()
    history = ops.reference('pbd_axial_creep', 'AxialCreepHistory')(
        CONSTANTS['material_id'], np.sort(EDGES, axis=1), CONSTANTS['original_length'],
        CARRIED['creep_rest_length'], CARRIED['creep_accumulated'])
    result = ops.reference('pbd_axial_creep')(**start(state), **CONSTANTS, stress=CARRIED['creep_stress'],
                                              history=history)
    compare(sim, {'position': result.position, 'velocity': result.velocity,
                  'creep_rest_length': result.history.rest_length,
                  'creep_accumulated': result.history.accumulated_creep},
            {'position': state['position'], 'velocity': state['velocity'], **CARRIED})


def test_axial_creep_needs_its_constants_and_carried_fields():
    with pytest.raises(ValueError, match='carried fields missing'):
        attached(ops.Use('pbd_axial_creep', **CONSTANTS))
    with pytest.raises(ValueError, match='constants'):
        attached(ops.Use('pbd_axial_creep'), carried=CARRIED)


def test_configure_refuses_the_creep_identity_and_names_the_history():
    from neuron_sim.errors import OptionsError

    sim = attached(ops.Use('pbd_axial_creep', **CONSTANTS), carried=CARRIED)
    sim.step()
    for constant, value in (('original_length', rows([1, 3])), ('material_id', rows([1, 0], np.int64)),
                            ('endpoints', EDGES[::-1].copy())):
        with pytest.raises(OptionsError, match=f'{constant}.*creep_rest_length, creep_accumulated'):
            sim.configure('pbd_axial_creep', **{constant: value})
    sim.configure('pbd_axial_creep', threshold=rows([.25, .25]))
