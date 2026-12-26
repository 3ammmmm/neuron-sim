"""Thermal strain selected as the axial law of the cable advance: the nodal loads of the step match the operator
on the restored state with the node temperatures, which the step keeps as the previous ones."""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.cable.wiring import cable_thermal_strain as insert
from tests.cable.core import test_cable_step_entry as cases
from tests.cable.wiring.test_cable_buoyancy import COUNT, close
from tests.cable.wiring.test_cable_heat import temperatures
from tests.cable.wiring.test_cable_plastic_stretch import advanced, chains, first_frame, loads

THERMAL = dict(expansion=0.002, reference_temperature=290)
SIGNED = (THERMAL, dict(expansion=1e-4, reference_temperature=-20),
          dict(expansion=-0.002, reference_temperature=290))


@pytest.mark.simulator
@pytest.mark.parametrize('settings', SIGNED, ids=('positive', 'negative-reference', 'negative-expansion'))
def test_thermal_strain_axial_law(settings):
    """The step matches the operator, a negative reference temperature or expansion coefficient included."""
    target, controls, state, response = first_frame()
    temperature = temperatures(COUNT)
    previous = temperature - 2
    got = advanced(target, controls, axial='thermal', parameters={'cable_thermal_strain': settings},
                   state={'cable_node_temperature': temperature, 'cable_previous_temperature': previous})
    law = ops.reference('cable_thermal_strain')
    for index, nodes, edges in chains(state):
        slots = nodes[:-1]
        want = law(state.position[index][None], state.velocity[index][None], edges,
                   state.reference_length[index][slots], controls['stiffness'], controls['damping'],
                   settings['expansion'], temperature[index][None], previous[index][None],
                   settings['reference_temperature'], cases.DT, fixed=state.fixed[index][None], tension_only=False)
        assert np.any(want.thermal_extension != 0)
        close(got['node_force'][index][nodes], (want.node_force[0] + loads(controls, response, index))[nodes])
    close(got['cable_previous_temperature'], temperature)
    close(got['cable_node_temperature'], temperature)


@pytest.mark.simulator
def test_thermal_strain_previous_defaults_to_initial_temperature():
    """Without ``cable_previous_temperature`` the first step starts from the given node temperatures: no thermal
    rate enters the damping."""
    target, controls, state, response = first_frame()
    temperature = temperatures(COUNT)
    got = advanced(target, controls, axial='thermal', parameters={'cable_thermal_strain': THERMAL},
                   state={'cable_node_temperature': temperature})
    law = ops.reference('cable_thermal_strain')
    for index, nodes, edges in chains(state):
        slots = nodes[:-1]
        want = law(state.position[index][None], state.velocity[index][None], edges,
                   state.reference_length[index][slots], controls['stiffness'], controls['damping'],
                   THERMAL['expansion'], temperature[index][None], temperature[index][None],
                   THERMAL['reference_temperature'], cases.DT, fixed=state.fixed[index][None], tension_only=False)
        close(got['node_force'][index][nodes], (want.node_force[0] + loads(controls, response, index))[nodes])
    close(got['cable_previous_temperature'], temperature)


@pytest.mark.simulator
@pytest.mark.parametrize('parameters, message', [
    ({}, 'needs'),
    ({'reference_temperature': 1.}, 'needs'),
    ({'expansion': 1e-5, 'stiffness': 1.}, 'takes no parameter stiffness'),
    ({'expansion': float('nan')}, 'expansion must be finite'),
    ({'expansion': True}, 'expansion must be finite'),
    ({'expansion': 1e-5, 'reference_temperature': float('inf')}, 'reference_temperature must be finite'),
    ({'expansion': 1e-5, 'tension_only': 1}, 'tension_only must be a bool'),
])
def test_thermal_strain_parameters_refused(parameters, message):
    with pytest.raises(ValueError, match=message):
        insert.emitter(**parameters)


@pytest.mark.simulator
def test_thermal_strain_parameters_signed():
    """Negative constants are kept as given; the reference temperature defaults to 0."""
    emit = insert.emitter(expansion=-1e-5, reference_temperature=-20)
    assert emit.keywords == dict(tension_only=False, expansion=-1e-5, reference_temperature=-20.)
    assert insert.emitter(expansion=1e-5).keywords['reference_temperature'] == 0.
