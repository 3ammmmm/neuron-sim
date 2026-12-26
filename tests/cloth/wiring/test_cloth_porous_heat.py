"""cloth_porous_heat as a term: warm air pushed through the fabric heats cloth_temperature after each step."""

from neuron_sim import ops
from tests.cloth.wiring import case

CONSTANTS = dict(pressure_minus=2., pressure_plus=1., temperature_minus=320., temperature_plus=290., porosity=.5,
                 impedance=2., volumetric_heat_capacity=1200., effectiveness=.5)
USE = ops.Use('cloth_porous_heat', **CONSTANTS)
FIELDS = {'cloth_temperature': 300., 'cloth_heat_capacity': 10.}


def expected(state):
    temperature = state['cloth_temperature'].copy()
    for row, count in enumerate(state['count']):
        live = (slice(row, row + 1), slice(None, count))
        temperature[row, :count] = ops.reference('cloth_porous_heat')(
            state['position'][live], state['faces'][row], state['cloth_temperature'][live],
            state['cloth_heat_capacity'][live], **CONSTANTS, dt=case.DT).temperature[0]
    return {'cloth_temperature': temperature}


def test_cloth_porous_heat_term():
    model, snapshot = case.panel()
    _, called, after = case.check_after_term(model, snapshot, USE, expected, fields=FIELDS)
    assert (called['cloth_temperature'] != 300).any()
    assert (after['cloth_temperature'] != 300).any()
