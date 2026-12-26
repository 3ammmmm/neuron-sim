"""Cable Options.parameters values are refused at attach when they are not numbers or overflow float32,
the precision of the cable program, naming the operator, the parameter and the value."""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.cable import solver
from neuron_sim.errors import OptionsError


@pytest.mark.simulator
@pytest.mark.parametrize('value, message', [
    (1e39, r'yield_tension=1e\+39 overflows float32'),
    ('abc', r"yield_tension must be finite and nonnegative .*got 'abc'"),
    (None, 'yield_tension must be finite and nonnegative .*got None'),
    (np.ones(2), 'yield_tension must be finite and nonnegative .*got array'),
    (True, 'yield_tension must be finite and nonnegative .*got True'),
    (-1., r'yield_tension must be finite and nonnegative .*got -1\.0'),
])
def test_plastic_stretch_parameters_refused(value, message):
    from neuron_sim.cable.wiring import cable_plastic_stretch as insert

    with pytest.raises(ValueError, match=message):
        insert.emitter(yield_tension=value)
    with pytest.raises(ValueError, match=message.replace('yield_tension', 'hardening')):
        insert.emitter(yield_tension=1., hardening=value)


@pytest.mark.simulator
def test_signed_parameters_refused():
    from neuron_sim.cable.wiring import cable_thermal_strain as insert

    with pytest.raises(ValueError, match=r'expansion=-1e\+39 overflows float32'):
        insert.emitter(expansion=-1e39)
    with pytest.raises(ValueError, match="expansion must be finite .*got 'x'"):
        insert.emitter(expansion='x')


@pytest.mark.simulator
@pytest.mark.parametrize('flow, message', [
    (5., 'fluid_acceleration must be three finite components'),
    ((1., 2.), 'fluid_acceleration must be three finite components'),
    (('a', 0, 0), 'fluid_acceleration must be three finite components'),
    ((0., 0., 1e39), r'fluid_acceleration=1e\+39 overflows float32'),
    ((0., np.nan, 0.), 'fluid_acceleration must be finite'),
])
def test_added_mass_flow_refused(flow, message):
    from neuron_sim.cable.wiring import cable_added_mass as insert

    with pytest.raises(ValueError, match=message):
        insert.emitter(fluid_density=1., area=1., fluid_acceleration=flow)


@pytest.mark.simulator
@pytest.mark.parametrize('parameters, message', [
    (dict(knots=(1e39,)), r'knots=1e\+39 overflows float32'),
    (dict(knots='abc'), 'knots must be a sequence of finite numbers'),
    (dict(knots=[[1.]]), 'knots must be a sequence of finite numbers'),
    (dict(knots=(.5, 1.), knot_times=('a', 'b')), 'knot_times must be increasing fractions'),
])
def test_reel_substeps_knots_refused(parameters, message):
    from neuron_sim.cable.wiring import cable_reel_substeps as insert

    with pytest.raises(ValueError, match=message):
        insert.emitter(.01, substeps=2, **parameters)


def _options(parameters):
    return SimpleNamespace(**{option: default for option, default in solver._VARIANT_FIELDS}, parameters=parameters)


@pytest.mark.parametrize('parameters, message', [
    ({'cable_plastic_stretch': 5}, r"parameters\['cable_plastic_stretch'\] is a mapping of keyword to value, got int"),
    ({'cable_plastic_stretch': {1: 2.}}, r"parameters\['cable_plastic_stretch'\] keywords are strings, got 1"),
    ([('cable_plastic_stretch', {})], 'parameters is a mapping'),
])
def test_parameters_that_are_not_mappings_are_refused(parameters, message):
    with pytest.raises(OptionsError, match=f'cable Options.parameters: {message}'):
        solver.Options._selected(_options(parameters))
