"""The sensors Options interval and delay are refused with the field name and the value when they are not
finite nonnegative seconds or are neither a scalar nor one value per sensor."""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.errors import OptionsError
from neuron_sim.sensors.core.sensor_schedule import static


def _model(nsensor=3):
    return SimpleNamespace(nsensor=nsensor, opt=SimpleNamespace(timestep=.002, disableflags=0),
                           sensor_interval=np.zeros((nsensor, 2)), sensor_delay=np.zeros(nsensor),
                           sensor_adr=np.arange(nsensor), sensor_dim=np.ones(nsensor, int))


@pytest.mark.parametrize('field', ['interval', 'delay'])
def test_wrong_length_is_refused_by_name(field):
    with pytest.raises(OptionsError, match=rf'sensors Options\.{field}: {field} has shape \(2,\); expected a scalar or '
                                           r'\(3,\), one per sensor'):
        static.channels(_model(), **{field: [.004, .006]})


@pytest.mark.parametrize('field', ['interval', 'delay'])
@pytest.mark.parametrize('bad', [-.002, np.nan, np.inf, 'x', [.002, None, .002], True])
def test_bad_seconds_are_refused_by_name(field, bad):
    with pytest.raises(OptionsError, match=f'sensors Options.{field}: {field} must be finite nonnegative seconds, got'):
        static.channels(_model(), **{field: bad})


def test_clock_capacity_names_the_sensor():
    with pytest.raises(ValueError, match='clock capacity: sensor 1 has interval'):
        static.channels(_model(), delay=[0, 10., 0])


def test_scalar_and_per_sensor_values_pass():
    assert len(static.channels(_model(), interval=.004, delay=[0, .002, .004])) == 3
