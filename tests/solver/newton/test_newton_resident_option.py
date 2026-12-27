"""``ns.solver.Options(newton_resident=True)``: what it accepts and refuses without a device.

The step it declares (newton_resident_plan in place of solve_newton) runs on device "trainium" only; the chip
test ``tests/chip/solver/test_newton_resident_option.py`` steps it.
"""

import pytest

from neuron_sim.errors import InvalidTypeError, OptionsError, UnsupportedSettingError
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import OPERATORS, Options

XML = """
<mujoco>
  <option iterations="3" ls_iterations="4" tolerance="1e-8">{flag}</option>
  <worldbody><body>
    <joint type="slide" axis="1 0 0" range="-1 1" frictionloss="1"/>
    <joint type="slide" axis="0 1 0" range="-1 1"/>
    <geom size=".1" mass="1"/>
  </body></worldbody>
</mujoco>"""
ISLANDS_OFF = XML.format(flag='<flag island="disable"/>')


def test_the_option_table_selects_the_plan_with_the_field():
    row = OPERATORS['newton_resident_plan']
    assert (row.mode, row.option, row.value) == ('step', 'newton_resident', True)
    assert Options().newton_resident is False


@pytest.mark.parametrize('value', [1, 'yes', None])
def test_the_field_is_a_bool(value):
    with pytest.raises(InvalidTypeError, match='newton_resident'):
        Options(newton_resident=value)


@pytest.mark.parametrize('settings', [dict(method='cg'), dict(method='pgs'), dict(method='tgs'),
                                      dict(noslip_iterations=2), dict(cone_groups=True)])
def test_another_solver_or_solve_replacement_is_refused(settings):
    with pytest.raises(OptionsError):
        Options(newton_resident=True, **settings)


@pytest.mark.parametrize('device', ['reference', 'simulator'])
def test_the_host_and_simulator_devices_are_refused(device):
    with pytest.raises(UnsupportedSettingError, match='trainium'):
        Sim(ISLANDS_OFF, 1, device, options=(Options(newton_resident=True),))
