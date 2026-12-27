"""The friction-only assembly-and-finish kernel against the friction rows reference followed by the reference finish."""

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.core.constraint_assemble.reference import finish
from neuron_sim.constraint.core.constraint_friction import reference as friction
from neuron_sim.constraint.core.constraint_friction.static import BINDING as FRICTION
from neuron_sim.constraint.core.constraint_friction.static import STAGES
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from tests.support import fixtures as testing

XML = '''<mujoco><worldbody><body>
  <joint name="slide" type="slide" frictionloss=".25"/><geom size=".2" mass="1" contype="0" conaffinity="0"/>
  <body pos=".5 0 0"><joint name="hinge" type="hinge" axis="0 1 0" frictionloss=".125"/>
    <geom size=".1" mass=".5" contype="0" conaffinity="0"/></body>
  </body></worldbody><tendon>
  <fixed name="cable" frictionloss=".5" solreffriction="-20 -8"><joint joint="slide" coef="2"/>
    <joint joint="hinge" coef="-.5"/></fixed></tendon></mujoco>'''


def _case(nenv, frictionloss=None):
    mjm = mujoco.MjModel.from_xml_string(XML)
    if frictionloss is not None:
        mjm.dof_frictionloss[:] = frictionloss
    model = loader.put_model(mjm).cast(np.float32)
    layout = make_constraint_layout(model)
    assert layout.nf == layout.nefc_max == 3
    sources = testing.states(mjm, 4, seed=21)
    staged = testing.staged(mjm, sources, *STAGES)
    data = loader.put_data(mjm, [staged[index % 4] for index in range(nenv)], model, np.float32)
    return model, data


def _check(model, data, G):
    from neuron_sim.constraint.core import friction_finish
    from tests.support import kernel_contract_checks as _testing

    kernel = friction_finish.build(model, G)
    with _testing.simulator_only():
        actual = kernel.simulate(data)
    expected = finish(model, friction.run(model, data))
    rows = {name: getattr(actual, name) for name in FRICTION.writes}
    _testing.assert_kernel_fields('constraint_friction', '*', rows, {name: getattr(expected, name) for name in rows})
    _testing.assert_kernel_fields('constraint_assemble', '*', {name: getattr(actual, name) for name in ('efc_D', 'efc_aref')},
                                  {name: getattr(expected, name) for name in ('efc_D', 'efc_aref')})
    assert np.any(expected.efc_aref != 0)
    return actual


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_kernel(nenv):
    model, data = _case(nenv)
    _check(model, data, 2 if nenv > 128 else 1)


@pytest.mark.simulator
def test_frictionloss_change():
    model, data = _case(7)
    before = _check(model, data, 1)
    changed, data = _case(7, [.5, .375])
    after = _check(changed, data, 1)
    assert np.any(before.efc_frictionloss != after.efc_frictionloss)
