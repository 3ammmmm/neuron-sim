"""sleep_after_noslip with Sleep(source="noslip"): the stepped solve and sleep advance against the operator."""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neuron_sim import ops
from neuron_sim.primitives.support import reference as support
from neuron_sim.sim import Sim
from neuron_sim.solver.sleep import step_sleep
from neuron_sim.solver.sleep.sleep_after_noslip.static import BINDING, SOLVE_READS
from neuron_sim.solver.sleep.sleep_step.static import BINDING as PORTS
from neuron_sim.solver.sleep.sleep_step.static import FIELDS
from neuron_sim.solver.solver import Options, Sleep, SleepEnergyLimits
from neuron_sim.types import make_data_class
from tests.solver.sleep.test_step_sleep_behaviour import PARAMS
from tests.solver.wiring.test_noslip_restart import XML
from tests.solver.wiring.test_noslip_sweep import ITERATIONS, QPOS, QVEL, solved

BODIES = np.array([1, 2])


def test_sleep_after_noslip_takes_model_velocities():
    sleep = Sleep(nbody=2, bodies=BODIES, source='noslip', **PARAMS)
    options = Options(method='newton', noslip_iterations=ITERATIONS, sleep=sleep)
    sim = Sim(XML, 1, 'reference', np.float64, options=(options,))
    sim.reset(qpos=QPOS, qvel=QVEL)
    entry = step_sleep.read(sim)
    sim.step()
    model, data, *_ = solved()
    linear, angular = support.jac(model, data, data.xipos[:, BODIES], BODIES)
    batch = make_data_class(dict.fromkeys(BINDING.reads + BINDING.writes))(
        1, np.float64, **{spec.name: entry[spec.name] for spec in FIELDS},
        **{'solve_' + name: getattr(data, name) for name in SOLVE_READS}, mapped=np.ones((1, 2), bool),
        body_jacobian=np.concatenate((linear, angular), axis=-1).swapaxes(-1, -2))
    linked = SimpleNamespace(**vars(step_sleep._config(sim._model)), solve=model)
    expected = ops.reference('sleep_after_noslip')(linked, batch)
    assert np.abs(expected.qvel).max() > 0
    actual = step_sleep.read(sim)
    for name in PORTS.writes:
        assert_allclose(actual[name], getattr(expected, name), rtol=1e-6, atol=1e-8, err_msg=name)
    assert_allclose(sim.read('qfrc_constraint')['qfrc_constraint'], expected.solve_qfrc_constraint,
                    rtol=1e-6, atol=1e-8)


def test_sleep_after_noslip_options_are_checked():
    with pytest.raises(ValueError, match='set bodies'):
        Sleep(nbody=2, source='noslip', **PARAMS)
    with pytest.raises(ValueError, match='leave decision'):
        Sleep(nbody=2, bodies=BODIES, source='noslip', decision='island_energy', energy=SleepEnergyLimits(1.),
              **PARAMS)
    with pytest.raises(ValueError, match='leave noslip unset'):
        Options(method='newton', noslip_iterations=1, noslip='sweep',
                sleep=Sleep(nbody=2, bodies=BODIES, source='noslip', **PARAMS))
    with pytest.raises(ValueError, match='bodies'):
        Sim(XML, 1, 'reference', options=(Options(method='newton', noslip_iterations=1,
                                             sleep=Sleep(nbody=2, bodies=[1, 5], source='noslip', **PARAMS)),))
