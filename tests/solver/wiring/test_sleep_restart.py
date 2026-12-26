"""sleep_restart as a tool: checkpoints of the attached sleep advance."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.sim import Sim
from neuron_sim.solver.sleep.sleep_restart import save_sleep
from neuron_sim.solver.sleep.sleep_step.static import FIELDS
from neuron_sim.solver.solver import Options, Sleep
from neuron_sim.types import make_data_class
from tests.solver.sleep.test_step_sleep_behaviour import PARAMS, XML

Batch = make_data_class(spec.name for spec in FIELDS)


def sleep_options(nenv=1):
    initial = dict(inv_mass=np.ones((nenv, 2), np.float32),
                   inv_inertia=np.broadcast_to(np.eye(3, dtype=np.float32), (nenv, 2, 3, 3)).copy(),
                   edges=np.zeros((nenv, 1, 2), np.int32) + np.array([0, 1], np.int32),
                   valid=np.ones((nenv, 1), np.bool_))
    return Options(sleep=Sleep(nbody=2, nedge=1, initial=initial, **PARAMS))


def sleep_sim(nenv=1):
    return Sim(XML, nenv, 'reference', options=(sleep_options(nenv),))


def test_sleep_restart_save_and_restore():
    sim = sleep_sim()
    solver = sim.solver('solver')
    sim.step(2)
    archive = sim.tool('sleep_restart')
    values = solver.read(*(spec.name for spec in FIELDS))
    expected = save_sleep(Batch(1, np.dtype(np.float32), **values))
    assert archive.keys() == expected.keys()
    for name in expected:
        assert_array_equal(archive[name], expected[name], name)
    sim.step(3)
    assert solver.read('sleeping')['sleeping'].all()
    written = sim.tool('sleep_restart', archive=archive)
    after = solver.read('quiet_time', 'sleeping')
    assert_array_equal(after['quiet_time'], archive['quiet_time'])
    assert_array_equal(after['sleeping'], archive['sleeping'])
    assert_array_equal(written['quiet_time'], archive['quiet_time'])
    assert not after['sleeping'].any()


def test_sleep_restart_needs_sleep():
    sim = Sim(XML, 1, 'reference', options=(Options(method='newton'),))
    with pytest.raises(ValueError, match='sleep'):
        sim.tool('sleep_restart')
