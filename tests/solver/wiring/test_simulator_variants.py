"""Solver variants on the simulator: the selected reference solve runs on the host inside the simulated step."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neuron_sim import ops
from neuron_sim.runtime import launcher
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Options
from tests.solver.pgs.test_pgs_solve import FLOOR, scene
from tests.solver.wiring import test_noslip_sweep as noslip
from tests.solver.wiring import test_pgs_anisotropic as pgs
from tests.solver.wiring import test_tgs_active_rows as tgs

CASES = {
    'pgs_anisotropic': (lambda: scene(FLOOR + pgs.BOX)[0], pgs.QPOS, pgs.QVEL,
                        Options(method='pgs', pgs_contact='anisotropic'), 'pgs_solve'),
    'noslip_sweep': (lambda: noslip.XML, noslip.QPOS, noslip.QVEL,
                     Options(method='newton', noslip_iterations=noslip.ITERATIONS, noslip='sweep'), 'step_noslip'),
    'tgs_stick': (lambda: tgs.XML, tgs.QPOS, tgs.QVEL,
                  Options(method='tgs', tgs_friction='stick', **tgs.SETTINGS), 'step_tgs'),
}


def stepped(device, source, qpos, qvel, options):
    sim = Sim(source, len(qpos), device, options=(options,))
    sim.reset(qpos=qpos.astype(np.float32), qvel=qvel.astype(np.float32))
    sim.step()
    return sim


@pytest.mark.simulator
@pytest.mark.parametrize('name', sorted(CASES))
def test_variant_runs_on_the_host(name):
    source, qpos, qvel, options, segment = CASES[name]
    source = source()
    sim = stepped('sim', source, qpos, qvel, options)
    records = [record for record in launcher.last_run()['steps'] if record['segment'] == segment]
    assert [(record['execution'], record['kernel']) for record in records] == [('host', ops.label(segment, 'host'))]
    numpy_ref = stepped('reference', source, qpos, qvel, options)
    actual, expected = sim.read('qpos', 'qvel'), numpy_ref.read('qpos', 'qvel')
    for field in ('qpos', 'qvel'):
        assert_allclose(actual[field], expected[field], rtol=1e-4, atol=1e-5, err_msg=field)
