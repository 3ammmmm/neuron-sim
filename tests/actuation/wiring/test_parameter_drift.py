import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.actuation.wiring.test_implicit_pd_restart import XML


def test_parameter_drift_tool():
    sim = Sim(XML, 4, 'reference')
    rng = np.random.default_rng(3)
    arguments = dict(baseline=np.array([1, -.5], np.float32),
                     bias=rng.standard_normal((4, 2), dtype=np.float32),
                     innovation=rng.standard_normal((4, 2), dtype=np.float32),
                     tau=np.array([.5, 2], np.float32), sigma=np.array([.25, 1], np.float32),
                     bounds=np.array([[0, 2], [-2, 1]], np.float32))
    result = sim.tool('parameter_drift', **arguments, frozen=np.array([False, True, False, False]))
    value, bias = ops.reference('parameter_drift')(
        arguments['baseline'], arguments['bias'], arguments['innovation'], sim._model.opt.timestep,
        arguments['tau'], arguments['sigma'], arguments['bounds'], frozen=np.array([False, True, False, False]))
    assert_array_equal(result['parameter'], value, strict=True)
    assert_array_equal(result['bias'], bias, strict=True)
