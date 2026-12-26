"""Solver Options checks at attach that do not depend on one solve."""

import pytest

from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Options

XML = '''<mujoco><option timestep=".125" gravity="0 0 0"/>
  <worldbody><geom type="plane" size="4 4 1"/>
    <body pos="0 0 .19"><freejoint/><geom type="box" size=".2 .2 .2" mass="2"/></body>
  </worldbody></mujoco>'''


def test_tgs_load_steps_are_refused_on_cpu_at_attach():
    """load_steps run in the resident plan only: a cpu Sim refuses them when attached, not at the first step."""
    with pytest.raises(NotImplementedError, match='trainium'):
        Sim(XML, 1, 'cpu', options=(Options(method='tgs', substeps=2, load_steps=(0,)),))


@pytest.mark.simulator
def test_tgs_load_steps_are_refused_on_the_simulator_at_attach():
    with pytest.raises(NotImplementedError, match='trainium'):
        Sim(XML, 1, 'simulator', options=(Options(method='tgs', substeps=2, load_steps=(0,)),))


@pytest.mark.parametrize('method', [None, 'newton', 'cg', 'pgs', 'tgs'])
@pytest.mark.parametrize('iterations', [2.5, -1, True])
def test_iterations_are_a_nonnegative_integer(method, iterations):
    """A float, a negative count or a bool is refused when the options are made, for every solve."""
    with pytest.raises(ValueError, match='iterations is a nonnegative integer'):
        Options(method=method, iterations=iterations)


def test_zero_iterations_are_accepted():
    import numpy as np

    for iterations in (0, np.int64(3)):
        Options(method='newton', iterations=iterations)
