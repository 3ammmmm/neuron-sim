"""The link tools and queries refuse a coupling whose links all join attached topics with a ValueError that names
what is attached."""

import pytest

import neuron_sim as ns
from neuron_sim.sim import Sim
from tests.coupling.wiring.test_fem_pbd_binding import NENV, XML, topics


def test_joined_only_coupling_is_refused_by_link_tools_and_queries():
    sim = Sim(XML, NENV, 'reference')
    sim.attach(*topics(), ns.coupling.Options(ns.coupling.Link('fem', 'pbd')))
    assert sim.solver('coupling').pair is None
    with pytest.raises(ValueError, match='needs the pbd-rigid link; attached: only links that join attached topics'):
        sim.tool('pbd_rigid_restore')
    with pytest.raises(ValueError, match='attached: only links that join attached topics'):
        sim.query('fluid_reaction_sources')
