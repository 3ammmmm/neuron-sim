"""fluid_reaction_sources as a query of the sph-rigid and mpm-rigid links."""

from types import SimpleNamespace

import numpy as np

import neuron_sim as ns
from neuron_sim.coupling.mpm_rigid import mpm_rigid_step
from neuron_sim.coupling.sph_rigid import sph_rigid_step as coupled
from neuron_sim.coupling.sph_rigid.fluid_reaction_sources import bind_mpm_sources, bind_sph_sources
from neuron_sim.runtime import step_extension
from tests.coupling.mpm_rigid.test_mpm_rigid_step_behaviour import _sim
from tests.coupling.wiring.test_sph_wall_binding import bodies, sph_link


def test_fluid_reaction_sources_sph():
    count = 3
    sim, _, owner = sph_link(count)
    sim.step()
    sources = sim.query('fluid_reaction_sources')
    expected = bind_sph_sources(1, coupled.read_state(sim), env_id=np.arange(count), body_id=bodies(sim, count),
                                boundary_id=np.zeros((count, 1), np.int32), wall_body_id=owner)
    assert sources == expected
    assert any(source is not None for row in sources.slots for source in row)


def test_fluid_reaction_sources_mpm(monkeypatch):
    def attach(sim, values, axes, *, local_anchor):
        sim.attach(ns.coupling.Options(ns.coupling.Link('mpm', 'rigid', values=values, axes=axes,
                                                        local_anchor=local_anchor)))

    monkeypatch.setattr(mpm_rigid_step, 'enable', attach)
    sim = _sim('reference', 'support', 3)
    sim.step()
    state = step_extension.read_state(sim)
    sources = sim.query('fluid_reaction_sources', motion_version=5)
    exchanged = dict(state, contact_version=state['contact_version'] - 1)
    assert sources == bind_mpm_sources(5, SimpleNamespace(**exchanged), grid_version=state['grid_version'])
