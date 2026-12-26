"""Topics composed in one step: hooks that see other topics' declarations, resets that keep a publication, terms
whose constants have no default."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim.io.state import step_batch_views
from neuron_sim.render.export import step_pose_export
from neuron_sim.runtime import attach
from neuron_sim.sim import Sim

NENV = 2


def test_channels_attach_after_the_noslip_declaration():
    import mujoco

    # NoSlip runs after a Newton solve with islands disabled (step_noslip); the humanoid keeps MuJoCo's default
    # islands, so they are turned off here
    mjm = mujoco.MjModel.from_xml_path(str(ns.asset('humanoid')))
    mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND
    sim = Sim(mjm, NENV, 'reference')
    sim.attach(ns.solver.Options(noslip_iterations=1), ns.actuation.Options(channels=(ns.actuation.Channel(0),)))
    sim.step()
    assert np.isfinite(sim.read('qvel')['qvel']).all()


def test_view_reset_keeps_the_publication():
    sim = Sim(ns.asset('pendula'), NENV, 'reference')
    step_batch_views.enable(sim)
    sim.step()
    published = {name: getattr(sim._data, name).copy() for name in ('view_values', 'view_header')}
    step_batch_views.reset(sim, [1])
    for name, value in published.items():
        assert_array_equal(getattr(sim._data, name), value)


def test_pose_reset_counts_the_generation_up():
    sim = Sim(ns.asset('pendula'), NENV, 'reference')
    step_pose_export.enable(sim)
    sim.step()
    step_pose_export.reset(sim, [1])
    step_pose_export.reset(sim, [1])
    frame = step_pose_export.read(sim)
    assert_array_equal(frame.generation, [0, 2])
    assert_array_equal(frame.frame, [1, 0])


def test_term_constants_without_default_are_refused():
    with pytest.raises(ValueError, match='constants: missing'):
        attach.resolve('coupling', ns.coupling.Solver.OPERATORS, ('fem_pbd_binding',))


def test_step_row_names_the_call_that_selects_it():
    """A step option whose glue has constants is selected with ns.ops.Use; the refusal names that call."""
    with pytest.raises(ValueError, match=r"Options\(advance=ns\.ops\.Use\('fem_mixed_pressure', bulk=\.\.\., "
                                         r"shear=\.\.\., rounds=\.\.\.\)\)"):
        attach.resolve('fem', ns.fem.Solver.OPERATORS, ('fem_mixed_pressure',), ns.fem.Solver.OPTION_GLUE)


def test_link_step_row_names_the_link_that_selects_it():
    """A coupling step row runs inside the step of a link; the refusal names the ns.coupling.Link call."""
    with pytest.raises(ValueError, match=r"select it with Options\(ns\.coupling\.Link\('cable', 'rigid', \.\.\.\)\)"):
        attach.resolve('coupling', ns.coupling.Solver.OPERATORS, ('cable_rigid_step',), ns.coupling.Solver.OPTION_GLUE)
