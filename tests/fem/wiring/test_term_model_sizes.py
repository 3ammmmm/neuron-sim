"""The terms advance adds its own model sizes and never meets a size the loaded model already has."""

import numpy as np

from neuron_sim import fem, ops
from neuron_sim.fem.core import fem_step_state as state
from neuron_sim.sim import Sim
from tests.fem.core.test_fem_step_state import _case
from tests.fem.core.test_step_fem_behaviour import XML
from tests.fem.wiring.test_fem_surface_load import boundary

TERM_SIZES = ('nfem_cavity', 'nfem_pair', 'nfem_branch')


def test_term_sizes_have_their_own_names():
    import mujoco

    model = mujoco.MjModel.from_xml_string(XML)
    named = {size for spec in state.MODEL_FIELDS + state.TERM_FIELDS for size in spec.shape if isinstance(size, str)}
    assert set(TERM_SIZES) <= named
    assert not {name for name in named if hasattr(model, name)}


def test_one_load_term_attaches_to_a_sim_built_from_xml():
    mesh, data = _case()
    sim = Sim(XML, data.nenv, 'cpu')
    pairs = sim._model.sizes['npair']
    load = dict(faces=boundary(mesh, data).faces, pressure=2., traction=np.array([0, .5, 0], np.float32))
    sim.attach(fem.Options(mesh, data, terms=(ops.Use('fem_surface_load', **load),)))
    sizes = sim._model.sizes
    assert sizes['npair'] == pairs
    assert {name: sizes[name] for name in TERM_SIZES} == dict.fromkeys(TERM_SIZES, 0)
    sim.step()
    assert np.all(np.isfinite(sim.solver('fem').read('position')['position']))
