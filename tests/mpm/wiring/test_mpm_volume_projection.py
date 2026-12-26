"""Volume projection as an after term of the MPM advance, against the operator on the stepped frame.

``scene_sim`` (also used by the other MPM wiring tests) attaches the MPM frame of
``tests.mpm.core.test_mpm_step_entry._scene`` to a reference ``Sim`` with the same numerics.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.mpm.core.test_mpm_step_entry import _scene

XML = ('<mujoco><option timestep=".0625" gravity="0 0 -1"/><custom>{}</custom>'
       '<worldbody><body><joint type="slide"/><geom size=".1" mass="1"/></body></worldbody></mujoco>')


def scene_sim(nenv=2, *, fiber=False, nplane=None, **options):
    """Return ``(sim, state)``: a reference Sim with the ``_scene`` frame attached through ``ns.mpm.Options``.

    ``nplane`` boundary planes beyond those of ``_scene`` are floors at z = 0 (normal +z, contact
    distance .05) whose walls move with velocity (.25, 0, 0).
    """
    nplane = int(fiber) if nplane is None else nplane
    sizes = dict(nparticle=3, grid_shape='3 2 2', nneighbor=8, nplane=nplane)
    if fiber:
        sizes.update(ngroup=1, fiber_materials='1 0 0 1 1 2 0 1 0 .5 1 4')
    numeric = ''.join(f'<numeric name="mpm_{name}" data="{value}"/>' for name, value in sizes.items())
    sim = Sim(XML.format(numeric), nenv=nenv, device='reference')
    _, _, source = _scene(nenv, fiber)
    layout = ns.mpm.layout(sim)
    state = {}
    for name, shape in layout.shapes.items():
        given = getattr(source, name)
        state[name] = given.astype(layout.dtypes[name]) if given.shape == shape else np.zeros(shape, layout.dtypes[name])
    if nplane and not fiber:
        state['normal'][..., 2] = 1
        state['distance'][:] = .05
        state['wall_velocity'][..., 0] = .25
        state['enabled'][:] = True
    sim.attach(ns.mpm.Options(state=state, fibers=fiber, **options))
    return sim, state


def test_after_term_matches_operator():
    plain, _ = scene_sim()
    sim, _ = scene_sim(terms=(ops.Use('mpm_volume_projection', strength=.5),))
    plain.step()
    sim.step()
    frame = plain.solver('mpm').read()
    expected = ops.reference('mpm_volume_projection')(
        frame['deformation_gradient'], frame['reference_volume'], np.zeros(frame['particle_valid'].shape, np.int32),
        frame['node_index'], frame['weight'], frame['particle_valid'], frame['neighbor_valid'],
        frame['grid_mass'].shape[1], 1, strength=.5)
    actual = sim.solver('mpm').read('deformation_gradient', 'volume_ratio')
    used = ~expected.invalid
    assert used.any() and expected.invalid.any()
    assert_array_equal(actual['deformation_gradient'][used], expected.deformation_gradient[used])
    assert_array_equal(actual['volume_ratio'][used], expected.volume_ratio[used])
    assert_array_equal(actual['deformation_gradient'][~used], frame['deformation_gradient'][~used])
    assert_array_equal(actual['volume_ratio'][~used], frame['volume_ratio'][~used])


def test_strength_is_required():
    with pytest.raises(ValueError, match='strength'):
        scene_sim(terms=('mpm_volume_projection',))
