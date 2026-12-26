"""cloth_wet_anchor selected as the cloth advance and exchange of the cloth-rigid link, against the reference on
the same state."""

from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.coupling.cloth_rigid import cloth_rigid_step
from tests.coupling.cloth_rigid.test_cloth_rigid_step_behaviour import _case, _start
from tests.coupling.wiring.test_cable_rigid_heat import build
from tests.coupling.wiring.test_cloth_rigid_coupling import record


@pytest.mark.simulator
def test_cloth_wet_anchor(monkeypatch):
    calls, original = record(monkeypatch, 'cloth_wet_anchor', 'cloth_wet_anchor')
    mesh, frames = _case(3, True)
    snapshot = frames[0][0]
    moisture = np.full((3, mesh.nface), .25, np.float32)
    moisture[1] = .5
    material = ops.Use('cloth_wet_anchor', reference=snapshot.position[0, :, :2].copy(), alpha_warp=.5,
                       alpha_weft=-.25, warp=4., weft=8., shear=2.)
    sim = build(cloth_rigid_step, ('cloth', 'rigid'), partial(_start, 'reference', mesh, frames[0]), variant=material,
                moisture=moisture)
    sim.step()
    assert len(calls) == 3
    actual = sim.solver('coupling').read('cloth_position', 'cloth_velocity', 'exchange_active_id',
                                         'exchange_point_force', 'moisture')
    assert_array_equal(actual['moisture'], moisture)
    for env, (args, kwargs) in enumerate(calls):
        expected = original(*args, **kwargs)
        assert_array_equal(actual['cloth_position'][env], expected.cloth.position[0])
        assert_array_equal(actual['cloth_velocity'][env], expected.cloth.velocity[0])
        rows = np.flatnonzero(actual['exchange_active_id'][env] >= 0)
        assert_array_equal(actual['exchange_point_force'][env, rows], expected.attachment.point_force[0])
    sim.solver('coupling').write(moisture=np.zeros_like(moisture))
    assert_array_equal(sim.solver('coupling').read('moisture')['moisture'], 0)
