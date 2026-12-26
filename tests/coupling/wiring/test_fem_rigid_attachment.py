"""fem_rigid_attachment selected as the exchange of the fem-rigid link, against the reference on the same state."""

from functools import partial

from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim.coupling.fem_rigid import fem_rigid_step
from tests.coupling.fem_rigid.test_fem_rigid_step_behaviour import _scene
from tests.coupling.wiring.test_cable_rigid_heat import build
from tests.coupling.wiring.test_cloth_rigid_coupling import record


def test_fem_rigid_attachment(monkeypatch):
    calls, original = record(monkeypatch, 'fem_rigid_attachment')
    start = partial(_scene, 3, 'reference', False, (0, 1))
    plain, _, _, _ = build(fem_rigid_step, ('fem', 'rigid'), start)
    attached, _, _, _ = build(fem_rigid_step, ('fem', 'rigid'), start, variant='fem_rigid_attachment')
    plain.step()
    attached.step()
    (args, kwargs), = calls
    expected = original(*args, **kwargs)
    names = ('link_active_id', 'link_point_force', 'link_anchor_position', 'position', 'velocity', 'qfrc_coupling')
    actual = attached.solver('coupling').read(*names)
    assert_array_equal(actual['link_point_force'][:, 0], expected.point_force)
    assert_array_equal(actual['link_anchor_position'][:, 0], expected.anchor_position)
    loads = plain.solver('coupling').read(*names)
    assert_array_equal(actual['link_active_id'], loads['link_active_id'])
    for name in names[1:]:
        assert_allclose(actual[name], loads[name], rtol=1e-5, atol=1e-6, err_msg=name)
