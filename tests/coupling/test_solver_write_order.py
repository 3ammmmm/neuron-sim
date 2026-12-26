"""A coupling write that the pair refuses leaves the link's side fields (``slider_arc_length``, ``moisture``) as
they were: they are checked first and stored after the pair's write."""

from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim import ops
from neuron_sim.errors import FieldError, OptionsError


def _slider_sim():
    from tests.coupling.wiring.test_cable_rigid_heat import _sim
    from tests.coupling.wiring.test_cable_rigid_slider import slider

    return _sim(3, slider=slider(3))


def _arc(sim):
    return sim.solver('coupling').read('slider_arc_length')['slider_arc_length']


def test_cable_rigid_nan_target_row_keeps_slider_arc_length():
    sim = _slider_sim()
    sim.step()
    before = _arc(sim)
    target = {name: np.array(value, copy=True) for name, value in sim.solver('coupling')._cable.read().items()}
    target['arc'][0] = np.nan                    # environment 0 did not diverge, so the row is a user error
    with pytest.raises(ValueError, match=r'environments \[0\] hold NaN or Inf'):
        sim.solver('coupling').write(target=target, slider_arc_length=np.full_like(before, .5))
    assert_array_equal(_arc(sim), before)


@pytest.mark.parametrize('controls, message', [
    (dict(stiffness=np.nan), r"controls\['stiffness'\] must be finite and nonnegative"),
    (dict(damping=-1.), r"controls\['damping'\] must be finite and nonnegative"),
    (dict(stifness=1.), r"unknown controls \['stifness'\]"),
])
def test_cable_rigid_bad_control_keeps_slider_arc_length(controls, message):
    sim = _slider_sim()
    before = _arc(sim)
    with pytest.raises(OptionsError, match=message):
        sim.solver('coupling').write(slider_arc_length=np.full_like(before, .5), **controls)
    assert_array_equal(_arc(sim), before)
    sim.solver('coupling').write(slider_arc_length=np.full_like(before, .5))
    assert_array_equal(_arc(sim), .5)


def test_cable_rigid_wrong_slider_arc_length_binds_no_control():
    sim = _slider_sim()
    stored = sim.solver('coupling')._cable._stored().get('drive_speed', 'drive_speed')
    before = getattr(sim._data, stored).copy()
    with pytest.raises(ValueError, match='slider_arc_length: expected shape'):
        sim.solver('coupling').write(speed=.5, slider_arc_length=np.zeros((3, 1), np.float64))
    assert_array_equal(getattr(sim._data, stored), before)


def _wet_cloth_sim():
    """A cloth-rigid link with the wet variant: the Sim, the mesh, the first frame and the starting moisture."""
    from neuron_sim.coupling.cloth_rigid import cloth_rigid_step
    from tests.coupling.cloth_rigid.test_cloth_rigid_step_behaviour import _case, _start
    from tests.coupling.wiring.test_cable_rigid_heat import build

    mesh, frames = _case(3, True)
    snapshot, links = frames[0]
    moisture = np.full((3, mesh.nface), .25, np.float32)
    material = ops.Use('cloth_wet_anchor', reference=snapshot.position[0, :, :2].copy(), alpha_warp=.5,
                       alpha_weft=-.25, warp=4., weft=8., shear=2.)
    sim = build(cloth_rigid_step, ('cloth', 'rigid'), partial(_start, 'reference', mesh, frames[0]), variant=material,
                moisture=moisture)
    return sim, mesh, frames[0], moisture


@pytest.mark.simulator
def test_cloth_rigid_bad_attachments_keep_moisture():
    sim, mesh, (snapshot, links), moisture = _wet_cloth_sim()
    bad = dict(links, body=np.asarray(links['body']) + 99)
    with pytest.raises(ValueError, match='invalid active body slot'):
        sim.solver('coupling').write(moisture=np.zeros_like(moisture), attachments=bad)
    assert_array_equal(sim.solver('coupling').read('moisture')['moisture'], moisture)
    with pytest.raises(ValueError, match='moisture: expected shape'):
        sim.solver('coupling').write(moisture=np.zeros((3, mesh.nface), np.float64), attachments=links)
    assert_array_equal(sim.solver('coupling').read('moisture')['moisture'], moisture)


@pytest.mark.simulator
def test_cloth_rigid_unknown_write_name_is_refused_and_changes_nothing():
    sim, mesh, (snapshot, links), moisture = _wet_cloth_sim()
    exchange = np.array(sim._data.exchange_active, copy=True)
    with pytest.raises(FieldError, match="unknown field 'attachment'; did you mean 'attachments'"):
        sim.solver('coupling').write(moisture=np.zeros_like(moisture), attachment=links)
    assert_array_equal(sim.solver('coupling').read('moisture')['moisture'], moisture)
    assert_array_equal(sim._data.exchange_active, exchange)


@pytest.mark.simulator
@pytest.mark.parametrize('name', ['snapshot', 'face_active'])
def test_cloth_rigid_write_without_attachments_is_refused(name):
    sim, mesh, (snapshot, links), moisture = _wet_cloth_sim()
    value = snapshot if name == 'snapshot' else True
    with pytest.raises(ValueError, match='a cloth-rigid write takes attachments'):
        sim.solver('coupling').write(moisture=np.zeros_like(moisture), **{name: value})
    assert_array_equal(sim.solver('coupling').read('moisture')['moisture'], moisture)
