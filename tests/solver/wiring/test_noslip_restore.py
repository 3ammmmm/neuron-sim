"""noslip_restore as a tool: contact-local restoration plans at the main-solve and NoSlip boundary."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.render.solver import Options as RenderOptions
from neuron_sim.sim import Sim
from neuron_sim.solver.noslip.noslip_restore import restore_noslip
from neuron_sim.solver.solver import Options
from neuron_sim.solver.noslip import noslip_restore
from tests.solver.wiring.test_noslip_restart import XML, groove


def test_noslip_restore_plans_from_a_saved_frame():
    sim = Sim(XML, 2, 'reference', options=(Options(method='newton', noslip_iterations=2),))
    sim.step()
    saved = sim.tool('noslip_restore')
    assert_array_equal(saved.contact_cand, sim._data.contact_cand)
    assert_array_equal(saved.efc_force, sim._data.efc_force)
    sim.step()
    mask = np.array([True, False])
    result = sim.tool('noslip_restore', saved=saved, mask=mask)
    expected = restore_noslip(sim._model, saved, sim._data, mask)
    assert_array_equal(result.source_slot, expected.source_slot)
    assert np.all(result.source_slot[1] == -2)
    assert np.all(result.source_slot[0] >= -1)


def test_noslip_restore_needs_a_mask():
    sim = Sim(XML, 1, 'reference', options=(Options(method='newton', noslip_iterations=1),))
    sim.step()
    saved = sim.tool('noslip_restore')
    with pytest.raises(ValueError, match='mask'):
        sim.tool('noslip_restore', saved=saved)


def test_noslip_restore_with_the_texture_chain():
    """A declared texture chain needs raster_uv in every bound batch; save and restore plan as without it."""
    xml = XML.replace('<worldbody>', '<worldbody><camera pos="0 -3 1" xyaxes="1 0 0 0 0 1" resolution="4 3"/>')
    uv = np.random.default_rng(11).uniform(0, 1, (2, 1, 3, 4, 2)).astype(np.float32)
    mask = np.array([True, False])
    results = []
    for render in ((), (RenderOptions(texture=uv),)):
        sim = Sim(xml, 2, 'reference', options=(Options(method='newton', noslip_iterations=2), *render))
        sim.step()
        saved = sim.tool('noslip_restore')
        sim.step()
        results.append((saved, sim.tool('noslip_restore', saved=saved, mask=mask)))
    (plain, plain_plan), (textured, textured_plan) = results
    for name in ('contact_cand', 'efc_force'):
        assert_array_equal(getattr(textured, name), getattr(plain, name), name)
    assert_array_equal(textured_plan.source_slot, plain_plan.source_slot)


def test_noslip_restore_keeps_contacts_on_decomposed_meshes():
    """Restoring the frame just saved maps every active contact to its own slot on a model with decomposed meshes."""
    sim = groove(Options(method='newton', noslip_iterations=2))
    saved = sim.tool('noslip_restore')
    assert_array_equal(saved.contact_geom, sim._data.contact_geom)
    mask = np.array([True, True])
    result = sim.tool('noslip_restore', saved=saved, mask=mask)
    assert_array_equal(result.source_slot, restore_noslip(sim._model, sim._data, sim._data, mask).source_slot)
    active = noslip_restore._active(sim._model, sim._data)
    assert active.any()
    assert_array_equal(result.source_slot[active], np.nonzero(active)[1])
