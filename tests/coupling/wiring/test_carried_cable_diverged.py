"""The links that carry a cable of their own (cable-pbd and its pbd_cable_anchor variant, fem-cloth-cable,
mpm-cable-rigid, sph-cable-rigid): a row whose carried nodes hold a NaN stops only that environment. The link
keeps the row as it is and puts no load on its bodies, ``diverged()`` names it, the other environment steps on as
it would alone, and Sim.reset recovers the row. Also the checks of the carried node sets at attach."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal as equal

import neuron_sim as ns
from neuron_sim.sim import Sim
from tests.cloth.wiring.case import XML
from tests.coupling.wiring import test_cable_pbd_binding as cable_pbd
from tests.coupling.wiring import test_fem_cloth_cable as fem_cloth_cable
from tests.coupling.wiring import test_mpm_cable_body as mpm_cable
from tests.coupling.wiring import test_pbd_cable_anchor as anchor
from tests.coupling.wiring import test_sph_cable_body as sph_cable
from tests.coupling.wiring.test_fem_cloth_heat import link_sim as fem_cloth_link

GOOD, BAD = 0, 1
DEVICES = ['reference', pytest.param('simulator', marks=pytest.mark.simulator)]
# the last cable node hangs on body 1 (the slide body of XML) where it already is, so the link loads the body
BOUND = dict(body_id=np.array([-1, -1, -1, 1]), anchor=np.float32([.8, .5, .5]))


def _options(case):
    if case == 'cable_pbd_binding':
        return ns.coupling.Options(ns.coupling.Link('cable', 'pbd', **cable_pbd.arrays()))
    if case == 'pbd_cable_anchor':
        return ns.coupling.Options(ns.coupling.Link('cable', 'pbd', **anchor.arrays()), variant='pbd_cable_anchor')
    if case == 'fem_cloth_cable':
        return ns.coupling.Options(ns.coupling.Link('fem', 'cloth', 'cable', **fem_cloth_cable.arrays()))
    if case == 'mpm_cable_body':
        return ns.coupling.Options(ns.coupling.Link('mpm', 'cable', 'rigid', **{**mpm_cable.arrays(), **BOUND}))
    return ns.coupling.Options(ns.coupling.Link('sph', 'cable', 'rigid', **{**sph_cable.arrays(), **BOUND}))


CASES = ('cable_pbd_binding', 'pbd_cable_anchor', 'fem_cloth_cable', 'mpm_cable_body', 'sph_cable_body')
RIGID = ('mpm_cable_body', 'sph_cable_body')


def _attached(case, device):
    sim = Sim(XML, 2, device)
    sim.attach(_options(case))
    return sim


def _poison(handle, env=BAD):
    position = handle.read('cable_position')['cable_position']
    position[env, 1, 0] = np.nan
    handle.write(cable_position=position)


def _finite(state):
    return all(np.isfinite(value).all() for value in state.values() if value.dtype.kind == 'f')


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('case', CASES)
def test_diverged_row_keeps_its_state(case, device):
    sim, clean = _attached(case, device), _attached(case, device)
    handle = sim.solver('coupling')
    sim.step()
    clean.step()
    assert not handle.diverged().any()
    _poison(handle)
    equal(handle.diverged(), [False, True])
    held = handle.read()

    for each in (sim, clean):       # the step goes on; the diverged row is kept as it is
        each.step(2)
    equal(handle.diverged(), [False, True])
    state, expected = handle.read(), clean.solver('coupling').read()
    for name, value in state.items():
        if name == 'qfrc_coupling':
            continue
        equal(value[BAD], held[name][BAD])
        assert_allclose(value[GOOD], expected[name][GOOD], rtol=1e-6, atol=1e-7)
    assert not np.array_equal(state['cable_position'][GOOD], held['cable_position'][GOOD])
    if case in RIGID:              # no load from the diverged row: its body stays finite
        equal(state['qfrc_coupling'][BAD], 0)
        assert_allclose(state['qfrc_coupling'][GOOD], expected['qfrc_coupling'][GOOD], rtol=1e-6, atol=1e-7)
        assert _finite(sim.read('qpos', 'qvel'))

    sim.reset([BAD])
    assert not handle.diverged().any()
    sim.step()
    assert _finite(handle.read())


@pytest.mark.parametrize('case', CASES)
def test_every_row_diverged_keeps_the_batch(case):
    sim = _attached(case, 'reference')
    handle = sim.solver('coupling')
    sim.step()
    for env in (GOOD, BAD):
        _poison(handle, env)
    held = handle.read()
    sim.step()
    equal(handle.diverged(), [True, True])
    state = handle.read()
    for name, value in state.items():
        if name != 'qfrc_coupling':
            equal(value, held[name])
    if case in RIGID:
        equal(state['qfrc_coupling'], 0)
    sim.reset()
    assert not handle.diverged().any()


@pytest.mark.parametrize('device', DEVICES)
def test_anchor_history_with_a_nan_multiplier_keeps_its_row(device):
    """A non-finite kept multiplier on a valid anchor used to stop every environment ('incompatible anchor
    history'); now only its row is kept."""
    sim, clean = _attached('pbd_cable_anchor', device), _attached('pbd_cable_anchor', device)
    handle = sim.solver('coupling')
    sim.step()
    clean.step()
    history = handle.read('history_valid', 'history_multiplier')
    history['history_valid'][BAD, 0] = True
    history['history_multiplier'][BAD, 0, 0] = np.inf
    handle.write(**history)
    equal(handle.diverged(), [False, True])
    held = handle.read()
    sim.step()
    clean.step()
    state, expected = handle.read(), clean.solver('coupling').read()
    for name, value in state.items():
        equal(value[BAD], held[name][BAD])
        assert_allclose(value[GOOD], expected[name][GOOD], rtol=1e-6, atol=1e-7)
    sim.reset([BAD])
    assert not handle.diverged().any()


def test_diverged_needs_a_carried_cable():
    # the plain fem-cloth link carries no node set of its own (cloth-pbd now has diverged())
    sim, _ = fem_cloth_link(2)
    with pytest.raises(NotImplementedError, match='diverged'):
        sim.solver('coupling').diverged()


def _refused(case, side, name, value, match):
    given = cable_pbd.arrays() if case == 'cable_pbd_binding' else anchor.arrays()
    given[side] = dict(given[side], **{name: value})
    variant = None if case == 'cable_pbd_binding' else 'pbd_cable_anchor'
    with pytest.raises(ValueError, match=match):
        Sim(XML, 2, 'reference').attach(ns.coupling.Options(ns.coupling.Link('cable', 'pbd', **given),
                                                            variant=variant))


@pytest.mark.parametrize('case', ('cable_pbd_binding', 'pbd_cable_anchor'))
def test_node_sets_are_checked_at_attach(case):
    nodes = cable_pbd.arrays()['cable']
    count = nodes['position'].shape[1]
    _refused(case, 'cable', 'valid', np.asarray(True), r'cable valid must be \(2, \.\.\.\) bool')
    _refused(case, 'pbd', 'force', np.float32(0), r'pbd force must be \(2, \.\.\.\) float32')
    _refused(case, 'cable', 'velocity', np.zeros((2, count + 1, 3), np.float32),
             rf'cable velocity must be \(2, {count}, 3\)')
    _refused(case, 'pbd', 'inv_mass', np.ones((2, count + 1), np.float32), rf'pbd inv_mass must be \(2, {count}\)')
    _refused(case, 'cable', 'valid', np.ones((2, count, 1), bool), rf'cable valid must be \(2, {count}\)')


def test_fem_cloth_cable_loads_are_checked_at_attach():
    given = fem_cloth_cable.arrays()
    count = given['fem']['position'].shape[1]
    given['fem'] = dict(given['fem'], external_force=np.zeros((2, count, 2), np.float32))
    with pytest.raises(ValueError, match=rf'fem external_force must be \(2, {count}, 3\)'):
        Sim(XML, 2, 'reference').attach(ns.coupling.Options(ns.coupling.Link('fem', 'cloth', 'cable', **given)))
