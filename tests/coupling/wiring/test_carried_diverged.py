"""The links with a coupling step that carry SPH, MPM, cloth, FEM or PBD node sets of their own (the
pbd_cloth_anchor variant of cloth-pbd, sph-cloth, sph-pbd, sph-fem and its sph_fem_wall variant, sph-cloth-rigid,
sph-fem-rigid, sph-mpm-rigid, mpm-cloth-rigid): a row whose carried nodes hold a NaN stops only that environment.
The link keeps the row as it is and puts no load on its bodies, ``diverged()`` names it, the other environments
step on as they would alone, and Sim.reset recovers the row."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal as equal

import neuron_sim as ns
from neuron_sim.sim import Sim
from tests.cloth.wiring.case import XML
from tests.coupling.wiring import test_mpm_cloth_body as mpm_cloth_body
from tests.coupling.wiring import test_pbd_cloth_anchor as pbd_cloth_anchor
from tests.coupling.wiring import test_sph_cloth_body as sph_cloth_body
from tests.coupling.wiring import test_sph_cloth_coupling as sph_cloth_coupling
from tests.coupling.wiring import test_sph_fem_body as sph_fem_body
from tests.coupling.wiring import test_sph_fem_coupling as sph_fem_coupling
from tests.coupling.wiring import test_sph_fem_wall as sph_fem_wall
from tests.coupling.wiring import test_sph_mpm_body as sph_mpm_body
from tests.coupling.wiring import test_sph_pbd_exchange as sph_pbd_exchange
from tests.coupling.wiring.test_cloth_pbd_heat import NENV as PBD_NENV
from tests.coupling.wiring.test_mpm_cable_body import NENV

BAD = 1
DEVICES = ['reference', pytest.param('simulator', marks=pytest.mark.simulator)]


def _active(given, name):
    """``given`` with its body attachments switched on, so that the good row loads its bodies."""
    return {**given, name: np.ones_like(given[name])}


def _options(case):
    if case == 'pbd_cloth_anchor':
        return ns.coupling.Options(ns.coupling.Link('cloth', 'pbd', **pbd_cloth_anchor.arrays()),
                                   variant='pbd_cloth_anchor')
    if case == 'sph_cloth_coupling':
        return ns.coupling.Options(ns.coupling.Link('sph', 'cloth', **sph_cloth_coupling.arrays()))
    if case == 'sph_pbd_exchange':
        return ns.coupling.Options(ns.coupling.Link('sph', 'pbd', **sph_pbd_exchange.arrays()))
    if case == 'sph_fem_coupling':
        return ns.coupling.Options(ns.coupling.Link('sph', 'fem', **sph_fem_coupling.arrays()))
    if case == 'sph_fem_wall':
        return ns.coupling.Options(ns.coupling.Link('sph', 'fem', **sph_fem_wall.arrays()), variant='sph_fem_wall')
    if case == 'sph_cloth_body':
        return ns.coupling.Options(ns.coupling.Link('sph', 'cloth', 'rigid',
                                                    **_active(sph_cloth_body.arrays(), 'active')))
    if case == 'sph_fem_body':
        return ns.coupling.Options(ns.coupling.Link('sph', 'fem', 'rigid', **_active(sph_fem_body.arrays(), 'active')))
    if case == 'sph_mpm_body':
        return ns.coupling.Options(ns.coupling.Link('sph', 'mpm', 'rigid',
                                                    **_active(sph_mpm_body.arrays(), 'boundary_valid')))
    return ns.coupling.Options(ns.coupling.Link('mpm', 'cloth', 'rigid',
                                                **_active(mpm_cloth_body.arrays(), 'active')))


# each link with the carried field poisoned on either side
POISON = {'pbd_cloth_anchor': ('pbd_position', 'cloth_velocity'),
          'sph_cloth_coupling': ('sph_velocity', 'cloth_velocity'),
          'sph_pbd_exchange': ('sph_position', 'pbd_velocity'),
          'sph_fem_coupling': ('sph_position', 'fem_velocity'),
          'sph_fem_wall': ('sph_velocity', 'fem_position'),
          'sph_cloth_body': ('sph_position', 'cloth_velocity'),
          'sph_fem_body': ('sph_position', 'fem_velocity'),
          'sph_mpm_body': ('sph_position', 'mpm_velocity'),
          'mpm_cloth_body': ('mpm_velocity', 'cloth_position')}
CASES = [(case, field) for case, fields in POISON.items() for field in fields]
RIGID = ('sph_cloth_body', 'sph_fem_body', 'sph_mpm_body', 'mpm_cloth_body')


def _nenv(case):
    return PBD_NENV if case == 'sph_pbd_exchange' else NENV


def _attached(case, device):
    sim = Sim(XML, _nenv(case), device)
    sim.attach(_options(case))
    return sim


def _poison(handle, field, env=BAD):
    """Write a NaN into ``field`` of the first counted node of row ``env`` (a valid one, when the set has a
    ``valid`` mask)."""
    state = handle.read()
    mask = state.get(f'{field.partition("_")[0]}_valid')
    node = 0 if mask is None else int(np.flatnonzero(mask[env])[0])
    value = state[field]
    value[env, node, 0] = np.nan
    handle.write(**{field: value})


def _finite(state):
    return all(np.isfinite(value).all() for value in state.values() if value.dtype.kind == 'f')


def _rows(case, flagged=(BAD,)):
    return [env in flagged for env in range(_nenv(case))]


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize(('case', 'field'), CASES)
def test_diverged_row_keeps_its_state(case, field, device):
    sim, clean = _attached(case, device), _attached(case, device)
    handle = sim.solver('coupling')
    sim.step()
    clean.step()
    assert not handle.diverged().any()
    _poison(handle, field)
    equal(handle.diverged(), _rows(case))
    held = handle.read()

    for each in (sim, clean):       # the step goes on; the diverged row is kept as it is
        each.step(2)
    equal(handle.diverged(), _rows(case))
    state, expected = handle.read(), clean.solver('coupling').read()
    good = [env for env in range(_nenv(case)) if env != BAD]
    for name, value in state.items():
        if name == 'qfrc_coupling':
            continue
        equal(value[BAD], held[name][BAD])
        assert_allclose(value[good], expected[name][good], rtol=1e-6, atol=1e-7)
    assert any(not np.array_equal(state[name][good], held[name][good]) for name in state)
    if case in RIGID:              # no load from the diverged row: its bodies stay finite
        equal(state['qfrc_coupling'][BAD], 0)
        assert_allclose(state['qfrc_coupling'][good], expected['qfrc_coupling'][good], rtol=1e-6, atol=1e-7)
        assert _finite(sim.read('qpos', 'qvel'))

    sim.reset([BAD])
    assert not handle.diverged().any()
    sim.step()
    assert _finite(handle.read())


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('case', tuple(POISON))
def test_every_row_diverged_keeps_the_batch(case, device):
    sim = _attached(case, device)
    handle = sim.solver('coupling')
    sim.step()
    field = POISON[case][0]
    for env in range(_nenv(case)):
        _poison(handle, field, env)
    held = handle.read()
    sim.step()
    equal(handle.diverged(), _rows(case, range(_nenv(case))))
    state = handle.read()
    for name, value in state.items():
        if name != 'qfrc_coupling':
            equal(value, held[name])
    if case in RIGID:
        equal(state['qfrc_coupling'], 0)
        assert _finite(sim.read('qpos', 'qvel'))
    sim.reset()
    assert not handle.diverged().any()


@pytest.mark.parametrize('device', DEVICES)
def test_cloth_anchor_history_with_a_nan_multiplier_keeps_its_row(device):
    """A non-finite kept multiplier on a valid anchor used to stop every environment ('invalid history values');
    now only its row is kept."""
    sim, clean = _attached('pbd_cloth_anchor', device), _attached('pbd_cloth_anchor', device)
    handle = sim.solver('coupling')
    sim.step()
    clean.step()
    history = handle.read('history_valid', 'history_multiplier')
    history['history_valid'][BAD, 0] = True
    history['history_multiplier'][BAD, 0, 0] = np.inf
    handle.write(**history)
    equal(handle.diverged(), _rows('pbd_cloth_anchor'))
    held = handle.read()
    sim.step()
    clean.step()
    state, expected = handle.read(), clean.solver('coupling').read()
    good = [env for env in range(NENV) if env != BAD]
    for name, value in state.items():
        equal(value[BAD], held[name][BAD])
        assert_allclose(value[good], expected[name][good], rtol=1e-6, atol=1e-7)
    sim.reset([BAD])
    assert not handle.diverged().any()


@pytest.mark.parametrize('device', DEVICES)
def test_cloth_anchor_nan_node_keeps_finite_history(device):
    """A NaN PBD node used to leave a NaN multiplier in the kept history of its row, which stopped every
    environment at the next step; now the row keeps its last history and the batch steps on."""
    sim = _attached('pbd_cloth_anchor', device)
    handle = sim.solver('coupling')
    sim.step()
    _poison(handle, 'pbd_position')
    sim.step(3)
    state = handle.read('history_valid', 'history_multiplier')
    assert np.isfinite(state['history_multiplier'][state['history_valid']]).all()
