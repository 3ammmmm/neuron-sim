"""cloth_pbd_heat on the joined pbd-cloth link, against the operator on the state both topics just advanced to.

The helpers give the cloth panel with its own temperature (kept by cloth_heat_diffusion) and the PBD unit case
with carried node temperatures; other tests of joined links with cloth or PBD import them.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.coupling.deformable.cloth_pbd_heat.reference import ThermalNodes
from neuron_sim.sim import Sim
from tests.cloth.wiring import case
from tests.cloth.wiring.test_cloth_heat_diffusion import FIELDS
from tests.cloth.wiring.test_cloth_heat_diffusion import USE as DIFFUSION
from tests.pbd.core.test_pbd_step_state import MIXED, scene

NENV = 3
ZERO_LOAD = ops.Use('cloth_mass_load', density=0., acceleration=(0., 0., 0.), traction=(0., 0., 0.))
CONSTANTS = dict(bindings=np.array([[[0, 1, 2], [0, 1, 2]], [[1, 0, 3], [1, 2, 3]]]),
                 weights=np.broadcast_to(np.array([.25, .25, .5], np.float32), (NENV, 2, 2, 3)).copy(),
                 fraction=np.full((NENV, 2), .5, np.float32), resistance=np.full((NENV, 2), .25, np.float32),
                 valid=np.ones((NENV, 2), bool), cloth_capacity=2., pbd_capacity=3.)


def pbd_temperature(nenv=NENV):
    return np.broadcast_to(np.array([280., 290., 350., 270.], np.float32), (nenv, 4)).copy()


def cloth_options(*terms, nenv=NENV, dt=case.DT):
    """The cloth panel keeping ``cloth_temperature`` (cloth_heat_diffusion) and ``terms``."""
    model, snapshot = case.panel(nenv)
    return ns.cloth.Options(model, snapshot, dt=dt, terms=(DIFFUSION, *terms), uv=case.PANEL_UV, fields=FIELDS)


def pbd_options(nenv=NENV):
    """The PBD unit case in float32 with carried node temperatures."""
    inputs = scene(nenv, np.float32)
    del inputs['timestep']
    return ns.pbd.Options(MIXED, carried={'thermal_temperature': pbd_temperature(nenv)}, **inputs)


def joined(*terms):
    options = (cloth_options(), pbd_options())
    if terms:
        options += (ns.coupling.Options(ns.coupling.Link('cloth', 'pbd'), terms=terms),)
    sim = Sim(case.XML, NENV, 'reference')
    sim.attach(*options)
    return sim


def test_cloth_pbd_heat():
    plain, heated = joined(), joined(ops.Use('cloth_pbd_heat', **CONSTANTS))
    plain.step()
    heated.step()
    cloth = plain.solver('cloth').read('position', 'count', 'cloth_temperature')
    pbd = plain.solver('pbd').read('valid', 'thermal_temperature')
    present = np.arange(cloth['position'].shape[1]) < cloth['count'].reshape(-1, 1)
    shape = cloth['cloth_temperature'].shape
    expected = ops.reference('cloth_pbd_heat')(
        np.float32(case.DT), cloth['position'],
        ThermalNodes(cloth['cloth_temperature'], np.full(shape, 2, np.float32), np.zeros(shape, bool), present),
        ThermalNodes(pbd['thermal_temperature'], np.full((NENV, 4), 3, np.float32), np.zeros((NENV, 4), bool),
                     pbd['valid']),
        CONSTANTS['bindings'], CONSTANTS['weights'], CONSTANTS['fraction'], CONSTANTS['resistance'],
        CONSTANTS['valid'])
    assert not np.array_equal(expected.pbd.temperature, pbd['thermal_temperature'])
    assert_array_equal(heated.solver('cloth').read('cloth_temperature')['cloth_temperature'],
                       expected.cloth.temperature)
    assert_array_equal(heated.solver('pbd').read('thermal_temperature')['thermal_temperature'],
                       expected.pbd.temperature)


def test_pbd_environment_switched_off_keeps_its_temperatures():
    """PBD ``enabled`` false in environment 1: its PBD nodes are held at their temperature, as fixed ones."""
    sim = joined(ops.Use('cloth_pbd_heat', **CONSTANTS))
    enabled = np.ones(sim.nenv, bool)
    enabled[1] = False
    sim.solver('pbd').write(enabled=enabled)
    before = sim.solver('pbd').read('thermal_temperature')['thermal_temperature'].copy()
    sim.step()
    after = sim.solver('pbd').read('thermal_temperature')['thermal_temperature']
    assert_array_equal(after[1], before[1])


def _poison(sim, field, env=1):
    """Write a NaN into ``field`` of row ``env``: the cloth ``position`` or ``cloth_temperature`` of node 0 (a
    counted slot that the bindings name), or the PBD ``thermal_temperature`` of the first valid node."""
    from neuron_sim.runtime import attach

    if field == 'thermal_temperature':
        solver = sim.solver('pbd')
        node = int(np.flatnonzero(solver.read('valid')['valid'][env])[0])
        value = solver.read(field)[field]
        value[env, node] = np.nan
        solver.write(**{field: value})
        return
    value = sim.solver('cloth').read(field)[field]
    value[env, 0] = np.nan
    if field == 'position':
        attach.write_state(sim, **attach.qualified(sim, 'cloth', {field: value}))
    else:
        sim.solver('cloth').write(**{field: value})


@pytest.mark.parametrize('field', ['position', 'cloth_temperature', 'thermal_temperature'])
def test_diverged_row_keeps_its_temperatures(field):
    """A NaN in environment 1 (cloth position or temperature, PBD temperature) neither fails the batch nor
    exchanges: both sides of that row keep the temperatures of the run without the term, and the other rows
    exchange as in the run without the NaN."""
    use = ops.Use('cloth_pbd_heat', **CONSTANTS)
    clean, held, plain = joined(use), joined(use), joined()
    _poison(held, field)
    _poison(plain, field)
    for sim in (clean, held, plain):
        sim.step()
    names = {'cloth': 'cloth_temperature', 'pbd': 'thermal_temperature'}
    for topic, name in names.items():
        actual = held.solver(topic).read(name)[name]
        assert_array_equal(actual[[0, 2]], clean.solver(topic).read(name)[name][[0, 2]], err_msg=name)
        assert_array_equal(actual[1], plain.solver(topic).read(name)[name][1], err_msg=name)
    assert not np.array_equal(clean.solver('pbd').read('thermal_temperature')['thermal_temperature'][1],
                              plain.solver('pbd').read('thermal_temperature')['thermal_temperature'][1])
