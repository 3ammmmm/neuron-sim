"""mpm_sph_heat on the joined mpm-sph link, against the operator on the state both topics just advanced to.

The helpers attach the MPM step-entry frame, keeping a particle temperature, together with another topic; the
other tests of joined links with MPM import them.
"""

import numpy as np
from numpy.testing import assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sim import Sim
from tests.coupling.wiring.test_fem_pbd_binding import DT, NENV
from tests.coupling.wiring.test_mpm_cable_heat import KEEP
from tests.mpm.wiring.test_advance import _values
from tests.sph.wiring.test_sph_compression_loss import CONFIG, state

XML = f'''<mujoco><option timestep="{DT}" gravity="0 0 0"/>
<custom><numeric name="mpm_nparticle" data="3"/><numeric name="mpm_grid_shape" data="3 2 2"/>
<numeric name="mpm_nneighbor" data="8"/></custom>
<worldbody><body><joint type="slide"/><geom size=".1" mass="1"/></body></worldbody></mujoco>'''
CURVES = dict(knot_temperature=np.array([[0, 1000]], np.float32), specific_heat=np.array([[2, 3]], np.float32),
              reference_temperature=np.array([0], np.float32), reference_enthalpy=np.array([0], np.float32))
CONSTANTS = dict(sph_capacity=4., mpm_conductivity=np.array([1], np.float32),
                 sph_conductivity=np.array([2], np.float32), smoothing_length=10., substeps=2, **CURVES)


def mpm_temperature(nenv=NENV):
    return np.broadcast_to(np.array([300, 400, 350], np.float32), (nenv, 3)).copy()


def mpm_options(nenv=NENV):
    """The MPM step-entry frame keeping ``temperature`` (mpm_heat_transfer without conduction)."""
    return ns.mpm.Options(state=_values(nenv), terms=(KEEP,), added={'temperature': mpm_temperature(nenv)})


def joined(*options, link, terms=(), nenv=NENV):
    """The MPM frame and ``options`` attached together and, with ``terms``, the joined ``link`` running them."""
    options = (mpm_options(nenv), *options)
    if terms:
        options += (ns.coupling.Options(ns.coupling.Link(*link), terms=terms),)
    sim = Sim(XML, nenv, 'reference')
    sim.attach(*options)
    return sim


def test_mpm_sph_heat():
    use = ops.Use('mpm_sph_heat', **CONSTANTS)
    plain = joined(ns.sph.Options(CONFIG, state(nenv=NENV)), link=('mpm', 'sph'))
    heated = joined(ns.sph.Options(CONFIG, state(nenv=NENV)), link=('mpm', 'sph'), terms=(use,))
    plain.step()
    heated.step()
    frame = plain.solver('mpm').read('particle_position', 'particle_mass', 'particle_valid', 'temperature')
    fluid = plain.solver('sph').read('pos', 'temperature', 'valid')
    mass = frame['particle_mass']
    shape = fluid['temperature'].shape
    expected = ops.reference('mpm_sph_heat')(
        frame['particle_position'], frame['temperature'], mass, np.zeros(mass.shape, np.int32),
        frame['particle_valid'], np.zeros(mass.shape, bool), fluid['pos'].astype(np.float32),
        fluid['temperature'].astype(np.float32), np.full(shape, 4, np.float32), np.zeros(shape, np.int64),
        fluid['valid'], np.zeros(shape, bool), CONSTANTS['mpm_conductivity'], CONSTANTS['sph_conductivity'],
        CURVES['knot_temperature'], CURVES['specific_heat'], CURVES['reference_temperature'],
        CURVES['reference_enthalpy'], 10., DT, 2)
    assert np.any(expected.pair_heat != 0)
    assert_array_equal(heated.solver('mpm').read('temperature')['temperature'], expected.mpm_temperature)
    assert_array_equal(heated.solver('sph').read('temperature')['temperature'],
                       expected.sph_temperature.astype(fluid['temperature'].dtype))


def _expected(sim, sph_valid=None):
    """The operator on the state ``sim`` just advanced to, with the SPH particles ``sph_valid`` (by default the
    valid ones) exchanging."""
    frame = sim.solver('mpm').read('particle_position', 'particle_mass', 'particle_valid', 'temperature')
    fluid = sim.solver('sph').read('pos', 'temperature', 'valid')
    mass = frame['particle_mass']
    shape = fluid['temperature'].shape
    valid = fluid['valid'] if sph_valid is None else sph_valid
    pos = np.where(valid[..., None], fluid['pos'], 0).astype(np.float32)
    return ops.reference('mpm_sph_heat')(
        frame['particle_position'], frame['temperature'], mass, np.zeros(mass.shape, np.int32),
        frame['particle_valid'], np.zeros(mass.shape, bool), pos, fluid['temperature'].astype(np.float32),
        np.full(shape, 4, np.float32), np.zeros(shape, np.int64), valid, np.zeros(shape, bool),
        CONSTANTS['mpm_conductivity'], CONSTANTS['sph_conductivity'], CURVES['knot_temperature'],
        CURVES['specific_heat'], CURVES['reference_temperature'], CURVES['reference_enthalpy'], 10., DT, 2)


def test_mpm_sph_heat_leaves_a_frozen_particle_out():
    """An SPH particle of environment 1 whose position is not finite (the SPH step freezes it) neither fails the
    batch nor exchanges: it keeps its temperature, environment 0 heats as in the run without it, and the rest of
    environment 1 exchanges with the MPM particles as the operator gives without that particle."""
    use = ops.Use('mpm_sph_heat', **CONSTANTS)
    slot = (1, 2)
    runs = {}
    for name, terms, stray in (('clean', (use,), False), ('plain', (), True), ('heated', (use,), True)):
        sim = joined(ns.sph.Options(CONFIG, state(nenv=NENV)), link=('mpm', 'sph'), terms=terms)
        if stray:
            solver = sim.solver('sph')
            pos = solver.read('pos')['pos']
            pos[slot] = np.nan
            solver.write(pos=pos)
        sim.step()
        runs[name] = sim
    clean, plain, heated = runs['clean'], runs['plain'], runs['heated']
    fluid = plain.solver('sph').read('pos', 'temperature', 'valid')
    assert fluid['valid'][slot] and not np.isfinite(fluid['pos'][slot]).all()
    sph_valid = fluid['valid'] & np.isfinite(fluid['pos']).all(axis=-1)
    expected = _expected(plain, sph_valid)
    assert np.any(expected.pair_heat[1] != 0)
    mpm, sph = heated.solver('mpm').read('temperature')['temperature'], heated.solver('sph').read('temperature')
    sph = sph['temperature']
    assert_array_equal(mpm[0], clean.solver('mpm').read('temperature')['temperature'][0])
    assert_array_equal(sph[0], clean.solver('sph').read('temperature')['temperature'][0])
    assert_array_equal(mpm[1], expected.mpm_temperature[1])
    assert_array_equal(sph[1][sph_valid[1]],
                       expected.sph_temperature.astype(fluid['temperature'].dtype)[1][sph_valid[1]])
    assert_array_equal(sph[slot], fluid['temperature'][slot])
