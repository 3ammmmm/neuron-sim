"""``sim.tool('sph_thermal_resample', ...)`` against ``sph_thermal_resample`` on the same state and frame pairs."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import neuron_sim as ns
from neuron_sim import ops
from neuron_sim.sph.core.sph_split_merge.reference import APPLIED
from neuron_sim.sph.wiring._frame import frame
from neuron_sim.sph.wiring.sph_split_merge import FIELDS
from tests.runtime.test_step_extension_behaviour import XML
from tests.sph.wiring.test_sph_split_merge import CONFIG, attached, cloud


def test_split_carries_heat_and_species():
    sim = attached()
    cloud(sim)
    solver = sim.solver('sph')
    before = solver.read(*FIELDS)
    ids = before['particle_id']
    request = np.array([[[ids[0, 1], -1]], [[ids[1, 0], ids[1, 1]]]])
    request_valid = np.ones((2, 1), bool)
    capacity = np.full((2, 4), 4.)
    concentration = np.zeros((2, 4, 2))
    concentration[..., 0] = [.1, .2, .3, 0.]
    current = frame(sim)
    expected = ops.reference('sph_thermal_resample')(
        *(before[name] for name in FIELDS), request, request_valid, capacity, concentration,
        current['pair'], current['pair_valid'])
    result = sim.tool('sph_thermal_resample', request=request, request_valid=request_valid,
                      heat_capacity=capacity, concentration=concentration)
    for name in ('status', 'heat_capacity', 'concentration', 'temperature'):
        assert_array_equal(result[name], expected[name])
    after = solver.read(*FIELDS)
    for name in FIELDS:
        assert_array_equal(after[name], expected[name])


def test_declared_ledgers_follow_the_products():
    """The state's concentration comes from the operator; its ledgers split in the mass ratio and add up in a merge."""
    sim = ns.Sim(XML, 2, device='reference', dtype=np.float64)
    fractions = np.broadcast_to([.1, .2, .3, 0.], (2, 4)).copy()
    sim.attach(ns.sph.Options(CONFIG, ns.sph.state(CONFIG, 2, np.float64), concentration=fractions))
    cloud(sim)
    solver = sim.solver('sph')
    ledger = np.broadcast_to(np.array([[4.], [6.], [8.], [0.]]), (2, 4, 1)).copy()
    solver.write(cumulative_exchange=ledger, cumulative_heat=ledger[..., 0].copy())
    before = solver.read(*FIELDS)
    ids = before['particle_id']
    request = np.array([[[ids[0, 1], -1]], [[ids[1, 0], ids[1, 1]]]])
    current = frame(sim)
    expected = ops.reference('sph_thermal_resample')(
        *(before[name] for name in FIELDS), request, np.ones((2, 1), bool), np.full((2, 4), 4.), fractions[..., None],
        current['pair'], current['pair_valid'])
    sim.tool('sph_thermal_resample', request=request, request_valid=np.ones((2, 1), bool), heat_capacity=4.)
    after = solver.read('valid', 'concentration', 'cumulative_exchange', 'cumulative_heat')
    assert_array_equal(after['concentration'], expected['concentration'])
    # Environment 0: slot 1 splits into slots 1 and 3.
    assert_array_equal(after['cumulative_heat'][0], [4., 3., 8., 3.])
    assert_array_equal(after['cumulative_exchange'][0, :, 0], [4., 3., 8., 3.])
    # Environment 1: slots 0 and 1 merge into the slot of the lower id.
    survivor, absorbed = (1, 0) if ids[1, 1] < ids[1, 0] else (0, 1)
    assert after['cumulative_heat'][1, survivor] == 10.
    assert after['cumulative_heat'][1, absorbed] == after['cumulative_exchange'][1, absorbed, 0] == 0


def test_enthalpy_of_the_products_follows_the_rebuilt_temperature():
    """With enthalpy c m T and heat capacity c m, the products' enthalpy gives their rebuilt temperatures.

    Slot 0 has three neighbors around it in 3D and splits into slots 0 and 4 (vacant). The total
    enthalpy is conserved and the other particles keep theirs.
    """
    config = ns.sph.Config(5, 10, origin=(-.5,) * 3, cell_size=.5)
    data = ns.sph.state(config, 1, np.float64)
    data.pos[0, :4] = [[0., 0., 0.], [.25, 0., 0.], [0., .25, .0625], [.1875, .1875, .25]]
    data.mass[0] = [1., 1.25, .75, 1., 1.]
    data.temperature[0] = [300., 310., 305., 295., 0.]
    data.valid[0, 4] = False
    data.support[:] = .5
    specific_heat = 2.
    capacity = specific_heat * data.mass
    enthalpy = capacity * data.temperature
    sim = ns.Sim(XML, 1, device='reference', dtype=np.float64)
    sim.attach(ns.sph.Options(config, data, enthalpy=enthalpy.copy()))
    solver = sim.solver('sph')
    ids = solver.read('particle_id')['particle_id']
    result = sim.tool('sph_thermal_resample', request=np.array([[[ids[0, 0], -1]]]),
                      request_valid=np.ones((1, 1), bool), heat_capacity=capacity)
    assert result['status'][0, 0] == APPLIED
    after = solver.read('enthalpy', 'mass', 'temperature', 'valid')
    products = [0, 4]
    assert after['valid'][0, products].all()
    assert after['temperature'][0, 0] != after['temperature'][0, 4]
    assert_allclose(after['enthalpy'][0, products] / (specific_heat * after['mass'][0, products]),
                    after['temperature'][0, products], rtol=1e-12)
    assert_allclose(after['enthalpy'].sum(), enthalpy.sum(), rtol=1e-12)
    assert_array_equal(after['enthalpy'][0, 1:4], enthalpy[0, 1:4])
