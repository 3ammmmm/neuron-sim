"""PGS and TGS on trainium next to per-environment body records, and the row forces their programs commit.

The resident pgs_solve kernel and the resident TGS plan read the record mass and inertia from ``cinert`` (TGS also
the record centre of mass) and write ``efc_force``, so they follow the drawn bodies as the "cpu" solve does, and
touch sensors and contact_report read their forces.
"""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.sim import Sim
from tests.solver.test_solver_records_rows import (GRAVITY, MASS, RECORDS, RESTING, TOUCH, TUMBLING, _contact_force,
                                                   _options)

pytestmark = pytest.mark.chip


@pytest.mark.parametrize('method', ['pgs', 'tgs'])
def test_resident_solves_follow_a_drawn_mass(method):
    records = {'body_mass': np.array([[0.0, 2 * MASS]], np.float32)}
    sim = Sim(RESTING, 1, 'trainium', options=(_options(method), ns.rigid.Options(body_override=records)))
    sim.step(50)
    np.testing.assert_allclose(_contact_force(sim), 2 * MASS * GRAVITY, rtol=0.05)


@pytest.mark.parametrize('method', ['pgs', 'tgs'])
def test_resident_solves_match_the_host_solve_with_records(method):
    results = {}
    for device in ('cpu', 'trainium'):
        sim = Sim(TUMBLING, 1, device, np.float32,
                  options=(_options(method), ns.rigid.Options(body_override=RECORDS)))
        sim.write(qvel=np.array([[0.3, -0.2, 0.0, 1.0, 2.0, -1.5]], np.float32))
        sim.step(25)
        results[device] = sim.read('qpos', 'qvel', 'efc_force')
    for name, value in results['trainium'].items():
        expected = results['cpu'][name]
        np.testing.assert_allclose(value, expected, rtol=1e-3, atol=1e-3 * (1 + np.abs(expected).max()),
                                   err_msg=name)


@pytest.mark.parametrize('method', ['pgs', 'tgs'])
def test_resident_rows_reach_sensors_and_reports(method):
    sim = Sim(TOUCH, 1, 'trainium', options=(_options(method),))
    sim.step(50)
    np.testing.assert_allclose(sim.read('sensordata')['sensordata'][:, 0], MASS * GRAVITY, rtol=0.05)
    report = sim.query('contact_report', geom_ids=(1,))
    np.testing.assert_allclose(np.abs(report.net_force[:, 0, 2]), MASS * GRAVITY, rtol=0.05)
