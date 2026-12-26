"""PGS and TGS next to per-environment body records, and the row forces they commit.

On every device both solves follow the records of ``ns.rigid.Options(body_override=...)`` (the drawn mass,
inertia and centre of mass) and fill ``efc_force``: the host solves on "cpu", the pgs_solve and TGS kernels on
the simulator (and the resident programs on trainium, see tests/chip/solver/test_solver_records_rows.py).
"""

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.errors import UnsupportedSettingError
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.sim import Sim
from neuron_sim.solver.solver import Options
from neuron_sim.types import ConstraintType

MASS = 2.0
GRAVITY = 9.81
RESTING = '''<mujoco><option timestep=".002"/>
  <worldbody><geom type="plane" size="4 4 .1"/>
    <body pos="0 0 .1"><freejoint/><geom type="box" size=".1 .1 .1" mass="2"/></body>
  </worldbody></mujoco>'''
FLOATING = '''<mujoco><option timestep=".01" gravity="0 0 0"/>
  <worldbody><body pos="0 0 1" euler="20 10 30"><freejoint/><geom type="box" size=".1 .2 .3" mass="2"/></body>
  </worldbody></mujoco>'''
TOUCH = RESTING.replace('<geom type="box" size=".1 .1 .1" mass="2"/>',
                        '<geom type="box" size=".1 .1 .1" mass="2"/><site name="pad" size=".11 .11 .11" type="box"/>'
                        ).replace('</mujoco>', '<sensor><touch site="pad"/></sensor></mujoco>')


def _contact_force(sim):
    """Sum of the contact-row forces of the last step: the normal force for a pyramidal cone.

    The stored keys of contact slots read 0 (docs/topics/constraints.md), so the contact rows are taken from
    the model's fixed row layout, as the row queries take them.
    """
    force = sim.read('efc_force')['efc_force']
    contact = make_constraint_layout(sim._model).efc_type == ConstraintType.CONTACT_PYRAMIDAL
    return np.where(contact, force, 0).sum(axis=1)


def _decoded_contacts(sim):
    """Normal (env, slot) and tangential (env, slot, 2) contact forces decoded from the pyramidal edge rows.

    Each slot's rows are pairs of edges per friction direction: the normal is the sum of all edges and the
    tangent of direction k is friction_k times the difference of its pair. Both solves keep friction in the
    Coulomb disk (friction_disk_projection), not in the pyramid, so an edge of a pair can be negative while the
    decoded force is admissible; the admissible set is a nonnegative normal and |tangent| <= friction * normal.
    """
    force = sim.read('efc_force')['efc_force']
    layout = make_constraint_layout(sim._model)
    friction = sim._data.contact_friction
    nslot = friction.shape[1]
    normal = np.zeros(force.shape[:1] + (nslot,))
    tangent = np.zeros(force.shape[:1] + (nslot, 2))
    for slot in range(nslot):
        rows = np.flatnonzero((layout.efc_type == ConstraintType.CONTACT_PYRAMIDAL) & (layout.efc_id == slot))
        edges = force[:, rows].reshape(force.shape[0], -1, 2)
        normal[:, slot] = edges.sum(axis=(1, 2))
        for k in range(min(edges.shape[1], 2)):
            tangent[:, slot, k] = friction[:, slot, k] * (edges[:, k, 0] - edges[:, k, 1])
    return normal, tangent


@pytest.mark.parametrize('method', ['pgs', 'tgs'])
def test_pgs_and_tgs_fill_the_contact_rows(method):
    """A box at rest on a plane: its contact rows carry its weight (impulse per step / dt), as the Newton solve's do."""
    options = Options(method=method, iterations=20) if method == 'tgs' else Options(method=method)
    sim = Sim(RESTING, 1, 'cpu', np.float64, options=(options,))
    sim.step(200)
    np.testing.assert_allclose(_contact_force(sim), MASS * GRAVITY, rtol=0.05)
    normal, tangent = _decoded_contacts(sim)
    friction = sim._data.contact_friction[..., 0]
    assert np.all(normal >= -1e-9)
    assert np.all(np.linalg.norm(tangent, axis=-1) <= friction * normal * (1 + 1e-9) + 1e-9)


def test_pgs_contact_follows_a_drawn_mass():
    """With the mass drawn at twice the model's, the contact rows carry twice the weight and the box stays put."""
    records = {'body_mass': np.array([[0.0, 2 * MASS]])}
    sim = Sim(RESTING, 1, 'cpu', np.float64,
              options=(Options(method='pgs'), ns.rigid.Options(body_override=records)))
    sim.step(200)
    np.testing.assert_allclose(_contact_force(sim), 2 * MASS * GRAVITY, rtol=0.05)
    assert abs(sim.read('qpos')['qpos'][0, 2] - 0.1) < 5e-3


@pytest.mark.parametrize('method', ['pgs', 'tgs'])
def test_a_drawn_centre_of_mass_leaves_a_body_at_rest(method):
    """A body at rest stays at rest with its centre of mass drawn off the model's; TGS once moved it by the offset
    every step."""
    records = {'body_ipos': np.array([[[0.0, 0.0, 0.0], [0.05, -0.03, 0.02]]])}
    sim = Sim(FLOATING, 1, 'cpu', np.float64,
              options=(Options(method=method), ns.rigid.Options(body_override=records)))
    start = sim.read('qpos')['qpos'].copy()
    sim.step(20)
    np.testing.assert_allclose(sim.read('qpos')['qpos'], start, atol=1e-9)
    np.testing.assert_allclose(sim.read('qvel')['qvel'], 0, atol=1e-9)


def _options(method):
    return Options(method=method, iterations=20) if method == 'tgs' else Options(method=method)


@pytest.mark.simulator
@pytest.mark.parametrize('method', ['pgs', 'tgs'])
def test_kernels_follow_a_drawn_mass(method):
    """The pgs_solve and TGS kernels take the drawn mass: the contact rows carry twice the weight."""
    records = {'body_mass': np.array([[0.0, 2 * MASS]], np.float32)}
    sim = Sim(RESTING, 1, 'simulator', options=(_options(method), ns.rigid.Options(body_override=records)))
    sim.step(50)
    np.testing.assert_allclose(_contact_force(sim), 2 * MASS * GRAVITY, rtol=0.05)
    assert abs(sim.read('qpos')['qpos'][0, 2] - 0.1) < 5e-3


@pytest.mark.simulator
@pytest.mark.parametrize('method', ['pgs', 'tgs'])
def test_kernels_leave_a_body_with_a_drawn_centre_of_mass_at_rest(method):
    records = {'body_ipos': np.array([[[0.0, 0.0, 0.0], [0.05, -0.03, 0.02]]], np.float32)}
    sim = Sim(FLOATING, 1, 'simulator', options=(Options(method=method), ns.rigid.Options(body_override=records)))
    start = sim.read('qpos')['qpos'].copy()
    sim.step(5)
    np.testing.assert_allclose(sim.read('qpos')['qpos'], start, atol=1e-5)
    np.testing.assert_allclose(sim.read('qvel')['qvel'], 0, atol=1e-5)


TUMBLING = RESTING.replace('<body pos="0 0 .1">', '<body pos="0 0 .132" euler="12 -7 0">')
RECORDS = {'body_mass': np.array([[0.0, 2.5]], np.float32),
           'body_ipos': np.array([[[0.0, 0.0, 0.0], [0.02, -0.01, 0.015]]], np.float32),
           'body_inertia': np.array([[np.zeros((3, 3)), [[0.02, 0.002, 0.0], [0.002, 0.03, 0.001],
                                                         [0.0, 0.001, 0.025]]]], np.float32)}


@pytest.mark.simulator
@pytest.mark.parametrize('method', ['pgs', 'tgs'])
def test_kernels_match_the_host_solve_with_records(method):
    """A tilted box with drawn mass, centre of mass and a full inertia tensor lands on the floor: the kernels
    give the motion and the row forces of the "cpu" solve."""
    results = {}
    for device in ('cpu', 'simulator'):
        sim = Sim(TUMBLING, 1, device, np.float32,
                  options=(_options(method), ns.rigid.Options(body_override=RECORDS)))
        sim.write(qvel=np.array([[0.3, -0.2, 0.0, 1.0, 2.0, -1.5]], np.float32))
        sim.step(25)
        results[device] = sim.read('qpos', 'qvel', 'efc_force')
    for name, value in results['simulator'].items():
        expected = results['cpu'][name]
        np.testing.assert_allclose(value, expected, rtol=1e-3, atol=1e-3 * (1 + np.abs(expected).max()),
                                   err_msg=name)


def _rows_read_by_sensors_and_reports(device, method, dtype=np.float32, settle=10, window=40):
    """Per-step (touch reading, report normal force, contact-row normal force) of the resting box after ``settle``
    steps, for ``window`` steps."""
    sim = Sim(TOUCH, 1, device, dtype, options=(_options(method),))
    sim.step(settle)
    steps = []
    for _ in range(window):
        sim.step()
        report = sim.query('contact_report', geom_ids=(1,))
        steps.append((sim.read('sensordata')['sensordata'][:, 0], np.abs(report.net_force[:, 0, 2]),
                      _contact_force(sim)))
    return np.array(steps)


@pytest.mark.simulator
@pytest.mark.parametrize('method', ['pgs', 'tgs'])
def test_kernels_fill_the_rows_that_sensors_and_reports_read(method):
    """Touch sensors and contact_report read the row forces of the kernels; over time they carry the weight of the
    resting box.

    Every step the touch reading and the report's normal force equal the normal force of the kernels' contact rows.
    The weight is checked on the mean over the window, not on one step: in float32 the TGS frame closes the
    penetration within the step and leaves the box on the surface, where the next contact drops out (its distance
    rounds above zero), so the force of a resting box cycles 3mg, 0, mg, 0; the "cpu" solve in float32 gives the
    same sequence, while in float64 its contact persists (test_tgs_resting_force_cycle_is_the_host_solve). By
    momentum balance the mean over 40 steps is the weight within m * |dv| / (40 dt) <= 2.5% (|dv| <= g dt).
    """
    touch, report, rows = _rows_read_by_sensors_and_reports('simulator', method).transpose(1, 0, 2)
    np.testing.assert_allclose(touch, rows, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(report, rows, rtol=1e-3, atol=1e-3)
    assert rows.min() >= 0
    np.testing.assert_allclose(rows.mean(axis=0), MASS * GRAVITY, rtol=0.05)
    if method == 'pgs':
        # the PGS contact persists (soft rows), so every step carries the weight, as the single-step check did
        np.testing.assert_allclose(rows, MASS * GRAVITY, rtol=0.05)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_tgs_resting_force_cycle_is_the_host_solve(dtype):
    """The host TGS solve of the resting box carries its weight on the mean over the window; in float64 the contact
    persists and every step carries it (in float32 the force cycles, see the simulator test above). The sensors and
    the report read the rows."""
    touch, report, rows = _rows_read_by_sensors_and_reports('cpu', 'tgs', dtype).transpose(1, 0, 2)
    np.testing.assert_allclose(touch, rows, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(report, rows, rtol=1e-3, atol=1e-3)
    assert rows.min() >= 0
    np.testing.assert_allclose(rows.mean(axis=0), MASS * GRAVITY, rtol=0.05)
    if dtype == np.float64:
        np.testing.assert_allclose(rows, MASS * GRAVITY, rtol=0.05)


def _touch_rows(device, method, steps):
    """(steps, 2) per step: the contact-row force sum and the touch sensor; and the Sim after the last step."""
    sim = Sim(TOUCH, 1, device, np.float32, options=(_options(method),))
    rows = []
    for _ in range(steps):
        sim.step()
        rows.append((_contact_force(sim)[0], sim.read('sensordata')['sensordata'][0, 0]))
    return np.array(rows, np.float64), sim


@pytest.mark.simulator
def test_pgs_kernel_fills_the_rows_that_sensors_and_reports_read():
    """Touch sensors and contact_report read the row forces of the pgs_solve kernel: the weight of the resting box."""
    sim = Sim(TOUCH, 1, 'simulator', options=(_options('pgs'),))
    sim.step(50)
    np.testing.assert_allclose(sim.read('sensordata')['sensordata'][:, 0], MASS * GRAVITY, rtol=0.05)
    report = sim.query('contact_report', geom_ids=(1,))
    np.testing.assert_allclose(np.abs(report.net_force[:, 0, 2]), MASS * GRAVITY, rtol=0.05)


@pytest.mark.simulator
def test_tgs_kernel_fills_the_rows_that_sensors_and_reports_read():
    """Touch sensors and contact_report read the row forces of the TGS kernel, step by step as on "cpu".

    In float32 (the only dtype of the kernel) the resting box does not settle under TGS, on "cpu" either: the solve
    lifts it back to zero distance, where no contact is generated for the next step, so the rows carry 3, 0, 1 and
    0 times the weight in turn (float64 settles; tests above). The rows average the weight over whole cycles.
    """
    weight = MASS * GRAVITY
    (actual, sim), (expected, _) = _touch_rows('simulator', 'tgs', 40), _touch_rows('cpu', 'tgs', 40)
    np.testing.assert_allclose(actual[:, 1], actual[:, 0], rtol=1e-5, atol=1e-5 * weight, err_msg='touch sensor')
    for _ in range(4):  # a step whose rows carry a force
        if _contact_force(sim)[0] > weight / 2:
            break
        sim.step()
    force = _contact_force(sim)[0]
    assert force > weight / 2
    report = sim.query('contact_report', geom_ids=(1,))
    np.testing.assert_allclose(np.abs(report.net_force[0, 0, 2]), force, rtol=1e-5, atol=1e-5 * weight,
                               err_msg='contact_report')
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3 * weight)
    np.testing.assert_allclose(actual[-32:, 1].mean(), weight, rtol=0.05)


def test_whole_solve_variants_refuse_sensors_that_read_the_row_forces():
    with pytest.raises(UnsupportedSettingError, match='leave pgs_solve unset'):
        Sim(TOUCH, 1, 'cpu', options=(Options(method='pgs', pgs_solve='island_step'),))
