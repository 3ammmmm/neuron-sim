"""contact_wrench_view as a query: net contact load one body exerts on another in a simulation."""

import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.contact.wiring import _state
from tests.contact.wiring.test_contact_pair_events import resting

# floor (world body) on the bottom box, bottom box on the second box, and the same pair reversed
PAIRS = np.array([[0, 1], [1, 2], [2, 1]], np.int32)


def expected_wrench(sim, reference):
    fields = sim.read('contact_cand', 'contact_frame', 'contact_pos', 'contact_geom')
    force = _state.local_force(sim)
    nenv = force.shape[0]
    return ops.reference('contact_wrench_view')(
        force, fields['contact_frame'], fields['contact_pos'], fields['contact_geom'], sim._model.geom_bodyid,
        fields['contact_cand'] >= 0, np.broadcast_to(PAIRS, (nenv, *PAIRS.shape)),
        np.broadcast_to(reference.astype(force.dtype), (nenv, *reference.shape)), sim._model.opt.timestep)


def test_contact_wrench_view_sums_the_solved_contacts():
    sim = resting()
    reference = np.array([[0, 0, 0], [0, 0, .2], [0, 0, .2]], np.float32)
    result = sim.query('contact_wrench_view', body_pairs=PAIRS, reference=reference)
    expected = expected_wrench(sim, reference)
    for name, value in expected.items():
        np.testing.assert_array_equal(result[name], value, err_msg=name, strict=True)
    assert (result['count'][:, :2] > 0).all()
    np.testing.assert_array_equal(result['count'][:, 1], result['count'][:, 2])
    np.testing.assert_array_equal(result['force'][:, 1], -result['force'][:, 2])
    # the floor holds the stack up: the load on the bottom box points up
    assert (result['force'][:, 0, 2] > 0).all()
    np.testing.assert_array_equal(result['linear_impulse'],
                                  result['force'] * np.float32(sim._model.opt.timestep))


@pytest.mark.simulator
def test_contact_wrench_view_on_the_simulator():
    sim = resting(device='sim')
    reference = np.zeros((3, 3), np.float32)
    result = sim.query('contact_wrench_view', body_pairs=PAIRS, reference=reference)
    expected = expected_wrench(sim, reference)
    np.testing.assert_array_equal(result['count'], expected['count'], strict=True)
    bound = 16 * np.finfo(np.float32).eps
    for name in ('force', 'torque', 'linear_impulse', 'angular_impulse'):
        assert result[name].dtype == np.float32
        np.testing.assert_allclose(result[name], expected[name], rtol=bound, atol=bound, err_msg=name)


def test_contact_wrench_view_on_decomposed_meshes():
    """On a Sim with decomposed meshes the loads go to the bodies of the source geoms, named by MJCF geom ids."""
    pytest.importorskip('scipy')
    from tests.contact.wiring.test_nonconvex_contacts import ball_resting_on_the_groove

    sim = ball_resting_on_the_groove()
    nenv = sim.nenv
    # world (the groove's body) on the ball's body; the same restricted to the mesh geom 0 and the ball geom 1
    pairs = np.array([[0, 1], [0, 1], [1, 0]], np.int32)
    geoms = np.array([[-1, -1], [0, 1], [-1, -1]], np.int32)
    reference = np.zeros((3, 3), np.float32)
    result = sim.query('contact_wrench_view', body_pairs=pairs, reference=reference, geom_pairs=geoms)
    assert (result['count'][:, 0] > 0).all()
    np.testing.assert_array_equal(result['count'][:, 1], result['count'][:, 0])
    np.testing.assert_array_equal(result['force'][:, 2], -result['force'][:, 0])
    # the mesh holds the ball up against gravity
    weight = float(-sim._model.opt.gravity[2] * sim._model.body_mass[1])
    np.testing.assert_allclose(result['force'][:, 0, 2], weight, rtol=.05)
    assert result['force'].shape == (nenv, 3, 3)
    events = sim.query('contact_pair_events')
    assert all({event.geom for event in row} == {(0, 1)} for row in events.events)


def test_contact_wrench_view_refuses_bad_ids():
    """Ids out of range, floats, booleans and wrong shapes are refused instead of reading as "no contact"."""
    sim = resting()
    reference = np.zeros((3, 3), np.float32)
    nbody, ngeom = int(sim._model.nbody), int(sim._model.ngeom)

    def query(**args):
        return sim.query('contact_wrench_view', reference=args.pop('reference', reference), **args)

    with pytest.raises(IndexError, match='body_pairs'):
        query(body_pairs=np.array([[0, 1], [1, 2], [2, nbody]], np.int32))
    with pytest.raises(IndexError, match='body_pairs'):
        query(body_pairs=np.array([[0, 1], [1, 2], [-1, 1]], np.int32))
    with pytest.raises(TypeError, match='body_pairs'):
        query(body_pairs=np.array([[0, 1], [1, 2.7], [2, 1]]))
    with pytest.raises(TypeError, match='body_pairs'):
        query(body_pairs=[[0, 1], [True, 2], [2, 1]])
    with pytest.raises(TypeError, match='body_pairs'):
        query(body_pairs=PAIRS.astype(bool))
    with pytest.raises(ValueError, match='body_pairs'):
        query(body_pairs=PAIRS.ravel())
    with pytest.raises(ValueError, match='body_pairs'):
        query(body_pairs=np.broadcast_to(PAIRS, (sim.nenv + 1, *PAIRS.shape)))
    with pytest.raises(IndexError, match='geom_pairs'):
        query(body_pairs=PAIRS, geom_pairs=np.array([[-1, -1], [0, ngeom], [-1, -1]], np.int32))
    with pytest.raises(IndexError, match='geom_pairs'):
        query(body_pairs=PAIRS, geom_pairs=np.array([[-2, -1], [-1, -1], [-1, -1]], np.int32))
    with pytest.raises(TypeError, match='geom_pairs'):
        query(body_pairs=PAIRS, geom_pairs=np.full((3, 2), -1.))
    with pytest.raises(ValueError, match='geom_pairs'):
        query(body_pairs=PAIRS, geom_pairs=np.full((2, 2), -1, np.int32))
    # a list of Python ints is accepted, the same as the int32 array
    result = query(body_pairs=PAIRS.tolist())
    np.testing.assert_array_equal(result['count'], query(body_pairs=PAIRS)['count'])


def test_contact_wrench_view_checks_the_reference():
    """``reference`` needs one finite point per body pair; a (3,) point is accepted for one query."""
    sim = resting()
    nenv = sim.nenv
    with pytest.raises(ValueError, match='reference'):
        sim.query('contact_wrench_view', body_pairs=PAIRS, reference=np.zeros(3, np.float32))
    with pytest.raises(ValueError, match='reference'):
        sim.query('contact_wrench_view', body_pairs=PAIRS, reference=np.zeros((2, 3), np.float32))
    with pytest.raises(ValueError, match='reference'):
        sim.query('contact_wrench_view', body_pairs=PAIRS, reference=np.zeros((nenv + 1, 3, 3), np.float32))
    with pytest.raises(ValueError, match='reference'):
        sim.query('contact_wrench_view', body_pairs=PAIRS, reference=np.zeros((3, 2), np.float32))
    bad = np.zeros((3, 3), np.float32)
    bad[1, 2] = np.nan
    with pytest.raises(ValueError, match='finite'):
        sim.query('contact_wrench_view', body_pairs=PAIRS, reference=bad)
    bad[1, 2] = np.inf
    with pytest.raises(ValueError, match='finite'):
        sim.query('contact_wrench_view', body_pairs=PAIRS, reference=bad)
    # one query: a (3,) point, a (1, 3) table and an (nenv, 1, 3) table give the same torque
    one = PAIRS[1:2]
    point = np.array([0, 0, .2], np.float32)
    flat = sim.query('contact_wrench_view', body_pairs=one, reference=point)
    table = sim.query('contact_wrench_view', body_pairs=one, reference=point[None])
    rows = sim.query('contact_wrench_view', body_pairs=one, reference=np.broadcast_to(point, (nenv, 1, 3)))
    assert (table['count'] > 0).all()
    for name in ('torque', 'angular_impulse'):
        np.testing.assert_array_equal(flat[name], table[name], err_msg=name, strict=True)
        np.testing.assert_array_equal(rows[name], table[name], err_msg=name, strict=True)
    # the torque is taken about the point: the same as the matching row of the three-pair query
    full = sim.query('contact_wrench_view', body_pairs=PAIRS, reference=np.array([[0, 0, 0], point, point]))
    np.testing.assert_allclose(table['torque'][:, 0], full['torque'][:, 1], rtol=1e-6, atol=1e-6)
