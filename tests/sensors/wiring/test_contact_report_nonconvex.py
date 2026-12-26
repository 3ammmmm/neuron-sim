"""contact_report on a Sim with decomposed meshes: records, geom_ids and net forces name the MJCF geoms.

The scene is the groove mesh (MJCF geom 0, three convex pieces, model geoms 0 to 2) with a ball (MJCF geom 1,
model geom 3) resting on its top faces; in the third environment the ball rests on a later piece.
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import ops
from neuron_sim.contact.wiring.nonconvex_mesh import source_geoms

pytest.importorskip('scipy')

from tests.contact.wiring.test_nonconvex_contacts import ball_resting_on_the_groove  # noqa: E402
from tests.sensors.wiring.test_actuator_work_view import matches  # noqa: E402

MESH, BALL = 0, 1


@pytest.fixture(scope='module')
def sim():
    return ball_resting_on_the_groove()


def per_piece(sim):
    """The operator's own report of the stored frame: piece ids, no net forces."""
    return ops.reference('contact_report')(sim._model, sim._data, geom_ids=())


def test_records_name_the_mjcf_geoms(sim):
    report, pieces = sim.query('contact_report'), per_piece(sim)
    assert_array_equal(report.geom, source_geoms(sim._model, pieces.geom), strict=True)
    for name in ('total_count', 'count', 'overflow', 'slot', 'pos', 'normal', 'force'):
        assert_array_equal(getattr(report, name), getattr(pieces, name), err_msg=name, strict=True)
    assert (report.count > 0).all()
    present = report.geom >= 0
    assert report.geom[present].max() == BALL
    # the same ids as sim.read('contact_geom') for the same slots
    stored = sim.read('contact_geom')['contact_geom']
    for env in range(sim.nenv):
        count = report.count[env]
        assert_array_equal(report.geom[env, :count], stored[env, report.slot[env, :count]])


def test_net_force_sums_every_piece_of_the_mesh(sim):
    report = sim.query('contact_report')
    assert report.net_force.shape == (sim.nenv, 2, 3)
    for column, target in enumerate((MESH, BALL)):
        side = (report.geom[..., 1] == target).astype(report.force.dtype) - (report.geom[..., 0] == target)
        assert_allclose(report.net_force[:, column], (side[..., None] * report.force).sum(axis=1))
    assert_allclose(report.net_force[:, MESH], -report.net_force[:, BALL], atol=1e-9)
    # the ball rests: the mesh carries its weight in every environment, the one on a later piece included
    weight = float(np.asarray(sim._model.body_mass)[1]) * 9.81
    assert_allclose(report.net_force[:, BALL, 2], weight, rtol=5e-2)
    chosen = sim.query('contact_report', geom_ids=[BALL, MESH], capacity=1)
    assert chosen.net_force.shape == (sim.nenv, 2, 3)
    assert_array_equal(chosen.count, np.minimum(report.count, 1))


@pytest.mark.parametrize('geom_ids', [[2], [3], [-1], [0, 0]])
def test_geom_ids_are_mjcf_ids(sim, geom_ids):
    with pytest.raises(ValueError, match='distinct model geometry ids'):
        sim.query('contact_report', geom_ids=geom_ids)


def test_support_wrench_groups_mjcf_geoms(sim):
    groups = np.array([0, -1])
    report = sim.query('contact_report', geom_ids=())
    pos = np.concatenate((report.pos, report.pos), axis=1)
    force = np.concatenate((-report.force, report.force), axis=1)
    sides = np.concatenate((report.geom[..., 0], report.geom[..., 1]), axis=1)
    group = np.where(sides >= 0, groups[np.maximum(sides, 0)], -1)
    valid = group >= 0
    nenv, dtype = len(pos), pos.dtype
    origin = np.zeros((nenv, 3), dtype)
    quat = np.broadcast_to(np.array([1, 0, 0, 0], dtype), (nenv, 4))
    expected = ops.reference('view_support_wrench')(pos, force, np.zeros_like(pos),
                                                    np.where(valid, group, 0).astype(np.int32), origin, quat,
                                                    ngroup=1, valid=valid)
    matches(sim.query('view_support_wrench', geom_group=groups), expected)
    with pytest.raises(ValueError, match='per MJCF geometry'):
        sim.query('view_support_wrench', geom_group=np.array([0, 0, 0, -1]))
