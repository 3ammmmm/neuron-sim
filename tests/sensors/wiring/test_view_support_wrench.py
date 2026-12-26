"""view_support_wrench as a query: the four foot loads of a standing quadruped batch on the world floor plane."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.sensors.wiring.test_actuator_work_view import matches
from tests.sensors.wiring.test_contact_report import CONTACT, feet, frame, standing


def foot_groups(mjm):
    """One group per foot (in the order of ``LEGS``), ``-1`` for every other geometry."""
    groups = np.full(mjm.ngeom, -1)
    groups[feet(mjm)] = np.arange(4)
    return groups


def contact_channels(sim, groups):
    """The point wrenches of the current contacts, as documented by the query: first the side of each record's
    first geometry (minus the reported force), then the side of its second geometry (the reported force)."""
    report = ops.reference('contact_report')(sim._model, frame(sim, *CONTACT), geom_ids=())
    pos, force, group = [], [], []
    for side, sign in ((0, -1), (1, 1)):
        geom = report.geom[..., side]
        pos.append(report.pos)
        force.append(sign * report.force)
        group.append(np.where(geom >= 0, groups[geom], -1))
    pos, force, group = (np.concatenate(values, axis=1) for values in (pos, force, group))
    valid = group >= 0
    return pos, force, np.where(valid, group, 0).astype(np.int32), valid


def test_view_support_wrench_query():
    mjm, sim = standing()
    groups = foot_groups(mjm)
    pos, force, group, valid = contact_channels(sim, groups)
    nenv, dtype = len(pos), pos.dtype
    origin = np.zeros((nenv, 3), dtype)
    quat = np.broadcast_to(np.array([1, 0, 0, 0], dtype), (nenv, 4))
    reference = ops.reference('view_support_wrench')
    result = sim.query('view_support_wrench', geom_group=groups)
    expected = reference(pos, force, np.zeros_like(pos), group, origin, quat, ngroup=4, valid=valid)
    matches(result, expected)
    assert np.any(result.count > 0)
    given = sim.query('view_support_wrench', pos=pos, force=force, group=group, valid=valid, ngroup=4)
    matches(given, expected)
    with pytest.raises(ValueError):
        sim.query('view_support_wrench', geom_group=groups, pos=pos)
