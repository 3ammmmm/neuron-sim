"""group_wrench_view as a query: applied loads of a stepped pendula batch and external loads of a standing quadruped,
summed per body group."""

import numpy as np
import pytest

from neuron_sim import ops
from tests.sensors.wiring.test_actuator_work_view import matches, stepped
from tests.sensors.wiring.test_contact_report import standing

REF_BODY = np.array([1, 2])


def body_groups(nbody):
    """Two overlapping groups of bodies, the world body included in the second."""
    groups = np.zeros((2, nbody), bool)
    groups[0, 1:nbody // 2] = True
    groups[1, ::2] = True
    return groups


def applied(sim):
    """The state's applied loads as the operator takes them, one slot per body, and the body frames."""
    state = sim.read('xfrc_applied', 'xipos', 'xpos', 'xmat')
    nenv, nbody = state['xipos'].shape[:2]
    body_id = np.ascontiguousarray(np.broadcast_to(np.arange(nbody, dtype=np.int32), (nenv, nbody)))
    load = state['xfrc_applied']
    return (body_id, np.ascontiguousarray(load[..., :3]), state['xipos'], np.ascontiguousarray(load[..., 3:]),
            state['xpos'], state['xmat'])


def test_group_wrench_view_query():
    sim = stepped()
    body_id, force, point, torque, xpos, xmat = applied(sim)
    groups = body_groups(body_id.shape[1])
    reference = ops.reference('group_wrench_view')
    result = sim.query('group_wrench_view', groups=groups, ref_body=REF_BODY)
    expected = reference(body_id, force, point, torque, groups, np.ascontiguousarray(xpos[:, REF_BODY]))
    matches(result, expected)
    assert np.any(result != 0)
    local = sim.query('group_wrench_view', groups=groups, ref_body=REF_BODY, local=True)
    matches(local, reference(body_id, force, point, torque, groups, np.ascontiguousarray(xpos[:, REF_BODY]),
                             ref_mat=np.ascontiguousarray(xmat[:, REF_BODY])))
    origin = np.zeros((2, 3))
    given = sim.query('group_wrench_view', groups=groups, ref_pos=origin, body_id=body_id, force=force, point=point,
                      torque=torque)
    matches(given, reference(body_id, force, point, torque, groups, np.zeros((len(body_id), 2, 3))))
    with pytest.raises(ValueError):
        sim.query('group_wrench_view', groups=groups, ref_body=REF_BODY, source='cfrc_ext')


def test_group_wrench_view_external_loads():
    mjm, sim = standing()
    state = sim.read('cfrc_ext', 'subtree_com', 'xpos')
    nenv = len(state['xpos'])
    groups = np.arange(mjm.nbody)[None] > 0
    body_id = np.ascontiguousarray(np.broadcast_to(np.arange(mjm.nbody, dtype=np.int32), (nenv, mjm.nbody)))
    load = state['cfrc_ext']
    point = np.ascontiguousarray(state['subtree_com'][:, mjm.body_rootid])
    result = sim.query('group_wrench_view', groups=groups, ref_body=[1], source='cfrc_ext')
    expected = ops.reference('group_wrench_view')(body_id, np.ascontiguousarray(load[..., 3:]), point,
                                                  np.ascontiguousarray(load[..., :3]), groups,
                                                  np.ascontiguousarray(state['xpos'][:, [1]]))
    matches(result, expected)
    assert np.any(result[..., 2] > 0)


@pytest.mark.simulator
def test_group_wrench_view_simulator():
    sim = stepped(device='sim', dtype=np.float32)
    body_id, force, point, torque, xpos, xmat = applied(sim)
    groups = body_groups(body_id.shape[1])
    result = sim.query('group_wrench_view', groups=groups, ref_body=REF_BODY, local=True)
    expected = ops.run('group_wrench_view', body_id, force, point, torque, groups,
                       np.ascontiguousarray(xpos[:, REF_BODY]), ref_mat=np.ascontiguousarray(xmat[:, REF_BODY]),
                       device='sim')
    matches(result, expected)
