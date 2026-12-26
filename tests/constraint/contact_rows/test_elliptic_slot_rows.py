import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields
from neuron_sim.constraint.contact_rows.elliptic_slot_rows import elliptic_slot_rows


def _check(actual, reference):
    assert_fields({'efc_J': actual}, {'efc_J': reference}, 'constraint_contact_elliptic', dtype=actual.dtype)


@pytest.mark.parametrize('order', [(3, 6), (6, 3)], ids=['linear-first', 'rolling-first'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 3])
def test_elliptic_slot_rows(order, dtype, nenv):
    bodies = ''.join(f'<body pos="0 {dim} 0"><freejoint/><geom name="{side}{dim}"/></body>'
                     for dim in (3, 6) for side in ('a', 'b'))
    pairs = ''.join(f'<pair geom1="a{dim}" geom2="b{dim}" condim="{dim}"/>' for dim in (3, 6))
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="elliptic" jacobian="dense"/>
        <default><geom size=".25" contype="0" conaffinity="0"/></default>
        <worldbody>{bodies}</worldbody><contact>{pairs}</contact></mujoco>''')
    dims = np.full((nenv, 4), 6, np.int32)
    address = np.full_like(dims, -1)
    valid = np.zeros_like(dims, bool)
    frame = np.full((*dims.shape, 3, 3), np.nan, dtype)
    jacp1, jacr1, jacp2, jacr2 = np.full((4, *dims.shape, model.nv, 3), np.nan, dtype)
    initial = np.arange(nenv * 18 * model.nv, dtype=dtype).reshape(nenv, 18, model.nv) + 10
    expected = initial.astype(np.float64)
    touched = np.zeros(initial.shape[:2], bool)
    rolling_starts, later_starts = [], []
    for env in range(nenv):
        source = mujoco.MjData(model)
        poses = source.qpos.reshape(2, 2, 7)
        for index, pose in enumerate(poses):
            pose[1, :3] += np.array([.27 + .03 * env, .09 - .14 * index, .11 + .03 * index], dtype=dtype)
        source.qpos[:] = source.qpos.astype(dtype)
        mujoco.mj_fwdPosition(model, source)
        assert source.ncon == 2
        for contact in source.contact:
            contact.frame[:] = contact.frame.astype(dtype)
            contact.pos[:] = contact.pos.astype(dtype)
        mujoco.mj_makeConstraint(model, source)
        contacts = {contact.dim: (index, contact) for index, contact in enumerate(source.contact)}
        start = 1 + env
        slots = (1, 3) if env != 1 else (2, 0)
        for slot, dim in zip(slots, order, strict=True):
            index, contact = contacts[dim]
            dims[env, slot], address[env, slot], valid[env, slot] = dim, start, True
            frame[env, slot] = contact.frame.reshape(3, 3)
            for geom, jacp, jacr in zip(contact.geom, (jacp1, jacp2), (jacr1, jacr2), strict=True):
                linear, angular = np.empty((2, 3, model.nv))
                mujoco.mj_jac(model, source, linear, angular, contact.pos, model.geom_bodyid[geom])
                jacp[env, slot], jacr[env, slot] = linear.T, angular.T
                np.testing.assert_array_equal(jacp[env, slot], linear.T)
                np.testing.assert_array_equal(jacr[env, slot], angular.T)
            rows = contact.efc_address + np.arange(dim)
            np.testing.assert_array_equal(source.efc_id[rows], index)
            reference = source.efc_J.reshape(source.nefc, model.nv)[rows]
            expected[env, start:start + dim] = reference
            touched[env, start:start + dim] = True
            if dim == 6:
                assert np.linalg.matrix_rank(reference) == 6
                rolling_starts.append(start)
            if slot == slots[1]:
                later_starts.append(start)
            start += dim + env
        hole, rowless = sorted(set(range(4)) - set(slots))
        address[env, hole] = 0
        valid[env, rowless] = True

    actual = elliptic_slot_rows(initial, frame, dims, address, valid, jacp1, jacr1, jacp2, jacr2)
    for env, (rolling, later) in enumerate(zip(rolling_starts, later_starts, strict=True)):
        _check(actual[env, rolling + 3:rolling + 6], expected[env, rolling + 3:rolling + 6])
        _check(actual[env, later], expected[env, later])
    _check(actual[touched], expected[touched])
    np.testing.assert_array_equal(actual[~touched], expected[~touched])
