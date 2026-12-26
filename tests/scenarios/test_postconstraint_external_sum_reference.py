import copy

import mujoco
import numpy as np
import pytest

from tests.support.fixtures import assert_fields


def rebuild_input(source, *, user, contact):
    """Copy a prepared C snapshot, switching only the two selected force sources."""
    data = copy.copy(source)
    if not user:
        data.xfrc_applied[:] = 0
    if not contact:
        kinds = mujoco.mjtConstraint
        rows = np.isin(data.efc_type, [kinds.mjCNSTR_CONTACT_FRICTIONLESS,
                                       kinds.mjCNSTR_CONTACT_PYRAMIDAL, kinds.mjCNSTR_CONTACT_ELLIPTIC])
        data.efc_force[rows] = 0
    return data


def compare_external_sum(baseline, user_only, contact_only, combined):
    """Compare complete (torque, force) arrays relative to one shared baseline."""
    expected = baseline + (user_only - baseline) + (contact_only - baseline)
    assert_fields({'cfrc_ext': combined}, {'cfrc_ext': expected}, 'rne_postconstraint', dtype=combined.dtype)


def _four_outputs(cone, touching):
    model = mujoco.MjModel.from_xml_string(f'''
        <mujoco><option cone="{cone}"/><worldbody>
          <body name="left"><freejoint/><geom size=".125"/></body>
          <body pos=".1875 0 0"><freejoint/><geom size=".125"/></body>
        </worldbody><equality><connect body1="left" anchor="0 .125 0"/></equality></mujoco>''')
    source = mujoco.MjData(model)
    if not touching:
        source.qpos[7] += 1
    mujoco.mj_forward(model, source)
    assert source.ncon == int(touching)
    source.efc_force[:] = np.arange(1, source.nefc + 1)
    if touching:
        address = source.contact[0].efc_address
        assert address >= 0
        rows = (4096, 512, 1024) if cone == 'elliptic' else (1024, 512, 1280, 256)
        source.efc_force[address:address + len(rows)] = rows
    left = model.body('left').id
    source.xfrc_applied[left] = (3, -4, 5, 2, -96, -3)

    def evaluate(user, contact):
        data = rebuild_input(source, user=user, contact=contact)
        mujoco.mj_rnePostConstraint(model, data)
        return data.cfrc_ext.copy()

    baseline, user_only, contact_only, combined = (
        evaluate(*switches) for switches in [(False, False), (True, False), (False, True), (True, True)]
    )
    assert np.any(baseline[left])
    if touching:
        user_delta = (user_only - baseline)[left]
        contact_delta = (contact_only - baseline)[left]
        assert np.any(user_delta[3:]) and np.any(contact_delta[3:])
        assert np.any(np.cross(user_delta[:3], contact_delta[:3]))
    else:
        np.testing.assert_array_equal(contact_only, baseline)
    return baseline, user_only, contact_only, combined


@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_postconstraint_external_sum(cone, dtype):
    cases = [_four_outputs(cone, touching) for touching in (True, False)]
    compare_external_sum(*(np.stack(values).astype(dtype) for values in zip(*cases, strict=True)))


@pytest.mark.parametrize('fault', ['overwrite_user', 'omit_contact_torque'])
@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_reject_bad_sum(cone, dtype, fault):
    baseline, user_only, contact_only, combined = (values.astype(dtype) for values in _four_outputs(cone, True))
    if fault == 'overwrite_user':
        combined[:] = contact_only
    else:
        combined[:, :3] = user_only[:, :3]
    with pytest.raises(AssertionError, match='cfrc_ext:'):
        compare_external_sum(baseline, user_only, contact_only, combined)
