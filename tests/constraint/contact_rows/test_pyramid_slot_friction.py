import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.constraint.contact_rows.pyramid_slot_friction.reference import pyramid_slot_friction
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal.reference import BINDING
from tests.constraint.contact_rows.test_pyramid_slot_rows import _model


@pytest.mark.parametrize('stage', ['original', 'swap', 'perturb'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 3])
def test_slot_friction(stage, dtype, nenv):
    model = _model((6, 3, 6))
    model.dof_frictionloss[:] = 0
    sources = []
    dim = np.tile([6, 3, 6], (nenv, 1))
    address = np.full((nenv, 3), -1)
    axes = np.zeros((nenv, 3, 6, model.nv), dtype)
    mapping = np.empty((nenv, 2), int)
    geoms = [model.geom(f'ball{slot}').id for slot in range(3)]
    for env in range(nenv):
        data = mujoco.MjData(model)
        data.qpos[2::7] = np.array([.125, .5, .1875], dtype)
        mujoco.mj_fwdPosition(model, data)
        assert data.ncon == 2 and data.nefc == 20
        for record, contact in enumerate(data.contact):
            slot = geoms.index(contact.geom2)
            mapping[env, record] = slot
            address[env, slot] = contact.efc_address
            linear, angular = np.empty((2, 3, model.nv))
            mujoco.mj_jac(model, data, linear, angular, contact.pos, model.geom_bodyid[contact.geom2])
            frame = contact.frame.reshape(3, 3)
            axes[env, slot] = np.concatenate((frame @ linear, frame @ angular))
        sources.append(data)
    np.testing.assert_array_equal(mapping, np.tile([0, 2], (nenv, 1)))

    original = np.array([[.73, .42, .31, .24, .17], [.36, .87, .13, .45, .52]], dtype)
    original = original + np.arange(nenv, dtype=dtype)[:, None, None] / dtype(8)
    swapped = original[:, ::-1]
    previous, current = (original, original) if stage == 'original' else (original, swapped)
    if stage == 'perturb':
        previous, current = swapped, swapped.copy()
        current[:, 1, 1] += dtype(.29)

    initial = np.full((nenv, 23, model.nv), -23, dtype)
    slot_base = np.full((nenv, 3, 5), -11, dtype)

    def assemble(friction):
        return pyramid_slot_friction(dim, address, axes, friction, mapping, slot_base, initial)

    before, actual = assemble(previous), assemble(current)
    changed = np.zeros_like(actual, dtype=bool)
    for env, data in enumerate(sources):
        data.contact.friction[:] = current[env].astype(np.float64)
        mujoco.mj_makeConstraint(model, data)
        for record, contact in enumerate(data.contact):
            slot = mapping[env, record]
            start = address[env, slot]
            assert contact.efc_address == start
            body = model.geom_bodyid[contact.geom2]
            dof = model.jnt_dofadr[model.body_jntadr[body]]
            for axis, columns in enumerate(((1, 3), (0, 4), (5,), (4,), (3,))):
                if stage == 'swap' or (stage == 'perturb' and slot == 2 and axis == 1):
                    pair = start + 2 * axis
                    changed[env, pair:pair + 2, dof + np.array(columns)] = True
        testing.assert_fields({'efc_J': actual[env, :data.nefc]},
                              {'efc_J': data.efc_J.reshape(data.nefc, model.nv)}, BINDING.segment, dtype=dtype)
        np.testing.assert_array_equal(actual[env, data.nefc:], -23)
    np.testing.assert_array_equal(actual != before, changed)
