import mujoco
import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal.static import BINDING
from neuron_sim.constraint.contact_rows.pyramid_slot_rows import pyramid_slot_rows
from tests.constraint.contact_rows.test_pyramid_slot_rows import _model
from tests.constraint.core.test_efc_jac import compile_program


def scene(model, contacts, changed):
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    dims = np.array([6, 4, 3], np.int32)
    addresses = np.full(3, -1, np.int32)
    axes = np.full((3, 6, model.nv), 7, np.float32)
    friction = np.full((3, 5), .5, np.float32)
    for slot, dim in contacts:
        contact = mujoco.MjContact()
        contact.geom[:] = model.geom('floor').id, model.geom(f'ball{slot}').id
        contact.flex[:] = contact.elem[:] = contact.vert[:] = -1
        contact.dim, contact.dist = dim, -.125
        contact.pos[:] = [slot + .0625, .03125, 0]
        frame = contact.frame.reshape(3, 3)
        frame[:] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
        if changed and slot == 2:
            frame[:2] *= -1
        contact.friction[:] = friction[slot] = (.25 + np.arange(5) * .0625) * (1 + slot)
        assert mujoco.mj_addContact(model, data, contact) == 0
        linear = np.empty((3, model.nv))
        angular = np.empty_like(linear)
        mujoco.mj_jac(model, data, linear, angular, contact.pos, model.geom_bodyid[contact.geom[1]])
        axes[slot] = np.concatenate((frame @ linear, frame @ angular))
    mujoco.mj_makeConstraint(model, data)
    rows = {}
    for compact, (slot, dim) in enumerate(contacts):
        addresses[slot] = data.contact[compact].efc_address
        dims[slot] = dim
        owned = np.flatnonzero((data.efc_id == compact) &
                               (data.efc_type == mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL))
        assert owned.size == 2 * (dim - 1)
        rows[slot] = owned, data.efc_J.reshape(-1, model.nv)[owned]
    return (dims, addresses, axes, friction), rows


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('compiled', [False, True], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_slot_ranges(nenv, compiled, tmp_path):
    from neuron_sim.constraint.contact_rows import pyramid_slot_row_ranges as device
    from tests.support import kernel_contract_checks as _testing

    model = _model((3, 4, 6))
    group = (nenv + 127) // 128
    plans = ([(2, 6), (0, 3)], [(0, 6), (2, 3)], [(2, 4)], [], [(1, 4), (2, 3), (0, 6)],
             [(0, 4), (1, 1), (2, 6)])
    ids = np.full(128 * group, 3)
    ids[:nenv] = np.arange(nenv) % len(plans)
    nrow = model.nv + 24
    initial = (100 + np.arange(ids.size * nrow * model.nv, dtype='f')).reshape(ids.size, nrow, model.nv)
    kernel = device.build(3, 5, model.nv, nrow, group)
    baseline = None
    for changed in (False, True):
        scenes = [scene(model, plan, changed) for plan in plans]
        fields = [np.stack(field)[ids] for field in zip(*(item[0] for item in scenes), strict=True)]
        numpy_ref = pyramid_slot_rows(*fields, initial)
        args = [field.reshape(shape) for field, shape in zip((*fields, initial), kernel.shapes, strict=True)]
        if compiled:
            (out,), _, _ = compile_program(kernel, args, tmp_path / str(changed))
        else:
            with _testing.simulator_only():
                out, = kernel.simulate_batch(*args)
        actual = out.reshape(initial.shape)
        reference = initial.astype(np.float64)
        owner = np.full(initial.shape[:2], -1)
        for env, case in enumerate(ids):
            for slot, (rows, values) in scenes[case][1].items():
                reference[env, rows] = values
                owner[env, rows] = slot
        written = np.any(actual != initial, axis=-1)
        np.testing.assert_array_equal(written, owner >= 0)
        np.testing.assert_array_equal(written, np.any(numpy_ref != initial, axis=-1))
        np.testing.assert_array_equal(actual[owner < 0], initial[owner < 0])
        got = {'efc_J': actual[owner >= 0]}
        _testing.assert_kernel_fields(BINDING.segment, '*', got, {'efc_J': numpy_ref[owner >= 0]})
        testing.assert_fields(got, {'efc_J': reference[owner >= 0]}, BINDING.segment, dtype=np.float32)
        if changed:
            np.testing.assert_array_equal(np.any(actual != baseline, axis=-1), owner == 2)
        else:
            baseline = actual.copy()
