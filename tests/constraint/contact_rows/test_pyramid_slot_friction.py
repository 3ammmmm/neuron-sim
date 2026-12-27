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


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_kernel_slot_friction(nenv):
    """The kernel against the reference on records mapped to slots in every order, dropped records and empty slots."""
    from neuron_sim.constraint.contact_rows.pyramid_slot_friction import kernel as device
    from neuron_sim.runtime import loader
    from neuron_sim.runtime.layout_constraint import make_constraint_layout
    from tests.support import kernel_contract_checks as _testing

    mjm = _model((6, 3, 6))
    mjm.dof_frictionloss[:] = 0
    model = loader.put_model(mjm)
    group = (nenv + 127) // 128
    kernel = device.build(model, group)
    rows = make_constraint_layout(model).nefc_max
    total = 128 * group
    rng = np.random.default_rng(31 + nenv)
    dim = np.tile(np.array([6, 3, 6], np.int32), (total, 1))
    address = np.tile(np.array([0, 10, 14], np.int32), (total, 1))
    assert rows == 24
    address[1::3, 1] = -1
    plans = np.array([[0, 2, -1], [2, 0, 1], [-1, -1, -1], [1, -1, 2]], np.int32)
    mapping = plans[np.arange(total) % len(plans)]
    axes = rng.normal(size=(total, 3, 6, model.nv)).astype(np.float32)
    friction = rng.uniform(.125, 1, size=(total, 3, 5)).astype(np.float32)
    slot_base = rng.uniform(.125, 1, size=(total, 3, 5)).astype(np.float32)
    initial = np.full((total, rows, model.nv), -23, np.float32)
    fields = (dim, address, axes, friction, mapping, slot_base, initial)
    numpy_ref = pyramid_slot_friction(*fields)
    args = [field.reshape(shape) for field, shape in zip(fields, kernel.shapes, strict=True)]
    with _testing.simulator_only():
        out, = kernel.simulate_batch(*args)
    actual = out.reshape(initial.shape)
    np.testing.assert_array_equal(actual != initial, numpy_ref != initial)
    assert np.any(numpy_ref != initial)
    _testing.assert_kernel_fields(BINDING.segment, '*', {'efc_J': actual}, {'efc_J': numpy_ref})
