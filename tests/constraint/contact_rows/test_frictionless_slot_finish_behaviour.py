"""A packed C row can change owners between independent fixed-slot imports."""

import mujoco
import numpy as np
import pytest

from tests.support.contact.contact_import_env import contact_import_env
from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.contact_rows.frictionless_slot_finish.reference import frictionless_slot_finish
from neuron_sim.constraint.contact_rows.frictionless_slot_row import frictionless_slot_row


def _model(dtype):
    bodies = ''.join(f'<body pos="{index} 0 .25"><joint type="slide" axis="0 0 1"/>'
                     f'<geom name="ball{index}" size=".25" mass="{1 + index}"/></body>' for index in range(3))
    pairs = ''.join(f'<pair geom1="floor" geom2="ball{index}" condim="1"/>' for index in range(3))
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option jacobian="dense" timestep=".001953125"/>
        <default><geom contype="0" conaffinity="0"/></default><worldbody>
        <geom name="floor" type="plane" size="4 1 .25"/>{bodies}</worldbody><contact>{pairs}</contact></mujoco>''')
    mjm.pair_margin[:] = np.array([.002, .005, .009], dtype=dtype)
    mjm.pair_solref[:] = np.array([[.023, .71], [.037, .89], [.049, 1.12]], dtype=dtype)
    mjm.pair_solimp[:] = np.array([[.5, .88, .05, .5, 2], [.6, .91, .04, .5, 2], [.7, .96, .03, .5, 2]], dtype=dtype)
    return mjm


def _frame(mjm, model, dtype, qpos, qvel):
    source = mujoco.MjData(mjm)
    source.qpos[:] = np.asarray(qpos, dtype=dtype)
    source.qvel[:] = np.asarray(qvel, dtype=dtype)
    mujoco.mj_forward(mjm, source)
    assert source.nefc == source.ncon == 2
    np.testing.assert_array_equal(source.efc_type, mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
    fields = ('efc_J', 'efc_pos', 'efc_margin', 'efc_D', 'efc_aref')
    want = {field: getattr(source, field).copy() for field in fields}
    want['efc_J'] = want['efc_J'].reshape(source.nefc, model.nv)
    geoms = source.contact.geom[source.efc_id].copy()

    data = loader.make_data(model, 1, dtype).replace(**{
        key: getattr(source, key)[None].astype(dtype) for key in ('cdof', 'subtree_com', 'qvel')})
    data, address, owners = contact_import_env(model, data, source)
    slots = owners[0]
    assert address.shape == (1, 3) and np.count_nonzero(address >= 0) == len(slots)
    assert np.all((0 <= slots) & (slots < address.shape[1]))
    np.testing.assert_array_equal(address[0, slots], np.arange(source.nefc))
    np.testing.assert_array_equal(data.contact_geom[0, slots], geoms)
    np.testing.assert_array_equal(np.column_stack((mjm.pair_geom1, mjm.pair_geom2))[slots], geoms)

    layout = make_constraint_layout(model)
    rows = layout.contact_efc_address[slots]
    data.efc_type[:] = layout.efc_type
    data.efc_id[:] = layout.efc_id
    for packed, (slot, row) in enumerate(zip(slots, rows, strict=True)):
        jac, pos, margin = frictionless_slot_row(model, data, slot)
        np.testing.assert_array_equal(np.flatnonzero(jac[0]), np.flatnonzero(want['efc_J'][packed]))
        data.efc_J[:, row], data.efc_pos[:, row], data.efc_margin[:, row] = jac, pos, margin
        data.efc_pos_imp[:, row] = pos - margin
        bodies = model.geom_bodyid[data.contact_geom[:, slot]]
        data.efc_invweight[:, row] = model.body_invweight0[bodies, 0].sum(axis=1)
        data.efc_active[:, row] = True
    result = frictionless_slot_finish(model, data)
    for stage, keys in [('constraint_contact_frictionless', fields[:3]), ('constraint_assemble', fields[3:])]:
        got = {key: getattr(result, key)[0, rows] for key in keys}
        assert all(values.dtype == dtype for values in got.values())
        testing.assert_fields(got, {key: want[key] for key in keys}, stage, dtype=dtype)
    return data, slots, want['efc_J']


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('qvel', [(0, 0, 0), (-.127, .253, -.379)], ids=['stationary', 'moving'])
def test_changed_contact_owner(dtype, qvel):
    mjm = _model(dtype)
    model = loader.put_model(mjm).cast(dtype)
    _, previous, first = _frame(mjm, model, dtype, [-.011, -.016, .25], qvel)
    current, slots, second = _frame(mjm, model, dtype, [.25, -.016, -.012], qvel)
    packed, = np.flatnonzero(np.isin(previous, slots) & (previous != slots))
    stale, _, _ = frictionless_slot_row(model, current, previous[packed])
    assert not np.array_equal(np.flatnonzero(first[packed]), np.flatnonzero(second[packed]))
    assert not np.array_equal(np.flatnonzero(stale[0]), np.flatnonzero(second[packed]))
