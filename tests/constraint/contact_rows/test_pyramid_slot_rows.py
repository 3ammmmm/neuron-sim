import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.constraint.contact_rows.pyramid_slot_rows import pyramid_slot_rows
from neuron_sim.primitives.support.reference import jac
from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal.reference import BINDING


def _model(dims):
    bodies = ''.join(f'<body pos="{slot} 0 .125"><joint type="free" frictionloss=".125"/>'
                     f'<geom name="ball{slot}" size=".25"/></body>' for slot in range(3))
    pairs = ''.join(f'<pair geom1="floor" geom2="ball{slot}" condim="{dim}"/>'
                    for slot, dim in enumerate(dims))
    return mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="pyramidal" jacobian="dense"/>
        <default><geom contype="0" conaffinity="0"/></default>
        <worldbody><geom name="floor" type="plane" size="4 4 .125"/>{bodies}</worldbody>
        <contact>{pairs}</contact></mujoco>''')


@pytest.mark.parametrize('dims', [(3, 3, 6), (6, 3, 3)], ids=['3-6', '6-3'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 5], ids=['single', 'mixed'])
def test_slot_rows(dims, dtype, nenv):
    mjm = _model(dims)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.make_data(model, nenv, dtype)
    geoms = [mjm.geom(f'ball{slot}').id for slot in range(3)]
    bodies = mjm.geom_bodyid[geoms]
    address = np.full((nenv, 3), -1, dtype=np.int32)
    dim = np.broadcast_to(dims, address.shape).copy()
    heights = [(.125, .5, .1875), (.5, .5, .125), (.125, .5, .5), (.5, .5, .5), (.1875, .125, .125)]
    sources = []
    for env in range(nenv):
        source = mujoco.MjData(mjm)
        source.qpos[2::7] = np.asarray(heights[env], dtype)
        mujoco.mj_fwdPosition(mjm, source)
        for contact in source.contact:
            slot = geoms.index(contact.geom2)
            contact.friction[:] = np.asarray([.71, .83, .35, .19, .27], dtype) * dtype(1 + slot + env / 8)
        mujoco.mj_makeConstraint(mjm, source)
        data.cdof[env] = source.cdof
        data.subtree_com[env] = source.subtree_com
        for contact in source.contact:
            slot = geoms.index(contact.geom2)
            assert contact.dim == dim[env, slot]
            address[env, slot] = contact.efc_address
            data.contact_pos[env, slot] = contact.pos
            data.contact_frame[env, slot] = contact.frame.reshape(3, 3)
            data.contact_friction[env, slot] = contact.friction
        sources.append(source)

    np.testing.assert_array_equal(address >= 0, np.asarray(heights[:nenv]) < .25)
    first = jac(model, data, data.contact_pos, np.full(3, mjm.geom_bodyid[mjm.geom('floor').id]))
    second = jac(model, data, data.contact_pos, bodies)
    axes = np.concatenate([data.contact_frame @ (right - left).swapaxes(-1, -2)
                           for left, right in zip(first, second, strict=True)], axis=2)
    nrow = max(source.nefc for source in sources) + 10
    initial = 100 + np.arange(nenv * nrow * model.nv, dtype=dtype).reshape(nenv, nrow, model.nv)
    slots = slice(None, None, -1 if nenv > 1 else 1)
    actual = pyramid_slot_rows(dim[:, slots], address[:, slots], axes[:, slots],
                               data.contact_friction[:, slots], initial.copy())
    for env, source in enumerate(sources):
        target = np.zeros(nrow, dtype=bool)
        for index, contact in enumerate(source.contact):
            rows = np.flatnonzero((source.efc_type == mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL) &
                                  (source.efc_id == index))
            assert len(rows) == 2 * (contact.dim - 1)
            target[rows] = True
            body = mjm.geom_bodyid[contact.geom2]
            for row in rows:
                owners = np.unique(mjm.dof_bodyid[actual[env, row] != 0])
                testing.assert_fields({'owner': owners, 'efc_J': actual[env, row]},
                                      {'owner': np.array([body]), 'efc_J': source.efc_J.reshape(-1, model.nv)[row]},
                                      BINDING.segment, dtype=dtype)
        np.testing.assert_array_equal(actual[env, ~target], initial[env, ~target])
