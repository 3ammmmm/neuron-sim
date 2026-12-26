import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from tests.support.fixtures import assert_fields
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.narrowphase.narrowphase_sphere_ellipsoid import reference as narrowphase_sphere_ellipsoid
from neuron_sim.contact.narrowphase.sphere_ellipsoid_contacts import contacts
from neuron_sim.contact.narrowphase.sphere_ellipsoid_slot_write import sphere_ellipsoid_slot_write
from tests.contact.core.test_narrowphase_sphere_ellipsoid_dispatch import SEGMENT, _scene

FIELDS = ('pair_hit', 'cand_dist', 'cand_pos', 'cand_frame')


def _fixture(dtype, nenv):
    mjm = _scene(dtype, False, .1, (.5, .3, .2), 0, 35)
    model = loader.put_model(mjm).cast(dtype)
    data = loader.make_data(model, nenv, dtype)
    layout = make_contact_layout(model)
    family = next(group for group in layout.families if group.name == 'sphere_ellipsoid')
    np.testing.assert_array_equal(layout.pair_geom, [[0, 2], [3, 1], [4, 1]])
    assert family.pairs == slice(1, 3) and family.slots == slice(2, 4)
    data.pair_hit[:] = False
    data.pair_hit[::2, 0] = True
    for name in FIELDS[1:]:
        values = getattr(data, name)
        values[:] = np.arange(values.size).reshape(values.shape) + 17
    return mjm, model, data, family


def _snapshot(data):
    return {name: getattr(data, name).copy() for name in FIELDS}


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_swap_then_revoke(dtype):
    _, model, data, family = _fixture(dtype, 3)
    margins = make_contact_params(model).includemargin.copy()
    margins[3] = 2 * CONTACT_INACTIVE_DIST
    rows = np.array([2, 0, 1])
    payloads = []
    for index in (0, 1):
        dist = -(1 + rows + 4 * index).astype(dtype)
        pos = np.stack((dist, -dist, dist + 2), axis=1)
        frame = np.stack([np.roll(np.eye(3, dtype=dtype), (row + index) % 3, axis=0) for row in rows])
        payloads.append((np.ones(3, bool), dist, pos, frame))

    for assignments, revoke in [((0, 1), False), ((1, 0), False), ((1, 0), True)]:
        before = _snapshot(data)
        want = _snapshot(data)
        records = []
        for offset, source in enumerate(assignments):
            if revoke and offset == 0:
                continue
            valid, dist, pos, frame = payloads[source]
            records.append((offset, rows, (valid & (not revoke), dist, pos, frame)))
            want['pair_hit'][rows, 1 + offset] = not revoke
            for name, values, fill in zip(FIELDS[1:], (dist, pos, frame), (margins[3], 0, 0), strict=True):
                want[name][rows, 2 + offset] = fill if revoke else values
        result = sphere_ellipsoid_slot_write(data, family, margins, records)
        for name in FIELDS:
            np.testing.assert_array_equal(getattr(data, name), before[name])
            np.testing.assert_array_equal(getattr(result, name), want[name])
        data = result


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('nenv', [1, 3])
def test_rebuilt_shallow_geometry(dtype, nenv):
    mjm, model, data, family = _fixture(dtype, nenv)
    data.geom_xmat[:] = np.eye(3)
    data.geom_xmat[:, 1] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    data.geom_xpos[:, 1] = (.125, -.25, .5)
    data.geom_xpos[:, 2, 2] = 4
    offsets = [[(.43, .18, .05), (0, 0, .25)], [(1, 0, 0), (0, 0, .25)], [(.43, .18, .05), (0, 0, 2)]]
    records = []
    for offset, sphere in enumerate((3, 4)):
        local = np.asarray(offsets[:nenv], dtype=dtype)[:, offset]
        data.geom_xpos[:, sphere] = data.geom_xpos[:, 1] + np.matvec(data.geom_xmat[:, 1], local)
        record = contacts(model.geom_size[sphere, 0], model.geom_size[1], data.geom_xpos[:, sphere],
                          data.geom_xpos[:, 1], data.geom_xmat[:, 1], model.opt)
        records.append((offset, slice(None), record))
    result = sphere_ellipsoid_slot_write(data, family, make_contact_params(model).includemargin, records)
    formal = narrowphase_sphere_ellipsoid.candidates(model, data)
    assert_fields(_snapshot(result), _snapshot(formal), SEGMENT, dtype=dtype)

    source = mujoco.MjData(mjm)
    mujoco.mj_kinematics(mjm, source)
    for row in range(nenv):
        source.geom_xpos[:] = data.geom_xpos[row]
        source.geom_xmat[:] = data.geom_xmat[row].reshape(-1, 9)
        mujoco.mj_collision(mjm, source)
        by_geom = {tuple(contact.geom): contact for contact in source.contact}
        expected_pairs = ({(3, 1), (4, 1)}, {(4, 1)}, {(3, 1)})[row]
        assert by_geom.keys() == expected_pairs and source.ncon == len(expected_pairs)
        for offset, sphere in enumerate((3, 4)):
            contact = by_geom.get((sphere, 1))
            assert result.pair_hit[row, 1 + offset] == (contact is not None)
            values = ((CONTACT_INACTIVE_DIST, np.zeros(3), np.zeros((3, 3))) if contact is None else
                      (contact.dist, contact.pos, contact.frame.reshape(3, 3)))
            got = {name: getattr(result, name)[row, 2 + offset] for name in FIELDS[1:]}
            assert_fields(got, dict(zip(FIELDS[1:], values, strict=True)), SEGMENT, dtype=dtype)
