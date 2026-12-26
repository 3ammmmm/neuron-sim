from dataclasses import replace

import mujoco
import numpy as np
import pytest

from tests.support.cases.hfield_convex_c_cases import CASES


def check_rebuild(case):
    assert mujoco.mj_versionString() == "4.1.0"
    model = mujoco.MjModel.from_xml_string(case.xml)
    data = mujoco.MjData(model)
    assert model.ngeom == 2
    assert tuple(model.geom(index).name for index in range(2)) == case.geom_names
    np.testing.assert_array_equal(model.hfield_nrow, [5])
    np.testing.assert_array_equal(model.hfield_ncol, [5])
    np.testing.assert_array_equal(model.hfield_size[0, :2], [1., 1.])
    np.testing.assert_array_equal(model.hfield_data, np.zeros(25, dtype=case.hfield_dtype), strict=True)
    assert data.qpos.dtype == np.dtype(case.qpos_dtype)
    data.qpos[:] = case.qpos
    mujoco.mj_forward(model, data)

    assert data.ncon == len(case.contacts), "contact count"
    actual = [(tuple(contact.geom), contact.dist, tuple(contact.pos), tuple(contact.frame)) for contact in data.contact]
    assert sorted(actual) == sorted(case.contacts)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_c_round_trip(case):
    check_rebuild(case)
    if case.name.endswith("separated"):
        assert not case.contacts
    else:
        assert all(pair == (0, 1) and dist < 0 for pair, dist, _, _ in case.contacts)
        if case.name == "box-penetrating":
            assert len(case.contacts) == 8
        else:
            cells = {tuple(np.floor((np.asarray(pos[:2]) + 1.) / .5)) for _, _, pos, _ in case.contacts}
            assert len(cells) > 1


@pytest.mark.parametrize("case", [case for case in CASES if case.name.endswith("penetrating")], ids=lambda c: c.name)
def test_missing_last_contact(case):
    with pytest.raises(AssertionError, match="contact count"):
        check_rebuild(replace(case, contacts=case.contacts[:-1]))
