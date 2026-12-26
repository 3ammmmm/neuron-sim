"""Replay one named sphere pair from the elliptic row writer's frozen inputs."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.contact_rows.constraint_contact_elliptic.static import BINDING, STAGES
from neuron_sim.constraint.contact_rows.constraint_contact_elliptic import reference as elliptic


@pytest.fixture(scope="module", params=[3, 4, 6], ids=lambda dim: f"condim{dim}")
def packet(request, tmp_path_factory):
    dim = request.param
    mjm = mujoco.MjModel.from_xml_string(f"""<mujoco>
      <option cone="elliptic" jacobian="dense"/>
      <default><geom contype="0" conaffinity="0" size=".25"/></default>
      <worldbody>
        <body pos="2 0 0"><joint type="slide" range="-1 1"/><geom/></body>
        <body name="left" quat="1 1 0 0"><freejoint/><geom name="a"/></body>
        <body name="right" pos=".32 .24 .12" quat="1 0 1 0"><freejoint/><geom name="b"/></body>
      </worldbody>
      <contact><pair geom1="a" geom2="b" condim="{dim}"/></contact>
    </mujoco>""")
    source = [mujoco.MjData(mjm)]
    model = loader.put_model(mjm)
    entry = testing.staged(mjm, source, *STAGES)
    assert entry[0].nefc == 0
    data = loader.put_data(mjm, entry, model, dtype=np.float64)

    reference, = testing.staged(mjm, source, "mj_fwdPosition")
    assert reference.ncon == 1
    contact = reference.contact[0]
    assert contact.dim == dim and contact.dist < contact.includemargin
    assert set(contact.geom) == {mjm.geom(name).id for name in ("a", "b")}
    assert set(mjm.geom_bodyid[contact.geom]) == {mjm.body(name).id for name in ("left", "right")}
    start = contact.efc_address
    assert 0 <= start and start + dim <= reference.nefc
    c_rows = slice(start, start + dim)
    np.testing.assert_array_equal(reference.efc_id[c_rows], 0)
    np.testing.assert_array_equal(reference.efc_type[c_rows], mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC)
    jacobian = reference.efc_J.reshape(reference.nefc, mjm.nv)[c_rows]
    assert np.linalg.matrix_rank(jacobian) == dim

    folder = tmp_path_factory.mktemp(f"elliptic{dim}")
    binary = np.empty(mujoco.mj_sizeModel(mjm), np.uint8)
    mujoco.mj_saveModel(mjm, buffer=binary)
    np.savez(folder / "entry.npz", mjb=binary, **{name: getattr(data, name) for name in BINDING.reads})
    np.savez(folder / "reference.npz", geom=contact.geom, efc_J=jacobian)
    return folder


@pytest.fixture(params=[np.float32, np.float64])
def replay(packet, request):
    dtype = request.param
    with np.load(packet / "entry.npz", allow_pickle=False) as entry:
        mjm = mujoco.MjModel.from_binary_path("pair.mjb", {"pair.mjb": entry["mjb"].tobytes()})
        model = loader.put_model(mjm).cast(dtype)
        data = loader.make_data(model, 1, dtype)
        data = data.replace(**{name: entry[name].astype(getattr(data, name).dtype) for name in BINDING.reads})
    with np.load(packet / "reference.npz", allow_pickle=False) as ref:
        slot, = np.flatnonzero((data.contact_cand[0] >= 0) & (data.contact_geom[0] == ref["geom"]).all(axis=1))
        jacobian = ref["efc_J"]
    layout = make_constraint_layout(model)
    rows = layout.contact_efc_address[slot] + np.arange(len(jacobian))
    assert 0 <= rows[0] and rows[-1] < layout.nefc_max
    np.testing.assert_array_equal(layout.efc_id[rows], slot)
    np.testing.assert_array_equal(layout.efc_type[rows], mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC)
    data.efc_J[:, rows] = np.nan
    result = elliptic.run(model, data)
    np.testing.assert_array_equal(np.flatnonzero(result.efc_active[0]), rows)
    assert result.efc_J.dtype == dtype
    angular = np.concatenate([mjm.body(name).dofadr.item() + np.arange(3, 6) for name in ("left", "right")])
    return result.efc_J[0, rows], jacobian, angular


def check_rows(actual, reference):
    testing.assert_fields({"efc_J": actual}, {"efc_J": reference}, BINDING.segment, dtype=actual.dtype)


def test_ordered_rows(replay):
    actual, reference, _ = replay
    check_rows(actual, reference)


def test_rejects_swapped_tangents(replay):
    actual, reference, _ = replay
    changed = actual.copy()
    changed[[1, 2]] = actual[[2, 1]]
    with pytest.raises(AssertionError, match="efc_J:"):
        check_rows(changed, reference)


def test_rejects_erased_rotation_columns(replay):
    actual, reference, angular = replay
    changed = actual.copy()
    friction_rows = slice(3, None) if len(reference) > 3 else slice(1, 3)
    changed[friction_rows, angular] = 0
    with pytest.raises(AssertionError, match="efc_J:"):
        check_rows(changed, reference)
