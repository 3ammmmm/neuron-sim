"""Replay the constraints model's paired joint row from a self-contained packet."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.core.constraint_equality_joint import reference as numpy_ref

BINDING = numpy_ref.BINDING
FIELDS = ("efc_J", "efc_pos", "efc_margin", "efc_frictionloss", "efc_active",
          "efc_pos_imp", "efc_invweight", "efc_solref", "efc_solimp")


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    path = tmp_path_factory.mktemp("joint_equality") / "constraints.npz"
    mjm = testing.model("constraints")
    model = loader.put_model(mjm).cast(np.float32)
    layout = make_constraint_layout(model)
    rows = next(family.rows for family in layout.families if family.name == "equality_joint")
    row, = range(rows.start, rows.stop)
    eq_id = layout.efc_id[row]
    joints = [mjm.eq_obj1id[eq_id], mjm.eq_obj2id[eq_id]]
    assert min(joints) >= 0
    addresses = mjm.jnt_qposadr[joints]
    data = loader.make_data(model, 4, np.float32)
    data.qpos[:] = mjm.qpos0
    data.qpos[:, addresses] += [[-.25, 0], [1.25, 0], [.25, 1], [.25, 1]]
    data.eq_active[:] = mjm.eq_active0
    data.eq_active[:, eq_id] = [True, True, True, False]

    output = numpy_ref.run(model, data)
    assert set(BINDING.writes) == set(FIELDS)
    np.testing.assert_array_equal(output.efc_active[:, row], data.eq_active[:, eq_id])
    expected_columns = np.sort(mjm.jnt_dofadr[joints])
    for jac in output.efc_J[:3, row]:
        np.testing.assert_array_equal(np.flatnonzero(jac), expected_columns)
    np.testing.assert_array_equal(output.efc_pos[:2, row], [-.75, .75])
    assert output.efc_pos[2, row] != 0
    assert output.efc_J[2, row, mjm.jnt_dofadr[joints[1]]] != output.efc_J[0, row, mjm.jnt_dofadr[joints[1]]]

    mjb = np.empty(mujoco.mj_sizeModel(mjm), dtype=np.uint8)
    mujoco.mj_saveModel(mjm, buffer=mjb)
    np.savez(path, mjb=mjb, **{name: getattr(data, name) for name in BINDING.reads},
             **{name: getattr(output, name) for name in FIELDS})
    return path


def restore(path, nenv):
    with np.load(path, allow_pickle=False) as archive:
        mjm = mujoco.MjModel.from_binary_path("constraints.mjb", assets={"constraints.mjb": archive["mjb"].tobytes()})
        model = loader.put_model(mjm).cast(np.float32)
        order = np.arange(nenv) % len(archive["qpos"])
        data = loader.make_data(model, nenv, np.float32).replace(
            **{name: archive[name][order] for name in BINDING.reads})
        return model, data, {name: archive[name][order] for name in FIELDS}


def compiled(kernel, data, folder):
    from tests.support import compiled

    compiler = compiled.fresh()
    actual = {name: getattr(data, name).copy() for name in FIELDS}
    size = 128 * kernel.G
    for batch, args in enumerate(kernel.batches(data)):
        neff, outputs = compiler.compile_trn2(kernel.function, *args, simulate_compiled=True,
                                              artifacts_dir=str(folder / f"batch{batch}"))
        assert Path(neff).stat().st_size > 0
        for name, tile in zip(kernel.writes, outputs, strict=True):
            target = actual[name][batch * size:(batch + 1) * size, kernel.rows]
            values = tile.reshape(size, *target.shape[1:])[:len(target)]
            if name == "efc_active":
                assert np.isin(values, [0, 1]).all()
            else:
                assert values.dtype == target.dtype
            target[:] = values
    return actual


def check(actual, expected):
    from tests.support import kernel_contract_checks as _testing

    _testing.assert_kernel_fields(BINDING.segment, "constraints", actual, expected)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize("backend", ["nki", "compiled"])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_replay(packet, nenv, backend, tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.core.constraint_equality_joint import kernel as constraint_equality_joint

    model, data, expected = restore(packet, nenv)
    kernel = constraint_equality_joint.build(model, G=1)
    if backend == "compiled":
        actual = compiled(kernel, data, tmp_path)
    else:
        with _testing.simulator_only():
            result = kernel.simulate(data)
        actual = {name: getattr(result, name) for name in FIELDS}
    check(actual, expected)


@pytest.mark.simulator
@pytest.mark.parametrize("field", ["efc_J", "efc_pos", "efc_pos_imp"])
def test_reject_corruption(packet, field):
    _, _, expected = restore(packet, 4)
    row, = np.flatnonzero(expected["efc_active"][0])
    changed = expected[field].copy()
    if field == "efc_J":
        jac = changed[0, row]
        source = np.flatnonzero(jac)[-1]
        destination = np.flatnonzero(jac == 0)[0]
        jac[destination], jac[source] = jac[source], 0
    else:
        assert changed[0, row] != changed[1, row]
        changed[[0, 1], row] = changed[[1, 0], row]
    with pytest.raises(AssertionError, match=rf"^{field}: .+ > .+$"):
        check({**expected, field: changed}, expected)
