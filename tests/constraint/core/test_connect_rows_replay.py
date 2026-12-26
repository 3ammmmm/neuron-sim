"""Replay both connect triples of the constraints model from frozen entry states."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.core.constraint_equality_connect.static import BINDING, STAGES
from neuron_sim.constraint.core.constraint_equality_connect import reference as numpy_ref
from tests.support import compiled as compiled_support

FIELDS = ("efc_J", "efc_pos", "efc_margin", "efc_frictionloss", "efc_active",
          "efc_pos_imp", "efc_invweight", "efc_solref", "efc_solimp")


def row_identity(model):
    layout = make_constraint_layout(model)
    family = next(item for item in layout.families if item.name == "equality_connect")
    rows = np.arange(family.rows.start, family.rows.stop).reshape(-1, 3)
    return rows, layout.efc_id[rows]


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    mjm = testing.model("constraints")
    model = loader.put_model(mjm).cast(np.float32)
    rows, ids = row_identity(model)
    site_id, body_id = (mjm.equality(name).id for name in ("c_site", "connect"))
    np.testing.assert_array_equal(ids, [[site_id] * 3, [body_id] * 3])
    states = [mujoco.MjData(mjm) for _ in range(4)]
    joint = mjm.body_jntadr[mjm.site_bodyid[mjm.eq_obj2id[site_id]]]
    address = mjm.jnt_qposadr[joint]
    for state, scale in zip(states, (0., 1., 1., -2.), strict=True):
        state.qpos[address:address + 3] += scale * np.array([.25, -.5, .75])
        ball = mjm.joint("joint1").dofadr.item()
        state.qvel[ball + 1] = scale * .5
        mujoco.mj_integratePos(mjm, state.qpos, state.qvel, 1.)
    states[2].eq_active[body_id] = False
    data = loader.put_data(mjm, testing.staged(mjm, states, *STAGES), model, np.float32)
    assert BINDING.writes == FIELDS
    for index, name in enumerate(FIELDS, 1):
        getattr(data, name).fill(False if name == "efc_active" else -index)
    ref = numpy_ref.run(model, data)
    mj_ref = loader.put_data(mjm, testing.staged(mjm, states, "mj_forward"), model, np.float32)
    native = ("efc_J", "efc_pos", "efc_margin", "efc_frictionloss", "efc_active")
    testing.assert_fields({name: getattr(ref, name)[:, rows] for name in native},
                          {name: getattr(mj_ref, name)[:, rows] for name in native},
                          BINDING.segment, "constraints", np.float32)
    np.testing.assert_array_equal(ref.efc_active[:, rows], data.eq_active[:, ids])
    np.testing.assert_array_equal(ref.efc_pos[0, rows], 0)
    np.testing.assert_array_equal(ref.efc_pos[1, rows[0]], [-.25, .5, -.75])
    assert np.any(ref.efc_pos[1, rows[1]])
    assert np.all(np.any(ref.efc_J[1, rows] != 0, axis=-1))
    order = np.arange(129) % 3
    order[-1] = 3
    assert not np.array_equal(ref.efc_pos[order[-2]], ref.efc_pos[order[-1]])
    binary = np.empty(mujoco.mj_sizeModel(mjm), dtype=np.uint8)
    mujoco.mj_saveModel(mjm, buffer=binary)
    path = tmp_path_factory.mktemp("connect") / "constraints.npz"
    np.savez_compressed(path, mjb=binary, rows=rows, ids=ids, order=order,
                        **{name: getattr(data, name) for name in (*BINDING.reads, *FIELDS)},
                        **{f"out_{name}": getattr(ref, name) for name in FIELDS})
    return path


def restore(path, nenv):
    with np.load(path, allow_pickle=False) as archive:
        mjm = mujoco.MjModel.from_binary_path("model.mjb", {"model.mjb": archive["mjb"].tobytes()})
        model = loader.put_model(mjm).cast(np.float32)
        rows, ids = row_identity(model)
        np.testing.assert_array_equal(rows, archive["rows"])
        np.testing.assert_array_equal(ids, archive["ids"])
        order = archive["order"][:nenv]
        inputs = {name: archive[name][order] for name in (*BINDING.reads, *FIELDS)}
        expected = {name: archive[f"out_{name}"][order] for name in FIELDS}
    return model, loader.make_data(model, nenv, np.float32).replace(**inputs), expected, rows


def compiled(kernel, data, folder):
    compiler = compiled_support.fresh()
    actual = {name: getattr(data, name).copy() for name in FIELDS}
    for batch, args in enumerate(kernel.batches(data)):
        neff, tiles = compiler.compile_trn2(kernel.function, *args, simulate_compiled=True,
                                            artifacts_dir=str(folder / f"batch{batch}"))
        assert Path(neff).stat().st_size > 0
        for name, tile in zip(kernel.output_names, tiles, strict=True):
            target = actual[name][batch * 128:(batch + 1) * 128, kernel.rows]
            values = tile.reshape(128, *target.shape[1:])[:len(target)]
            if name == "efc_active":
                assert values.dtype == np.int32 and np.isin(values, (0, 1)).all()
            else:
                assert values.dtype == target.dtype
            target[:] = values
    return actual


def check(actual, expected):
    from tests.support import kernel_contract_checks as _testing

    _testing.assert_kernel_fields(BINDING.segment, "constraints", actual, expected)


def simulate(kernel, data):
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        result = kernel.simulate(data)
    return {name: getattr(result, name) for name in FIELDS}


@pytest.mark.parametrize("backend", [pytest.param("nki", marks=pytest.mark.simulator),
                                     pytest.param("compiled", marks=pytest.mark.compiled)])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_replay(packet, backend, nenv, tmp_path):
    from neuron_sim.constraint.core.constraint_equality_connect import kernel as constraint_equality_connect

    model, data, expected, rows = restore(packet, nenv)
    kernel = constraint_equality_connect.build(model, G=1)
    np.testing.assert_array_equal(np.arange(expected["efc_pos"].shape[1])[kernel.rows], rows.ravel())
    assert kernel.output_names == FIELDS
    if backend == "compiled":
        actual = compiled(kernel, data, tmp_path)
    else:
        actual = simulate(kernel, data)
    check(actual, expected)


@pytest.mark.simulator
@pytest.mark.parametrize("field", ["efc_J", "efc_pos"])
def test_reject_tail_corruption(packet, field):
    from neuron_sim.constraint.core.constraint_equality_connect import kernel as constraint_equality_connect

    model, data, expected, rows = restore(packet, 129)
    actual = simulate(constraint_equality_connect.build(model, G=1), data)
    check(actual, expected)
    damaged = actual[field]
    row = rows[0, 0]
    if field == "efc_J":
        jac = damaged[128, row]
        source = np.flatnonzero(jac)[0]
        destination = np.flatnonzero(jac == 0)[0]
        jac[destination], jac[source] = jac[source], 0
    else:
        assert damaged[128, row] != damaged[127, row]
        damaged[128, row] = damaged[127, row]
    with pytest.raises(AssertionError, match=rf"^{field}: .+ > .+$"):
        check(actual, expected)
