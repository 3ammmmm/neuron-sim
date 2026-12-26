"""Replay the tendon equality from archived entry buffers, not solved rows."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.constraint.core.constraint_equality_tendon.static import BINDING, STAGES, tables
from neuron_sim.constraint.core.constraint_equality_tendon import reference as numpy_ref

MODEL = "constraints"
ROWS = ("efc_J", "efc_pos", "efc_pos_imp", "efc_active", "efc_margin", "efc_frictionloss",
        "efc_invweight", "efc_solref", "efc_solimp")


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    mjm = testing.model(MODEL)
    model = loader.put_model(mjm).cast(np.float32)
    rows, ids, first, _, paired, *_ = tables(model)
    assert paired[0]
    states = testing.states(mjm, 3, seed=50)
    states[0].eq_active[ids[0]] = False
    staged = loader.put_data(mjm, testing.staged(mjm, states, *STAGES), model, np.float32)
    order = np.arange(129) % len(states)
    order[0] = 1
    entry = {name: getattr(staged, name)[order] for name in BINDING.reads}
    for index, name in enumerate(ROWS, start=1):
        field = entry[name]
        fill = order % 2 if field.dtype == bool else index + order
        field[:] = fill.reshape((-1,) + (1,) * (field.ndim - 1))
    entry["efc_active"][:, rows] = False
    data = loader.make_data(model, len(order), np.float32).replace(**entry)
    reference = numpy_ref.run(model, data)
    assert reference.efc_active[0, rows.start] and not reference.efc_active[3, rows.start]
    assert reference.efc_active[127:, rows.start].all()
    assert data.ten_length[127, first[0]] != data.ten_length[128, first[0]]
    assert reference.efc_pos[127, rows.start] != reference.efc_pos[128, rows.start]

    mjb = np.empty(mujoco.mj_sizeModel(mjm), dtype=np.uint8)
    mujoco.mj_saveModel(mjm, buffer=mjb)
    path = tmp_path_factory.mktemp("tendon_equality") / "packet.npz"
    np.savez(path, mjb=mjb, **entry, **{f"expected_{name}": getattr(reference, name) for name in ROWS})
    return path


def restore(archive, nenv):
    mjm = mujoco.MjModel.from_binary_path("replay.mjb", assets={"replay.mjb": archive["mjb"].tobytes()})
    model = loader.put_model(mjm).cast(np.float32)
    fields = {name: archive[name][:nenv] for name in BINDING.reads}
    return model, loader.make_data(model, nenv, np.float32).replace(**fields)


def compiled(kernel, data, folder):
    from tests.support import compiled

    compiler = compiled.fresh()
    chunks = {name: [] for name in ROWS}
    for batch, args in enumerate(kernel.batches(data)):
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder / str(batch)),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, tile in zip(kernel.output_names, outputs, strict=True):
            chunks[name].append(tile.reshape(128, *getattr(data, name).shape[1:]))
    return {name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()}


def check(actual, expected):
    from tests.support import kernel_contract_checks as _testing

    assert actual.keys() == expected.keys() == set(ROWS) == set(BINDING.writes)
    _testing.assert_kernel_fields(BINDING.segment, MODEL, actual, expected)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize("backend,nenv", [("nki", 1), ("nki", 7), ("nki", 129), ("compiled", 129)])
def test_replay(packet, backend, nenv, tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.core.constraint_equality_tendon import kernel as tendon

    with np.load(packet, allow_pickle=False) as archive:
        model, data = restore(archive, nenv)
        kernel = tendon.build(model, G=1)
        if backend == "compiled":
            actual = compiled(kernel, data, tmp_path)
        else:
            with _testing.simulator_only():
                output = kernel.simulate(data)
            actual = {name: getattr(output, name) for name in ROWS}
        check(actual, {name: archive[f"expected_{name}"][:nenv] for name in ROWS})


@pytest.mark.simulator
@pytest.mark.parametrize("fault,field", [("omit_row", "efc_J"), ("neighbor", "efc_pos"), ("neighbor", "efc_pos_imp")])
def test_reject_corruption(packet, fault, field):
    with np.load(packet, allow_pickle=False) as archive:
        model, data = restore(archive, 129)
        row = tables(model)[0].start
        expected = {name: archive[f"expected_{name}"] for name in ROWS}
        wrong = expected.copy()
        for name in ROWS if fault == "omit_row" else (field,):
            wrong[name] = expected[name].copy()
            source = getattr(data, name)[128, row] if fault == "omit_row" else expected[name][127, row]
            wrong[name][128, row] = source
        with pytest.raises(AssertionError, match=rf"^{field}: .* > "):
            check(wrong, expected)
