"""Replay isolated anchor and orientation errors of the same body-to-world weld."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.core.constraint_equality_weld.static import BINDING, STAGES
from neuron_sim.constraint.core.constraint_equality_weld import reference as numpy_ref

FIELDS = ("efc_J", "efc_pos", "efc_margin", "efc_frictionloss", "efc_active", "efc_pos_imp",
          "efc_invweight", "efc_solref", "efc_solimp")


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body name="moving">
      <freejoint/><geom size=".1"/></body></worldbody><equality>
      <connect body1="moving" anchor="0 0 0"/><weld body1="moving" torquescale="2"/>
      </equality></mujoco>''')
    model = loader.put_model(mjm).cast(np.float32)
    family, = (item for item in make_constraint_layout(model).families if item.name == "equality_weld")
    rows = np.arange(family.rows.start, family.rows.stop)
    states = [mujoco.MjData(mjm) for _ in range(3)]
    states[1].qpos[:3] = [.25, -.5, .125]
    states[2].qpos[3:] = [.5, .5, .5, .5]
    data = loader.put_data(mjm, testing.staged(mjm, states, *STAGES), model, np.float32)
    assert set(BINDING.writes) == set(FIELDS)
    for index, name in enumerate(FIELDS, start=1):
        field = getattr(data, name)
        field[:] = False if name == "efc_active" else index
    expected = numpy_ref.run(model, data)
    np.testing.assert_array_equal(expected.efc_active[:, rows], True)
    np.testing.assert_array_equal(expected.efc_pos[:, rows], [[0, 0, 0, 0, 0, 0],
                                                              [.25, -.5, .125, 0, 0, 0],
                                                              [0, 0, 0, 1, 1, 1]])
    mjb = np.empty(mujoco.mj_sizeModel(mjm), dtype=np.uint8)
    mujoco.mj_saveModel(mjm, buffer=mjb)
    path = tmp_path_factory.mktemp("weld") / "replay.npz"
    np.savez(path, mjb=mjb, rows=rows, **{name: getattr(data, name) for name in BINDING.reads},
             **{f"expected_{name}": getattr(expected, name) for name in FIELDS})
    return path


def compiled(kernel, data, folder):
    from tests.support import compiled

    compiler = compiled.fresh()
    actual = {name: getattr(data, name).copy() for name in FIELDS}
    width = 128 * kernel.G
    for batch, args in enumerate(kernel.batches(data)):
        neff, outputs = compiler.compile_trn2(kernel.function, *args, simulate_compiled=True,
                                              artifacts_dir=str(folder / str(batch)))
        assert Path(neff).stat().st_size > 0
        for name, tile in zip(kernel.output_names, outputs, strict=True):
            dst = actual[name][batch * width:(batch + 1) * width, kernel.start:kernel.start + kernel.count]
            values = tile.reshape(width, *dst.shape[1:])[:len(dst)]
            if name == "efc_active":
                assert np.isin(values, [0, 1]).all()
            else:
                assert values.dtype == dst.dtype
            dst[:] = values
    return actual


def check(actual, expected):
    from tests.support import kernel_contract_checks as _testing

    assert actual.keys() == expected.keys() == set(FIELDS)
    _testing.assert_kernel_fields(BINDING.segment, "weld_rows_replay", actual, expected)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize("backend,nenv", [("nki", 1), ("nki", 7), ("nki", 129), ("compiled", 129)])
def test_replay(packet, backend, nenv, tmp_path):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.core.constraint_equality_weld import kernel as constraint_equality_weld

    with np.load(packet, allow_pickle=False) as archive:
        mjm = mujoco.MjModel.from_binary_path("weld.mjb", assets={"weld.mjb": archive["mjb"].tobytes()})
        model = loader.put_model(mjm).cast(np.float32)
        order = np.arange(nenv) % 3
        inputs = {name: archive[name][order] for name in BINDING.reads}
        data = loader.make_data(model, nenv, np.float32).replace(**inputs)
        kernel = constraint_equality_weld.build(model, G=1)
        assert set(kernel.output_names) == set(FIELDS)
        if backend == "compiled":
            actual = compiled(kernel, data, tmp_path)
        else:
            with _testing.simulator_only():
                output = kernel.simulate(data)
            actual = {name: getattr(output, name) for name in FIELDS}
        check(actual, {name: archive[f"expected_{name}"][order] for name in FIELDS})


@pytest.mark.simulator
@pytest.mark.parametrize("case,half", [(1, slice(0, 3)), (2, slice(3, 6))])
def test_reject_base_rows(packet, case, half):
    with np.load(packet, allow_pickle=False) as archive:
        expected = {name: archive[f"expected_{name}"] for name in FIELDS}
        rows = archive["rows"][half]
        wrong = {name: values.copy() for name, values in expected.items()}
        for name in FIELDS:
            wrong[name][case, rows] = expected[name][0, rows]
        with pytest.raises(AssertionError, match=r"^efc_(J|pos): .* > "):
            check(wrong, expected)
