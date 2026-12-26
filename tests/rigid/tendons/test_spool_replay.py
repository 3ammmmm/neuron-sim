"""Replay opposite windings with the same drum and load poses."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.tendons.tendon.static import BINDING, KERNEL_WRITES, MECHANICS_WRITES, STAGES
from neuron_sim.rigid.tendons.tendon import reference as numpy_ref
from tests.rigid.tendons.test_tendon import _SPOOL_XML
from tests.support import compiled


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    mjm = mujoco.MjModel.from_xml_string(_SPOOL_XML)
    states = [mujoco.MjData(mjm), mujoco.MjData(mjm)]
    for state, angle in zip(states, (2 * np.pi, -2 * np.pi), strict=True):
        state.qpos[0] = angle
    model = loader.put_model(mjm).cast(np.float32)
    staged = testing.staged(mjm, states, *STAGES)
    data = loader.put_data(mjm, staged, model, np.float32)
    reference = numpy_ref.run(model, data)
    expected = {name: getattr(reference, name) for name in KERNEL_WRITES}
    control = loader.put_data(mjm, testing.staged(mjm, staged, "mj_tendon"), model, np.float64)
    testing.assert_fields(expected, {name: getattr(control, name) for name in MECHANICS_WRITES},
                          BINDING.segment, dtype=np.float32)

    binary = np.empty(mujoco.mj_sizeModel(mjm), dtype=np.uint8)
    mujoco.mj_saveModel(mjm, buffer=binary)
    fields = {"model_mjb": binary, **{name: getattr(data, name) for name in BINDING.reads}, **expected}
    path = tmp_path_factory.mktemp("spool") / "drum.npz"
    np.savez(path, **fields)
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == set(fields)
        for name, value in fields.items():
            restored = archive[name]
            assert (restored.shape, restored.dtype) == (value.shape, value.dtype), name
            assert restored.tobytes() == value.tobytes(), name
    return path


def replay(path, nenv, backend, folder):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.tendons.tendon import kernel as tendon

    with np.load(path, allow_pickle=False) as archive:
        mjm = mujoco.MjModel.from_binary_path("drum.mjb", {"drum.mjb": archive["model_mjb"].tobytes()})
        model = loader.put_model(mjm).cast(np.float32)
        rows = np.arange(nenv) % 2
        inputs = {name: archive[name][rows] for name in BINDING.reads}
        expected = {name: archive[name][rows] for name in KERNEL_WRITES}
    data = loader.make_data(model, nenv, np.float32).replace(**inputs)
    kernel = tendon.build(model, G=1)
    if backend == "compiled":
        compile_trn2 = compiled.namespace()["compile_trn2"]
        (batch,) = kernel.batches(data)
        neff, outputs = compile_trn2(kernel.function, *batch, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        actual = {name: tile[:, 0][:nenv] for name, tile in zip(kernel.output_names, outputs, strict=True)}
    else:
        with _testing.simulator_only():
            result = kernel.simulate(data)
        actual = {name: getattr(result, name) for name in KERNEL_WRITES}
    _testing.assert_kernel_fields(BINDING.segment, "*", actual, expected)
    return actual, expected, mjm.tendon("rope0").id


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 129])
def test_nki_batch_sizes(packet, nenv, tmp_path):
    replay(packet, nenv, "nki", tmp_path)


@pytest.fixture(scope="module", params=["nki", pytest.param("compiled", marks=pytest.mark.compiled)])
def checked_replay(packet, request, tmp_path_factory):
    return replay(packet, 7, request.param, tmp_path_factory.mktemp(request.param))


@pytest.mark.simulator
@pytest.mark.parametrize("field", MECHANICS_WRITES)
def test_reject_other_winding(checked_replay, field):
    from tests.support import kernel_contract_checks as _testing

    actual, expected, rope = checked_replay
    wrong = actual[field].copy()
    wrong[0, rope] = actual[field][1, rope]
    with pytest.raises(AssertionError, match=rf"^{field}: "):
        _testing.assert_kernel_fields(BINDING.segment, "*", {**actual, field: wrong}, expected)
