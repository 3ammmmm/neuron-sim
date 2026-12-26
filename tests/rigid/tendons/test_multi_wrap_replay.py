"""Replay one two-cylinder tendon with and without its second contact."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import compiled
from neuron_sim.rigid.tendons.tendon.static import BINDING, KERNEL_WRITES, MECHANICS_WRITES, STAGES
from neuron_sim.rigid.tendons.tendon import reference as numpy_ref
from tests.rigid.tendons.test_tendon import _SLIDE


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    from tests.support import kernel_contract_checks as _testing

    source = mujoco.MjModel.from_xml_string(_SLIDE)
    first, second = (source.geom(name).id for name in ("c1", "c2"))
    states = []
    for offset, contacts in [(0., [first, first, second, second]), (-.5, [first, first])]:
        state = mujoco.MjData(source)
        state.qpos[0] = offset
        for stage in STAGES:
            getattr(mujoco, stage)(source, state)
        mujoco.mj_tendon(source, state)
        start, count = state.ten_wrapadr[0], state.ten_wrapnum[0]
        np.testing.assert_array_equal(state.wrap_obj.ravel()[start:start + count], [-1, *contacts, -1])
        states.append(state)

    model = loader.put_model(source).cast(np.float32)
    order = np.arange(129) % 2
    order[-1] = 1
    data = loader.put_data(source, [states[index] for index in order], model, np.float32)
    reference = numpy_ref.run(model, data)
    for name in MECHANICS_WRITES:
        field = getattr(reference, name)
        with pytest.raises(AssertionError, match=f"^{name}:"):
            _testing.assert_kernel_fields(BINDING.segment, "*", {name: field[:1]}, {name: field[1:2]})

    binary = np.empty(mujoco.mj_sizeModel(source), np.uint8)
    mujoco.mj_saveModel(source, buffer=binary)
    fields = {"model_mjb": binary, **{name: getattr(data, name) for name in BINDING.reads},
              **{name: getattr(reference, name) for name in KERNEL_WRITES}}
    path = tmp_path_factory.mktemp("multi_wrap") / "slide.npz"
    np.savez(path, **fields)
    with np.load(path, allow_pickle=False) as archive:
        restored = dict(archive)
    assert restored.keys() == fields.keys()
    for name, original in fields.items():
        loaded = restored[name]
        assert (loaded.dtype, loaded.shape) == (original.dtype, original.shape), name
        assert loaded.tobytes() == original.tobytes(), name
    return restored


def replay(packet, nenv, backend, directory):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.tendons.tendon import kernel as tendon

    filename = "slide.mjb"
    source = mujoco.MjModel.from_binary_path(filename, {filename: packet["model_mjb"].tobytes()})
    model = loader.put_model(source).cast(np.float32)
    data = loader.make_data(model, nenv, np.float32).replace(**{name: packet[name][:nenv] for name in BINDING.reads})
    kernel = tendon.build(model, G=1)
    if backend == "nki":
        with _testing.simulator_only():
            result = kernel.simulate(data)
        return {name: getattr(result, name) for name in KERNEL_WRITES}

    compiler = compiled.fresh()
    chunks = {name: [] for name in KERNEL_WRITES}
    for batch, inputs in enumerate(kernel.batches(data)):
        neff, outputs = compiler.compile_trn2(kernel.function, *inputs, artifacts_dir=str(directory / str(batch)),
                                              simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        valid = min(128, nenv - batch * 128)
        for name, tile in zip(kernel.output_names, outputs, strict=True):
            assert tile.shape == (128, 1, *packet[name].shape[1:]), name
            chunks[name].append(tile[:valid, 0])
    return {name: np.concatenate(parts) for name, parts in chunks.items()}


def check(actual, packet, nenv):
    from tests.support import kernel_contract_checks as _testing

    expected = {name: packet[name][:nenv] for name in KERNEL_WRITES}
    assert actual.keys() == expected.keys()
    _testing.assert_kernel_fields(BINDING.segment, "*", actual, expected)


@pytest.mark.parametrize("backend", [pytest.param("nki", marks=pytest.mark.simulator),
                                     pytest.param("compiled", marks=pytest.mark.compiled)])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_frozen_chain(packet, nenv, backend, tmp_path):
    check(replay(packet, nenv, backend, tmp_path), packet, nenv)


@pytest.mark.simulator
def test_reject_first_path_reuse(packet, tmp_path):
    actual = replay(packet, 7, "nki", tmp_path)
    check(actual, packet, 7)
    wrong = {name: field.copy() for name, field in actual.items()}
    for field in wrong.values():
        field[1] = field[0]
    with pytest.raises(AssertionError, match="^ten_(length|J):"):
        check(wrong, packet, 7)
