"""Replay the same frozen fixed tendon in NKI and trn2 compiler simulation."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import compiled as compiled_support
from tests.support import fixtures as testing
from neuron_sim.rigid.tendons.tendon.static import BINDING, KERNEL_WRITES, STAGES
from neuron_sim.rigid.tendons.tendon import reference as numpy_ref


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    mjm = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody><body>
          <joint name="slide" type="slide" axis="1 0 0"/><joint name="hinge"/>
          <geom type="sphere" size="0.1"/><site pos="0.2 0 0"/>
        </body></worldbody><tendon><fixed>
          <joint joint="slide" coef="2"/><joint joint="hinge" coef="-0.5"/>
        </fixed></tendon></mujoco>""")
    model = loader.put_model(mjm).cast(np.float32)
    sources = []
    for index in range(129):
        source = mujoco.MjData(mjm)
        source.qpos[:] = (index / 128, 0.5 if index % 2 else -0.25)
        sources.append(source)
    data = loader.put_data(mjm, testing.staged(mjm, sources, *STAGES), model, np.float32)
    reference = numpy_ref.run(model, data)
    np.testing.assert_array_equal(reference.ten_length[:, 0], 2 * data.qpos[:, 0] - 0.5 * data.qpos[:, 1])
    np.testing.assert_array_equal(reference.ten_J[:, 0, :], np.broadcast_to([2, -0.5], (129, 2)))

    binary = np.empty(mujoco.mj_sizeModel(mjm), dtype=np.uint8)
    mujoco.mj_saveModel(mjm, buffer=binary)
    fields = {"model_mjb": binary, **{name: getattr(data, name) for name in BINDING.reads},
              **{name: getattr(reference, name) for name in KERNEL_WRITES}}
    path = tmp_path_factory.mktemp("fixed_tendon") / "packet.npz"
    np.savez(path, **fields)
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == fields.keys()
        for name, original in fields.items():
            loaded = archive[name]
            assert (loaded.shape, loaded.dtype) == (original.shape, original.dtype), name
            assert loaded.tobytes() == original.tobytes(), name
    return path


def compiled(kernel, data, folder):
    compiler = compiled_support.fresh()
    chunks = {name: [] for name in KERNEL_WRITES}
    for index, args in enumerate(kernel.batches(data)):
        neff, tiles = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder / f"batch{index}"),
                                            simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, tile in zip(kernel.output_names, tiles, strict=True):
            assert tile.shape == (128, kernel.G, *getattr(data, name).shape[1:]), name
            chunks[name].append(tile.reshape(-1, *tile.shape[2:]))
    return {name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()}


def replay(path, nenv, backend, folder):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.tendons.tendon import kernel as tendon

    with np.load(path, allow_pickle=False) as archive:
        mjm = mujoco.MjModel.from_binary_path("fixed.mjb", {"fixed.mjb": archive["model_mjb"].tobytes()})
        model = loader.put_model(mjm).cast(np.float32)
        inputs = {name: archive[name][:nenv] for name in BINDING.reads}
        data = loader.make_data(model, nenv, np.float32).replace(**inputs)
        expected = {name: archive[name][:nenv] for name in KERNEL_WRITES}
    kernel = tendon.build(model, G=1)
    if backend == "nki":
        with _testing.simulator_only():
            output = kernel.simulate(data)
        actual = {name: getattr(output, name) for name in KERNEL_WRITES}
    else:
        actual = compiled(kernel, data, folder)
    check(actual, expected)
    return actual, expected


def check(actual, expected):
    testing.assert_fields(actual, expected, BINDING.segment, dtype=np.float32)


@pytest.mark.parametrize("backend", [pytest.param("nki", marks=pytest.mark.simulator),
                                     pytest.param("compiled", marks=pytest.mark.compiled)])
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_frozen_replay(packet, nenv, backend, tmp_path):
    replay(packet, nenv, backend, tmp_path)


@pytest.mark.simulator
@pytest.mark.parametrize("field", ["ten_length", "ten_J"])
def test_reject_corruption(packet, field, tmp_path):
    actual, expected = replay(packet, 129, "nki", tmp_path)
    wrong = actual[field].copy()
    if field == "ten_length":
        wrong[128] = wrong[127]
    else:
        wrong[:, 0, 1] = 0
    with pytest.raises(AssertionError, match=rf"^{field}: "):
        check({**actual, field: wrong}, expected)
