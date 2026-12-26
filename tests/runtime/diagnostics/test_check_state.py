"""Per-environment bad-state checks, including MuJoCo C boundary references.

Replay saved diagnostics on either side of a G=1 batch boundary.

CPU-only check_state allocation and flag ownership across model switches.
"""

from dataclasses import fields, replace
from math import prod
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import flags, launcher, layout, loader
from neuron_sim.runtime.diagnostics.check_state import reference as numpy_ref
from neuron_sim.runtime.diagnostics.check_state import static as contract
from neuron_sim.runtime.diagnostics.check_state.static import BINDING
from neuron_sim.types import EnableBit
from tests.support import fixtures as testing

BAD = 1 << flags.bit("BAD_STATE")
INPUTS = (*BINDING.reads, "overflow_count")


def check(actual, expected_flags, old_counts):
    for name, expected in (("flags", expected_flags), ("overflow_count", old_counts)):
        np.testing.assert_array_equal(getattr(actual, name), expected, strict=True, err_msg=name)


@pytest.fixture(scope="module", params=[127, 128])
def packet(request, tmp_path_factory):
    row = request.param
    folder = tmp_path_factory.mktemp(f"check_state_bad_{row}")
    model = loader.put_model(testing.model("pendula")).cast(np.float32)
    data = loader.make_data(model, 129, np.float32)
    data.flags[:] = (1 << 30) | (np.arange(data.nenv) << 1)
    data.flags[0] |= BAD
    data.overflow_count[:] = 1 + np.arange(data.overflow_count.size).reshape(data.overflow_count.shape)
    data.qvel[:, -1] = -1e10
    data.qacc[:, 0] = 1e10
    if row == 127:
        data.qpos[row, -1] = np.nan
    else:
        data.qacc[row, 0] = np.inf
    fields = {name: getattr(data, name).copy() for name in INPUTS}
    expected = fields["flags"].copy()
    expected[row] |= BAD
    reference = numpy_ref.run(model, data)
    check(reference, expected, fields["overflow_count"])
    fields["reference_flags"] = reference.flags
    path = folder / "packet.npz"
    np.savez(path, **fields)
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == set(fields)
        for name, original in fields.items():
            restored = archive[name]
            assert (restored.shape, restored.dtype) == (original.shape, original.dtype), name
            assert restored.tobytes() == original.tobytes(), name
    return model, path, row


def compiled(kernel, data, folder):
    from tests.support import compiled as compiled_support

    compiler = compiled_support.fresh()
    chunks = []
    for index, args in enumerate(kernel.batches(data)):
        neff, tile = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder / f"batch{index}"),
                                           simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert tile.shape == (128, 1, 1, 1) and tile.dtype == np.int32
        chunks.append(tile.reshape(128))
    assert len(chunks) == 2
    return data.replace(flags=np.concatenate(chunks)[:data.nenv])


@pytest.mark.parametrize("backend", [pytest.param("nki", marks=pytest.mark.simulator),
                                     pytest.param("compiled", marks=pytest.mark.compiled)])
def test_replay(packet, backend):
    from neuron_sim.runtime.diagnostics.check_state import kernel as check_state
    from tests.support import kernel_contract_checks as _testing

    model, path, _ = packet
    kernel = check_state.build(model, G=1)
    assert kernel.reads == BINDING.reads == ("qpos", "qvel", "qacc", "flags")
    assert kernel.writes == BINDING.writes == ("flags",)
    with np.load(path, allow_pickle=False) as archive:
        fields = {name: archive[name] for name in INPUTS}
        data = loader.make_data(model, len(fields["flags"]), np.float32).replace(**fields)
        if backend == "nki":
            with _testing.simulator_only():
                actual = kernel.simulate(data)
        else:
            actual = compiled(kernel, data, path.parent)
        result = path.with_name(f"{backend}.npz")
        np.savez(result, flags=actual.flags, overflow_count=actual.overflow_count)
        with np.load(result, allow_pickle=False) as saved:
            check(data.replace(**saved), archive["reference_flags"], archive["overflow_count"])
        check(data, archive["flags"], archive["overflow_count"])


@pytest.mark.parametrize("fault", ["wrong_row", "clear_old_bit", "increment_count"])
def test_reject_corruption(packet, fault):
    model, path, row = packet
    with np.load(path, allow_pickle=False) as archive:
        wrong = loader.make_data(model, len(archive["flags"]), np.float32).replace(
            flags=archive["reference_flags"], overflow_count=archive["overflow_count"])
        if fault == "wrong_row":
            wrong.flags[row] &= ~BAD
            neighbor = 128 if row == 127 else 127
            wrong.flags[neighbor] |= BAD
        elif fault == "clear_old_bit":
            wrong.flags[row] &= ~(1 << 30)
        else:
            wrong.overflow_count[row, 0] += 1
        with pytest.raises(AssertionError, match="overflow_count" if fault == "increment_count" else "flags"):
            check(wrong, archive["reference_flags"], archive["overflow_count"])


@pytest.fixture(scope="module")
def compiler():
    from tests.support import compiled as compiled_support

    return compiled_support.fresh()


@pytest.fixture(scope="module", params=[1, 4])
def group(request):
    return request.param


@pytest.fixture(scope="module", params=["pendula", "humanoid"])
def sequence(request, group):
    from tests.rigid.core.test_motion_group_compile_models import _compile
    from neuron_sim.runtime.diagnostics.check_state import kernel as check_state

    first = request.param
    other = "humanoid" if first == "pendula" else "pendula"
    records = []
    for index, name in enumerate((first, other, first)):
        model, data = mixed(name, 7)
        data.flags[:] |= (model.nq << 12) | ((index + 1) << 20)
        with patch.object(check_state, "emit", wraps=check_state.emit) as emit:
            kernel = check_state.build(model, group)
        emit.assert_called_once()
        context, owner, _ = emit.call_args.args
        assert owner is model and context.G == kernel.G == group
        records.append((model, data, kernel, context, _compile(kernel)))
    assert len({id(record[2]) for record in records}) == 3
    assert len({record[4].neff for record in records}) == 3
    return records


def _check_capacity(kernel, context, allocated):
    from neuron_sim.runtime import conv as _conv

    assert 0 < allocated <= kernel.sbuf_peak <= _conv.CAPACITY, "compiled SB allocation"
    slots = sum(prod(shape[1:]) * np.dtype(dtype).itemsize
                for shape, dtype in zip(context.shapes, context.dtypes, strict=True))
    assert 0 < context.peak < slots == context.slot_bytes == kernel.sbuf_peak


@pytest.mark.compiled
def test_physical_slots_and_underdeclaration(sequence, group):
    from neuron_sim.runtime.diagnostics.check_state import kernel as check_state

    for model, data, kernel, context, artifact in sequence:
        assert (kernel.segment, kernel.reads, kernel.writes) == (BINDING.segment, BINDING.reads, BINDING.writes)
        assert (kernel.input_names or kernel.reads) == BINDING.reads
        assert (kernel.output_names or kernel.writes) == ("flags",)
        widths = (model.nq, model.nv, model.nv, 1)
        shapes = tuple((128, group, 1, width) for width in widths)
        assert kernel.shapes == shapes
        assert kernel.dtypes == (np.float32, np.float32, np.float32, np.int32)
        ports = []
        for name, shape in zip(BINDING.reads, shapes, strict=True):
            field = getattr(data, name)
            assert field.shape == ((data.nenv,) if name == "flags" else (data.nenv, shape[-1]))
            ports.append((name, shape, field.dtype.name))
        assert artifact.inputs == tuple(ports)
        assert artifact.outputs == ((shapes[-1], "int32"),)
        assert artifact.neff.stat().st_size == artifact.stats["neff_bytes"] > 0
        allocated = artifact.stats["sbuf_bytes_per_partition"]
        _check_capacity(kernel, context, allocated)
        assert check_state.sbuf_bytes(model, group) == kernel.sbuf_peak
        short = replace(kernel, sbuf_peak=allocated - 1)
        with pytest.raises(AssertionError, match="compiled SB allocation"):
            _check_capacity(short, context, allocated)


def _check_flags(actual, expected):
    np.testing.assert_array_equal(actual, expected, strict=True, err_msg="flags")


def _run_both(model, data, kernel, bad_rows, compiler, folder):
    from tests.support import kernel_contract_checks as _testing

    original = data.flags.copy()
    counts = data.overflow_count.copy()
    expected = original.copy()
    expected[bad_rows] |= BAD
    check(numpy_ref.run(model, data), expected, counts)
    padded, valid = layout.pad(data, kernel.G)
    batch = 128 * kernel.G
    batches = (data.nenv + batch - 1) // batch
    np.testing.assert_array_equal(valid, np.arange(batches * batch) < data.nenv, strict=True)
    padded.qpos[~valid] = np.nan
    padded.qvel[~valid] = -np.inf
    padded.qacc[~valid] = np.inf
    padded.flags[~valid] = -1
    with _testing.simulator_only():
        simulated = kernel.simulate(padded)
    _check_flags(simulated.flags[valid], expected)
    np.testing.assert_array_equal(simulated.overflow_count[valid], counts, strict=True)
    tiles = []
    for index, args in enumerate(kernel.batches(padded)):
        rows = slice(index * batch, (index + 1) * batch)
        for name, arg, shape in zip(BINDING.reads, args, kernel.shapes, strict=True):
            source = getattr(padded, name)[rows].reshape(shape)
            np.testing.assert_array_equal(arg, source, strict=True, err_msg=name)
        directory = folder / f"batch{index}"
        neff, tile = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(directory), simulate_compiled=True)
        assert Path(neff) == directory / "kernel.neff" and Path(neff).stat().st_size > 0
        assert tile.shape == (128, kernel.G, 1, 1) and tile.dtype == np.int32
        tiles.append(tile.reshape(batch))
    assert len(tiles) == batches
    _check_flags(np.concatenate(tiles)[valid], expected)
    check(data, original, counts)
    return expected


@pytest.mark.simulator
@pytest.mark.compiled
def test_model_capacity_mixed_flags(sequence, compiler, tmp_path):
    for index, (model, data, kernel, _, _) in enumerate(sequence):
        limit = np.float32(1e10)
        data.qvel[0, -1] = np.nextafter(limit, np.float32(0))
        _run_both(model, data, kernel, [1, 2, 6], compiler, tmp_path / str(index))


@pytest.mark.simulator
@pytest.mark.compiled
def test_isolated_tail_and_wrong_row(sequence, compiler, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    for index, (model, _, kernel, _, _) in enumerate(sequence):
        data = loader.make_data(model, 129, np.float32)
        data.flags[:] = (1 << 30) | ((index + 1) << 20) | (model.nq << 12) | (np.arange(data.nenv) << 1)
        data.flags[0] |= BAD
        data.overflow_count[:] = 1 + np.arange(data.overflow_count.size).reshape(data.overflow_count.shape)
        data.qvel[:, -1] = -1e10
        data.qacc[:, 0] = 1e10
        data.qacc[128, 0] = np.inf
        expected = _run_both(model, data, kernel, [128], compiler, tmp_path / str(index))
        moved = data.replace(qacc=data.qacc.copy(), flags=data.flags.copy())
        moved.qacc[[127, 128]] = moved.qacc[[128, 127]]
        with _testing.simulator_only():
            wrong = kernel.simulate(moved)
        check(wrong, numpy_ref.run(model, moved).flags, data.overflow_count)
        with pytest.raises(AssertionError, match="flags"):
            _check_flags(wrong.flags, expected)


SEGMENT = "check_state"


def mixed(name, nenv):
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture(SEGMENT, name, nenv, 42)
    data.flags[:] = (1 << 30) | (np.arange(nenv) << 1)
    limit = np.float32(1e10)
    outside = np.nextafter(limit, np.float32(np.inf))
    data.qpos[-1, -1] = np.nan
    if nenv >= 7:
        data.qvel[1, -1] = -np.inf
        data.qacc[2, 0] = -outside
        data.qacc[3, -1] = limit
        data.qpos[4, -1] = -limit
        data.flags[5] |= 1
        data.flags[1] |= 8
    return model, data


@pytest.mark.simulator
def test_binding_identity():
    from neuron_sim.runtime.diagnostics.check_state import kernel as check_state

    assert check_state.BINDING is numpy_ref.BINDING is contract.BINDING


@pytest.mark.simulator
@pytest.mark.parametrize("nenv,group", [(1, 1), (7, 4), (129, 1), (129, 4)])
def test_mixed_flags(nenv, group):
    from neuron_sim.runtime.diagnostics.check_state import kernel as check_state
    from tests.support import kernel_contract_checks as _testing

    model, data = mixed("pendula", nenv)
    expected = numpy_ref.run(model, data)
    original = data.flags.copy()
    with _testing.simulator_only():
        actual = check_state.build(model, group).simulate(data)
    np.testing.assert_array_equal(actual.flags, expected.flags, strict=True)
    np.testing.assert_array_equal(data.flags, original)


@pytest.mark.simulator
def test_against_reference():
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference(SEGMENT, "humanoid", 7, 4, 19)


@pytest.mark.simulator
def test_padding():
    from neuron_sim.runtime.diagnostics.check_state import kernel as check_state
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding(SEGMENT, "pendula")
    model, data = mixed("humanoid", 129)
    padded, valid = layout.pad(data, 4)
    padded.qpos[~valid] = np.nan
    padded.flags[~valid] = -1
    expected = numpy_ref.run(model, data)
    with _testing.simulator_only():
        actual = check_state.build(model, 4).simulate(padded)
    np.testing.assert_array_equal(actual.flags[valid], expected.flags, strict=True)


@pytest.mark.simulator
def test_kernel_no_dofs():
    from tests.support import kernel_contract_checks as _testing

    model = loader.put_model(mujoco.MjModel.from_xml_string("<mujoco/>"))
    data = loader.make_data(model, 7, dtype=np.float32)
    data.flags[:] = np.arange(7) | (1 << 30)
    with _testing.simulator_only():
        actual = launcher.run_segment(model, data, SEGMENT, device="sim")
    np.testing.assert_array_equal(actual.flags, data.flags, strict=True)


@pytest.mark.simulator
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
@pytest.mark.parametrize("group", [1, 4])
def test_capacity(name, group):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity(SEGMENT, name, group) > 0


@pytest.mark.compiled
@pytest.mark.parametrize("name", ["pendula", "humanoid"])
@pytest.mark.parametrize("group", [1, 4])
def test_compiled_flags(name, group, tmp_path):
    from neuron_sim.runtime.diagnostics.check_state import kernel as check_state
    from tests.support import compiled as compiled_support

    compiler = compiled_support.fresh()
    model, data = mixed(name, 7)
    kernel = check_state.build(model, group)
    neff, output = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                         artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    np.testing.assert_array_equal(output.reshape(-1)[:7], numpy_ref.run(model, data).flags, strict=True)


_XML = """
<mujoco>
  <worldbody>
    <body pos="0 0 1"><freejoint/><geom size="0.1"/></body>
  </worldbody>
</mujoco>
"""


def _data(nenv, dtype, xml=_XML):
    mjm = mujoco.MjModel.from_xml_string(xml)
    model = loader.put_model(mjm).cast(dtype)
    return model, loader.make_data(model, nenv, dtype=dtype)


def _run(model, data, expected):
    snapshot = {
        field.name: getattr(data, field.name).copy()
        for field in fields(data)
        if isinstance(getattr(data, field.name), np.ndarray)
    }
    result = launcher.run_segment(model, data, "check_state", device="reference")
    assert result is not data
    assert result.dtype == data.dtype
    assert result.flags.dtype == data.flags.dtype
    assert not np.shares_memory(result.flags, data.flags)
    testing.assert_fields({"flags": result.flags}, {"flags": expected}, "check_state", dtype=data.dtype)
    for name, original in snapshot.items():
        np.testing.assert_array_equal(getattr(data, name), original, err_msg=name)
        if name != "flags":
            assert getattr(result, name) is getattr(data, name)
    return result


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [0, 1, 129])
def test_good_state_preserves_existing_bits(nenv, dtype):
    model, data = _data(nenv, dtype)
    data.flags[:] = np.arange(nenv, dtype=data.flags.dtype) << 1
    if nenv:
        data.flags[-1] |= 1 << flags.bit("BAD_STATE")
    _run(model, data, data.flags.copy())


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [1, 129])
@pytest.mark.parametrize("field", ["qpos", "qvel", "qacc"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, 1e11, -1e11])
def test_bad_state_isolated_to_selected_environment(dtype, nenv, field, value):
    model, data = _data(nenv, dtype)
    data.flags[:] = (1 << 7) | (1 << 30)
    getattr(data, field)[-1, -1] = value
    expected = data.flags.copy()
    expected[-1] |= 1 << flags.bit("BAD_STATE")
    _run(model, data, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mixed_fields_and_sticky_flags(dtype):
    model, data = _data(129, dtype)
    data.flags[:] = np.arange(data.nenv, dtype=data.flags.dtype) << 2
    data.flags[63] |= 1 << flags.bit("BAD_STATE")
    data.qpos[0, 0] = np.nan
    data.qvel[64, -1] = np.inf
    data.qacc[128, 0] = -1e11
    data.qpos[128, -1] = 1e11
    expected = data.flags.copy()
    expected[[0, 64, 128]] |= 1 << flags.bit("BAD_STATE")
    result = _run(model, data, expected)
    healthy = result.replace(
        qpos=np.zeros_like(result.qpos),
        qvel=np.zeros_like(result.qvel),
        qacc=np.zeros_like(result.qacc),
    )
    _run(model, healthy, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("field", ["qpos", "qvel", "qacc"])
def test_threshold_and_bad_numbers_against_c(dtype, field):
    model, data = _data(13, dtype)
    limit = dtype(mujoco.mjMAXVAL)
    inside = np.nextafter(limit, dtype(0))
    outside = np.nextafter(limit, dtype(np.inf))
    values = np.asarray(
        [0, inside, -inside, limit, -limit, outside, -outside,
         np.nan, np.inf, -np.inf, 1e11, -1e11, 1], dtype=dtype,
    )
    getattr(data, field)[:, -1] = values
    expected = np.asarray(
        [int(mujoco.mju_isBad(float(value))) << flags.bit("BAD_STATE") for value in values],
        dtype=data.flags.dtype,
    )
    _run(model, data, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nenv", [0, 1, 129])
def test_reference_no_dofs(dtype, nenv):
    model, data = _data(nenv, dtype, "<mujoco/>")
    assert data.qpos.shape == data.qvel.shape == data.qacc.shape == (nenv, 0)
    _run(model, data, np.zeros_like(data.flags))


def test_binding_and_registry_bit(monkeypatch):
    assert numpy_ref.BINDING.segment == "check_state"
    assert numpy_ref.BINDING.reads == ("qpos", "qvel", "qacc", "flags")
    assert numpy_ref.BINDING.writes == ("flags",)
    model, data = _data(1, np.float32)
    data.qacc[0, 0] = np.nan
    requested = []

    def moved_bit(name):
        requested.append(name)
        return 5

    monkeypatch.setattr(numpy_ref, "bit", moved_bit)
    _run(model, data, np.full_like(data.flags, 1 << 5))
    assert requested == ["BAD_STATE"]


def test_sleep_filtering_is_explicitly_unsupported():
    model, data = _data(1, np.float64)
    model = replace(model, opt=replace(model.opt, enableflags=EnableBit.SLEEP))
    with pytest.raises(NotImplementedError, match="check_state.*SLEEP"):
        numpy_ref.run(model, data)
