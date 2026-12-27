"""Independent MuJoCo C references for batched transmission velocities, then the kernel against the reference.

The last part replays the same frozen MuJoCo velocity packet on both G=1 simulators.
"""

import copy
from dataclasses import fields
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.rigid.core.velocity import reference as velocity
from neuron_sim.rigid.core.velocity import static as contract
from neuron_sim.rigid.core.velocity import reference as numpy_ref
from neuron_sim.rigid.core.velocity.static import BINDING
from tests.support import compiled as compiled_support


def _check(mjm, sources, dtype, name="*", through_launcher=False, disable_actuation=False):
    before = testing.staged(mjm, sources, "mj_fwdPosition")
    if np.any(mjm.actuator_trntype == mujoco.mjtTrn.mjTRN_SO3):
        with pytest.raises(NotImplementedError, match="SO3"):
            loader.put_model(mjm)
        model = loader._snapshot_model(mjm)
    else:
        model = loader.put_model(mjm)
    data = loader.put_data(mjm, before, model, dtype)
    if disable_actuation:
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
        model = loader.put_model(mjm)
    reference = testing.staged(mjm, before, "mj_fwdVelocity")
    for field in velocity.BINDING.writes:
        getattr(data, field).fill(np.nan)
    snapshots = {}
    for field in fields(data):
        value = getattr(data, field.name)
        if isinstance(value, np.ndarray):
            snapshots[field.name] = value.copy()
            value.setflags(write=False)
    if through_launcher:
        result = launcher.run_segment(model, data, "velocity", device="reference")
    else:
        result = velocity.run(model.cast(dtype), data)
    assert result is not data
    for field, snapshot in snapshots.items():
        np.testing.assert_array_equal(getattr(data, field), snapshot)
        if field not in velocity.BINDING.writes:
            assert getattr(result, field) is getattr(data, field)
    for field in velocity.BINDING.writes:
        want = (np.stack([getattr(source, field) for source in reference]) if reference
                else np.empty(getattr(data, field).shape, dtype=np.float64))
        testing.assert_fields({field: getattr(result, field)}, {field: want}, "velocity", name, dtype)
        assert not np.shares_memory(getattr(result, field), getattr(data, field))
    assert result.ten_velocity.shape == (len(sources), mjm.ntendon)
    assert result.actuator_velocity.shape == (len(sources), mjm.nout)
    return result


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [1, 7])
@pytest.mark.parametrize("name,index", [
    ("pendula", 0), ("humanoid", 0),
    ("actuator", 0), ("actuator", 1), ("actuator", 2), ("actuator", 3),
    ("tendon", 1), ("tendon", 9),
])
def test_c_reference(dtype, nenv, name, index):
    mjm = testing.model(name, index)
    _check(mjm, testing.states(mjm, nenv, seed=81), dtype, name)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [0, 129])
def test_launcher_environment_boundaries(dtype, nenv):
    mjm = testing.model("actuator", 2)
    _check(mjm, testing.states(mjm, nenv, seed=93), dtype, "actuator", through_launcher=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_zero_velocity_at_joint_limits(dtype):
    mjm = testing.model("pendula")
    sources = testing.states(mjm, 3, seed=42)
    for source in sources:
        source.qvel.fill(0)
        for joint in range(mjm.njnt):
            if mjm.jnt_limited[joint] and mjm.jnt_type[joint] in (
                mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE,
            ):
                source.qpos[mjm.jnt_qposadr[joint]] = mjm.jnt_range[joint, 1]
    _check(mjm, sources, dtype, "pendula")


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("moving", [False, True])
def test_no_tendons_or_actuators(dtype, moving):
    body = '<body><joint/><geom size="0.1"/></body>' if moving else '<geom size="0.1"/>'
    mjm = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{body}</worldbody></mujoco>")
    assert mjm.ntendon == mjm.nu == 0
    _check(mjm, testing.states(mjm, 7, seed=16), dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_disabled_actuation_with_nonzero_moments(dtype):
    mjm = testing.model("actuator", 3)
    sources = testing.states(mjm, 7, seed=19)
    result = _check(mjm, sources, dtype, "actuator", disable_actuation=True)
    assert np.any(result.actuator_moment)
    assert not np.any(result.actuator_velocity)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_output_count_differs_from_control_count(dtype):
    mjm = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <worldbody><body><joint name="ball" type="ball"/><geom size=".1"/></body></worldbody>
          <actuator><orientation joint="ball" input="quat"/></actuator>
        </mujoco>
    """)
    assert (mjm.nu, mjm.nout) == (4, 3)
    _check(mjm, testing.states(mjm, 7, seed=32), dtype)


def test_reference_binding():
    assert velocity.BINDING.segment == "velocity"
    assert velocity.BINDING.reads == ("qvel", "ten_J", "actuator_moment")
    assert velocity.BINDING.writes == ("ten_velocity", "actuator_velocity")
    assert velocity.BINDING.calls == ()


MODELS = ("pendula", "humanoid", "actuator")


def _compare(model, data, group, name="*", launch=True):
    """``launch=False``: no tendons and no actuators, so both written fields are empty and nothing launches."""
    from neuron_sim.rigid.core.velocity import kernel as velocity
    from tests.support import kernel_contract_checks as _testing

    expected = numpy_ref.run(model, data)
    kernel = velocity.build(model, group)
    with _testing.simulator_only(launch):
        actual = kernel.simulate(data)
    _testing.assert_kernel_fields("velocity", name, {key: getattr(actual, key) for key in kernel.writes},
                                  {key: getattr(expected, key) for key in kernel.writes})
    return actual


@pytest.mark.simulator
def test_kernel_binding():
    from neuron_sim.rigid.core.velocity import kernel as velocity

    assert contract.BINDING is numpy_ref.BINDING is velocity.BINDING


@pytest.mark.simulator
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("nenv,group", [(1, 1), (7, 4), (129, 1)])
def test_against_reference(name, nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference("velocity", name, nenv, group, 41)


@pytest.mark.simulator
@pytest.mark.parametrize("name", MODELS)
def test_padding(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding("velocity", name)


@pytest.mark.compiled
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("group", [1, 4])
def test_compiled_and_capacity(name, group, tmp_path):
    from neuron_sim.rigid.core.velocity import kernel as velocity
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity("velocity", name, group) > 0
    compiler = compiled_support.fresh()
    model, data = _testing.fixture("velocity", name, 7, 37)
    kernel = velocity.build(model, group)
    neff, outputs = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                         artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    expected = numpy_ref.run(model, data)
    got = {key: array.reshape(128 * group, -1)[:7] for key, array in zip(kernel.output_names, outputs, strict=True)}
    _testing.assert_kernel_fields("velocity", name, got, {key: getattr(expected, key) for key in got})


@pytest.mark.simulator
@pytest.mark.parametrize("case", ["no_tendons", "no_actuators", "both_empty"])
def test_empty_fields(case):
    from neuron_sim.rigid.core.velocity import kernel as velocity

    if case == "no_tendons":
        mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body><joint type="ball" name="b"/>
            <geom size=".1"/></body></worldbody><actuator><orientation joint="b" input="quat"/></actuator></mujoco>''')
        assert (mjm.nu, mjm.nout, mjm.ntendon) == (4, 3, 0)
    elif case == "no_actuators":
        mjm = testing.model("tendon")
        assert mjm.nout == 0 < mjm.ntendon
    else:
        mjm = mujoco.MjModel.from_xml_string("<mujoco/>")
    if case == "no_tendons":
        with pytest.raises(NotImplementedError, match="SO3"):
            loader.put_model(mjm)
        model = loader._snapshot_model(mjm)
    else:
        model = loader.put_model(mjm)
    data = loader.put_data(mjm, testing.staged(mjm, testing.states(mjm, 129, 17), "mj_fwdPosition"), model, np.float32)
    kernel = velocity.build(model)
    assert kernel.instructions["Vector"] == (0 if case == "both_empty" else 2)
    assert kernel.instructions["DMA"] == (0 if case == "both_empty" else 3)
    actual = _compare(model, data, 1, launch=case != "both_empty")
    assert actual.ten_velocity.shape == (129, model.ntendon)
    assert actual.actuator_velocity.shape == (129, model.nout)
    if case != "both_empty":
        assert np.any(getattr(actual, kernel.output_names[0]))


@pytest.mark.simulator
def test_disable_after_position():
    from neuron_sim.rigid.core.velocity import kernel as velocity

    mjm = testing.model("actuator", 3)
    states = testing.staged(mjm, testing.states(mjm, 7, 19), "mj_fwdPosition")
    data = loader.put_data(mjm, states, loader.put_model(mjm), np.float32)
    assert np.any(data.actuator_moment)
    data.actuator_velocity.fill(np.nan)
    mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    model = loader.put_model(mjm)
    assert "actuator_moment" not in velocity.build(model, 4).input_names
    actual = _compare(model, data, 4, "actuator")
    assert np.any(actual.ten_velocity) and not np.any(actual.actuator_velocity)


@pytest.mark.simulator
def test_resident_producer_and_consumer():
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.core.velocity import kernel as velocity
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture("velocity", "pendula", 7, 23)
    cx = _conv.Context(4)
    for name, rows, width in zip(contract.BINDING.reads + contract.BINDING.writes,
                                 (1, model.ntendon, model.nout, model.ntendon, model.nout),
                                 (model.nv, model.nv, model.nv, 1, 1), strict=True):
        cx.fields[name] = cx.temp(rows, width)
    src = cx.fields["qvel"]
    cx.fields["qvel"] = cx.binary("scale", src, 2.)
    live = cx.live
    velocity.emit(cx, model, {})
    assert cx.live == live and cx.instructions["DMA"] == 0
    dst = cx.binary("scale", cx.fields["actuator_velocity"], -1.)
    shapes, ops, index = tuple(cx.shapes), tuple(cx.ops), dst.slot

    @nki.jit
    def fused(qvel, jacobian, moment):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        for slot, field in enumerate((qvel, jacobian, moment)):
            nisa.dma_copy(dst=slots[slot], src=field.reshape(shapes[slot]))
        _conv.execute_ops(slots, ops)
        result = nl.ndarray(shapes[index], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[index])
        return result

    with _testing.simulator_only():
        output = nki.simulate(fused)(*next(velocity.build(model, 4).batches(data)))
    expected = -2 * numpy_ref.run(model, data).actuator_velocity
    _testing.assert_kernel_fields("velocity", "pendula", {"actuator_velocity": output.reshape(512, model.nout)[:7]},
                                  {"actuator_velocity": expected})


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    mjm = testing.model("actuator", 3)
    moving, rest = testing.states(mjm, 2, seed=81)
    reverse = copy.copy(moving)
    rest.qvel.fill(0)
    reverse.qvel *= -1
    before = testing.staged(mjm, [rest, moving, reverse], "mj_fwdPosition")
    data = loader.put_data(mjm, before, loader.put_model(mjm), np.float32)
    after = testing.staged(mjm, before, "mj_fwdVelocity")
    env = np.arange(129, dtype=np.int32)
    order = env % len(before)
    fields = {name: getattr(data, name)[order] for name in BINDING.reads}
    for name in BINDING.writes:
        rows = np.stack([getattr(source, name) for source in after])
        assert not rows[0].any() and rows[1].any(), name
        np.testing.assert_array_equal(rows[2], -rows[1], err_msg=name)
        fields[name] = rows[order]
    binary = np.empty(mujoco.mj_sizeModel(mjm), np.uint8)
    mujoco.mj_saveModel(mjm, buffer=binary)
    path = tmp_path_factory.mktemp("velocity") / "actuator.npz"
    np.savez(path, mjb=binary, env=env, **fields)
    return path


def restore(path, nenv):
    from neuron_sim.rigid.core.velocity import kernel as velocity

    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == {"env", "mjb", *BINDING.reads, *BINDING.writes}
        np.testing.assert_array_equal(archive["env"], np.arange(129, dtype=np.int32), strict=True)
        mjm = mujoco.MjModel.from_binary_path("velocity.mjb", {"velocity.mjb": archive["mjb"].tobytes()})
        model = loader.put_model(mjm)
        inputs = {name: archive[name][:nenv] for name in BINDING.reads}
        reference = {name: archive[name][:nenv] for name in BINDING.writes}
    data = loader.make_data(model, nenv, np.float32).replace(**inputs)
    return velocity.build(model, G=1), data, reference


def compiled_replay(kernel, data, tmp_path):
    compile_trn2 = compiled_support.namespace()["compile_trn2"]
    chunks = {name: [] for name in BINDING.writes}
    for batch, inputs in enumerate(kernel.batches(data)):
        folder = tmp_path / str(batch)
        folder.mkdir()
        neff, outputs = compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, output in zip(BINDING.writes, outputs, strict=True):
            chunks[name].append(output[:, 0, :])
    return {name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()}


@pytest.mark.parametrize("nenv", [1, 7, 129])
@pytest.mark.parametrize("backend", [pytest.param("nki", marks=pytest.mark.simulator),
                                     pytest.param("compiled", marks=pytest.mark.compiled)])
def test_frozen_replay(packet, nenv, backend, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    kernel, data, reference = restore(packet, nenv)
    if backend == "nki":
        with _testing.simulator_only():
            output = kernel.simulate(data)
        actual = {name: getattr(output, name) for name in BINDING.writes}
    else:
        actual = compiled_replay(kernel, data, tmp_path)
    testing.assert_fields(actual, reference, BINDING.segment, "actuator", np.float32)


@pytest.mark.simulator
def test_reject_previous_batch_inputs(packet):
    from tests.support import kernel_contract_checks as _testing

    kernel, data, reference = restore(packet, 129)
    for name in BINDING.reads:
        getattr(data, name)[128] = getattr(data, name)[0]
    with _testing.simulator_only():
        output = kernel.simulate(data)
    for name, expected in reference.items():
        actual = getattr(output, name)
        testing.assert_fields({name: actual[:128]}, {name: expected[:128]}, BINDING.segment, "actuator", np.float32)
        with pytest.raises(AssertionError, match=f"^{name}:"):
            testing.assert_fields({name: actual[128:]}, {name: expected[128:]}, BINDING.segment, "actuator", np.float32)
