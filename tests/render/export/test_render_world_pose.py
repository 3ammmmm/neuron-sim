"""Verify physical NKI gathers against the render pose export on current MuJoCo frames."""

import sys
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import launcher, loader
from neuron_sim.render.export.render_pose import export_render_pose
from tests.support import compiled
from tests.support.chip_probe import resources

KINDS = ("body", "geom", "cam")
FULL = ((0, 1, 2), (0, 1, 2), (0, 1))
ORDERED = ((2, 0, 1), (1, 2, 0), (1, 0))
SPARSE = ((1, -1, 1), (2, 0), (-1, 1))
FIELDS = (("xpos", "xmat"), ("geom_xpos", "geom_xmat"), ("cam_xpos", "cam_xmat"))


@pytest.fixture(scope="module")
def scene():
    source = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
        <geom size=".1"/>
        <body name="carrier"><freejoint/><geom name="hub" size=".1" pos=".2 .1 -.3" quat="1 2 3 4"/>
          <camera name="left" pos=".3 .5 .8" quat="3 1 2 -1"/></body>
        <body name="arm"><freejoint/><geom size=".2" pos=".4 -.5 .6" quat="2 3 -1 1"/>
          <camera name="right" pos="-.7 .1 .2" quat="1 -2 1 3"/></body>
        </worldbody></mujoco>""")
    return source, loader.put_model(source).cast(np.float32)


def frame(scene, nenv, seed):
    source, model = scene
    rng = np.random.default_rng(seed)
    states = []
    for _ in range(nenv):
        state = mujoco.MjData(source)
        joints = state.qpos.reshape(2, 7)
        joints[:, :3] = rng.uniform(-4, 4, (2, 3))
        normal = rng.normal(size=(2, 4))
        joints[:, 3:] = normal / np.linalg.norm(normal, axis=1, keepdims=True)
        mujoco.mj_kinematics(source, state)
        mujoco.mj_comPos(source, state)
        mujoco.mj_camlight(source, state)
        states.append(state)
    return loader.put_data(source, states, model, np.float32)


def bind(model, order, group=1):
    from neuron_sim.render.export import render_world_pose

    return render_world_pose.build(model, group, body_ids=order[0], geom_ids=order[1], cam_ids=order[2])


def expected_fields(reference, order):
    expected = {}
    for ids, fields in zip(order, FIELDS, strict=True):
        for name in fields:
            source = getattr(reference, name)
            values = np.zeros((len(source), len(ids), *source.shape[2:]), np.float32)
            for slot, obj in enumerate(ids):
                if obj != -1:
                    values[:, slot] = source[:, obj]
            expected[name] = values
    return expected


def check(actual, reference, order):
    from tests.support import kernel_contract_checks as _testing

    for kind, ids in zip(KINDS, order, strict=True):
        names = getattr(reference, f"{kind}_names")
        assert getattr(actual, f"{kind}_names") == tuple(names[obj] if obj != -1 else "" for obj in ids)
    expected = expected_fields(reference, order)
    for name, values in expected.items():
        segment = "camlight" if name.startswith("cam_") else "kinematics"
        _testing.assert_kernel_fields(segment, "*", vars(actual), {name: values})
        np.testing.assert_array_equal(getattr(actual, name), values, err_msg=name)


@pytest.mark.simulator
@pytest.mark.parametrize("nenv,group", [(1, 1), (7, 1), (129, 1), (129, 2)])
@pytest.mark.parametrize("order,seed", [(FULL, 119), (ORDERED, 505), (SPARSE, 808)])
def test_current_frame(scene, nenv, group, order, seed):
    import nki._simulator as backend

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.render.export import render_world_pose

    _, model = scene
    data = frame(scene, nenv, seed)
    reference = export_render_pose(model, data)
    kernel = bind(model, order, group)
    if order == FULL:
        assert render_world_pose.build(model, group) is kernel
    for kind, ids in zip(KINDS, order, strict=True):
        binding = getattr(kernel, kind)
        assert binding.ids == ids
        assert binding.mask == tuple(obj != -1 for obj in ids)
    launches = 0

    def witness(call, event, arg):
        nonlocal launches
        if event == "call":
            assert call.f_code is not export_render_pose.__code__
            launches += call.f_code is backend.simulate_kernel.__code__

    previous = sys.getprofile()
    sys.setprofile(witness)
    try:
        actual = kernel.simulate(data)
    finally:
        sys.setprofile(previous)
    assert launches == (nenv + 128 * group - 1) // (128 * group)
    check(actual, reference, order)
    for name in kernel.reads:
        np.testing.assert_array_equal(getattr(data, name), getattr(reference, name))
        assert not np.shares_memory(getattr(actual, name), getattr(data, name))
    assert kernel.instructions["DMA"] == 12
    assert kernel.instructions["Vector"] == {FULL: 6, ORDERED: 12, SPARSE: 14}[order]
    assert kernel.sbuf_peak == 48 * group * (8 + sum(map(len, order))) <= _conv.CAPACITY


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_retained_and_updated_frames(scene, nenv):
    from tests.support import kernel_contract_checks as _testing

    _, model = scene
    data = frame(scene, nenv, 701)
    kernel = bind(model, ORDERED)
    before = export_render_pose(model, data)
    with _testing.simulator_only():
        retained = kernel.simulate(data)
        again = kernel.simulate(data)
    check(again, before, ORDERED)
    for seed in (702, 703):
        update = frame(scene, 1, seed)
        for name in kernel.reads:
            getattr(data, name)[-1] = getattr(update, name)[0]
        after = export_render_pose(model, data)
        latest = kernel.simulate(data)
        check(latest, after, ORDERED)
        check(retained, before, ORDERED)
        with pytest.raises(AssertionError):
            check(again, after, ORDERED)
        again = latest


@pytest.mark.simulator
def test_known_local_points(scene):
    _, model = scene
    data = frame(scene, 7, 47)
    for pos, mat in FIELDS:
        getattr(data, pos)[5, 1] = [7, -4, 2]
        getattr(data, mat)[5, 1] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    actual = bind(model, ((1,), (1,), (1,))).simulate(data)
    for pos, mat in FIELDS:
        origin = getattr(actual, pos)[5, 0]
        rotation = getattr(actual, mat)[5, 0]
        np.testing.assert_array_equal(origin + rotation @ [2, 3, 5], [12, -2, 5])
        np.testing.assert_array_equal(origin + rotation @ [0, 0, -1], [6, -4, 2])


@pytest.mark.simulator
def test_corrupt_outputs_rejected(scene):
    from neuron_sim.render.export import render_world_pose

    _, model = scene
    data = frame(scene, 129, 96)
    reference = export_render_pose(model, data)
    actual = render_world_pose.build(model).simulate(data)
    check(actual, reference, FULL)
    wrong_env = actual.geom_xpos.copy()
    wrong_env[128] = wrong_env[0]
    for wrong in (replace(actual, xmat=actual.xmat.swapaxes(-1, -2)), replace(actual, geom_xpos=wrong_env),
                  replace(actual, cam_xmat=actual.cam_xmat[:, ::-1])):
        with pytest.raises(AssertionError):
            check(wrong, reference, FULL)


@pytest.mark.simulator
def test_empty_kinds_and_padding():
    from neuron_sim.render.export import render_world_pose
    from tests.support import kernel_contract_checks as _testing

    model = loader.put_model(mujoco.MjModel.from_xml_string("<mujoco/>"))
    data = loader.make_data(model, 1, np.float32)
    data.xmat[0, 0] = np.eye(3)
    kernel = render_world_pose.build(model)
    with _testing.simulator_only():
        check(kernel.simulate(data), export_render_pose(model, data), ((0,), (), ()))
    assert kernel.instructions["DMA"] == 4
    with pytest.raises(TypeError):
        kernel.simulate(loader.make_data(model, 1, np.float64))
    for invalid in (-2, 1):
        with pytest.raises(IndexError):
            render_world_pose.build(model, body_ids=(invalid,))


@pytest.mark.simulator
def test_camera_only(scene):
    from tests.support import kernel_contract_checks as _testing

    _, model = scene
    data = frame(scene, 7, 69)
    order = ((), (), (1, -1, 0))
    kernel = bind(model, order)
    assert kernel.input_names == FIELDS[2]
    with _testing.simulator_only():
        check(kernel.simulate(data), export_render_pose(model, data), order)


@pytest.mark.simulator
def test_masked_and_empty_selections(scene):
    from tests.support import kernel_contract_checks as _testing

    _, model = scene
    data = frame(scene, 7, 703)
    reference = export_render_pose(model, data)
    masked = ((-1,), (), (-1, -1))
    with _testing.simulator_only():
        check(bind(model, masked).simulate(data), reference, masked)
    empty = ((), (), ())
    check(bind(model, empty).simulate(data), reference, empty)


@pytest.mark.simulator
def test_simulator_dispatch(scene):
    from tests.support import kernel_contract_checks as _testing

    _, model = scene
    data = frame(scene, 129, 210)
    with _testing.simulator_only():
        actual = launcher.run_segment(model, data, "render_world_pose", device="sim")
    info = launcher.last_run()
    assert info["executed"] == "simulator"
    assert info["kernel_module"] == ops.label("render_world_pose", "kernel")
    assert info["instructions"] == {"DMA": 24, "Vector": 12, "Scalar": 0, "Tensor": 0, "GpSimd": 0}
    assert info["sbuf_peak"] == 768
    check(actual, export_render_pose(model, data), FULL)


@pytest.mark.compiled
@pytest.mark.parametrize("order,group", [(SPARSE, 1), (ORDERED, 2)])
def test_compiled_frame(scene, tmp_path, order, group):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled.fresh()
    _, model = scene
    data = frame(scene, 7, 189)
    kernel = bind(model, order, group)
    with _config.neuron_cc_flags("--internal-print-after=coloring_allocator_sb"):
        neff, outputs = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                             artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    assert compiler.instruction_counts(tmp_path)
    report = resources(tmp_path)
    assert 0 < report["sbuf_bytes_per_partition"] <= _conv.CAPACITY
    assert report["instructions"]["DMA"] == kernel.instructions["DMA"]
    expected = expected_fields(export_render_pose(model, data), order)
    for name, result in zip(kernel.output_names, outputs, strict=True):
        values = expected[name]
        physical = result.reshape(128 * group, *values.shape[1:])
        np.testing.assert_array_equal(physical[:7], values)
        np.testing.assert_array_equal(physical[7:], np.broadcast_to(values[0], physical[7:].shape))
