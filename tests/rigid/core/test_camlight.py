"""Camera fields from MJX test_smooth, plus light modes and C edge cases, then the kernel against the reference.

The last part replays two frozen humanoid poses against their independent mj_camlight outputs.
"""

from dataclasses import fields, replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.rigid.core.camlight import reference as camlight
from neuron_sim.rigid.core.camlight import reference as numpy_ref
from neuron_sim.rigid.core.camlight import static as contract
from neuron_sim.rigid.core.camlight.static import mode_groups
from neuron_sim.runtime import launcher, loader
from neuron_sim.types import CamLightType, EnableBit
from tests.support import compiled
from tests.support import fixtures as testing

_FIELDS = camlight.BINDING.writes
_MODES = ("fixed", "track", "trackcom", "targetbody", "targetbodycom")


def _model(kinds=("camera", "light")):
    attachments = "".join(
        f'<{kind} mode="{mode}" pos="0.4 -0.3 0.8" '
        + ('quat="0.7 0.2 -0.3 0.4" ' if kind == "camera" else 'dir="1 -2 -3" ')
        + ('target="target" ' if mode.startswith("target") else "") + '/>'
        for kind in kinds for mode in _MODES
    )
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco><worldbody>
      <body pos="0.1 -0.2 1" quat="0.8 0.2 0.3 -0.1">
        <freejoint/><geom type="box" size="0.1 0.2 0.3"/>{attachments}
        <body pos="0.4 0.2 0.3"><joint axis="1 2 3"/><geom size="0.2"/></body>
      </body>
      <body name="target" pos="1 2 3"><freejoint/><geom size="0.2"/>
        <body pos="0.3 -0.2 0.4"><geom size="0.1"/></body>
      </body>
    </worldbody></mujoco>
    """)


def _check(mjm, nenv, dtype, seed=817, sources=None):
    if sources is None:
        sources = testing.states(mjm, nenv, seed=seed)
        rng = np.random.default_rng(seed)
        for source in sources:
            mujoco.mj_integratePos(mjm, source.qpos, rng.normal(size=mjm.nv), 0.4)
            source.mocap_pos[:] = rng.normal(size=source.mocap_pos.shape)
            source.mocap_quat[:] = rng.normal(size=source.mocap_quat.shape)
    sources = testing.staged(mjm, sources, "mj_kinematics", "mj_comPos", "mj_camlight")
    model = loader.put_model(mjm).cast(dtype)
    data = loader.put_data(mjm, sources, model, dtype=dtype)
    for name in _FIELDS:
        getattr(data, name).fill(np.nan)
    snapshot = {field.name: getattr(data, field.name).copy() for field in fields(data)
                if field.name not in ("nenv", "dtype")}
    output = launcher.run_segment(model, data, "camlight", device="reference")
    assert output is not data
    for name, original in snapshot.items():
        np.testing.assert_array_equal(getattr(data, name), original, err_msg=name)
        if name not in _FIELDS:
            assert getattr(output, name) is getattr(data, name)
    expected = {}
    for name in _FIELDS:
        tail = getattr(output, name).shape[1:]
        expected[name] = np.stack([getattr(source, name).reshape(tail) for source in sources]) if nenv else np.empty(
            (0, *tail)
        )
        assert getattr(output, name) is not getattr(data, name)
    testing.assert_fields({name: getattr(output, name) for name in _FIELDS}, expected, "camlight", dtype=dtype)
    return output


@pytest.mark.parametrize("name", ["pendula", "humanoid"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_smooth(name, dtype):
    _check(testing.model(name), 7, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("nenv", [0, 1, 7, 129])
def test_all_modes(dtype, nenv):
    _check(_model(), nenv, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("kinds", [("camera",), ("light",), ()])
def test_empty_attachments(dtype, kinds):
    _check(_model(kinds), 3, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_missing_targets(dtype):
    mjm = _model()
    mjm.cam_targetbodyid[:] = -1
    mjm.light_targetbodyid[:] = -1
    _check(mjm, 7, dtype)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("offset", [(0, 0, 0), (0, 0, 2), (0, 0, -2), (1e-16, 0, 0)])
def test_degenerate_target_frames(dtype, offset):
    mjm = mujoco.MjModel.from_xml_string("""
      <mujoco><worldbody>
        <camera mode="targetbody" target="target"/>
        <camera mode="targetbodycom" target="target"/>
        <light mode="targetbody" target="target"/>
        <light mode="targetbodycom" target="target"/>
        <body name="target"><freejoint/><geom size="0.1"/></body>
      </worldbody></mujoco>
    """)
    sources = testing.states(mjm, 3, seed=42)
    for source in sources:
        source.qpos[:3] = offset
    _check(mjm, 3, dtype, sources=sources)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_light_direction_normalization(dtype):
    mjm = _model()
    mjm.light_dir[:] = 0
    mjm.light_dir0[:] = 0
    _check(mjm, 3, dtype)


@pytest.mark.parametrize("kind", ["cam", "light"])
def test_groups_cached_and_missing_target_fixed(kind):
    mjm = _model()
    getattr(mjm, f"{kind}_targetbodyid")[-1] = -1
    model = loader.put_model(mjm)
    groups = mode_groups(model, kind)
    assert mode_groups(model, kind) is groups
    assert [int(group[0]) for group in groups] == [0, 1, 2, 3]
    np.testing.assert_array_equal(groups[0][1], [0, 4])
    for _, ids, bodies, targets in groups:
        assert not ids.flags.writeable and not bodies.flags.writeable and not targets.flags.writeable


@pytest.mark.parametrize("kind", ["cam", "light"])
def test_unknown_mode_rejected(kind):
    mjm = _model()
    getattr(mjm, f"{kind}_mode")[0] = 99
    model = loader.put_model(mjm)
    with pytest.raises(NotImplementedError, match=f"{kind}_mode.*99"):
        camlight.run(model, loader.make_data(model, 1))


def test_sleep_rejected():
    model = loader.put_model(_model())
    model = replace(model, opt=replace(model.opt, enableflags=EnableBit.SLEEP))
    with pytest.raises(NotImplementedError, match="SLEEP"):
        camlight.run(model, loader.make_data(model, 1))


def test_reference_binding():
    assert camlight.BINDING.segment == "camlight"
    assert camlight.BINDING.reads == ("xpos", "xquat", "xmat", "subtree_com")
    assert _FIELDS == ("cam_xpos", "cam_xmat", "light_xpos", "light_xdir")
    assert len(CamLightType) == 5


MODELS = ("pendula", "humanoid")


@pytest.fixture
def stage(monkeypatch):
    from tests.support import kernel_contract_checks as _testing

    monkeypatch.setitem(_testing.STAGES, "camlight", ("mj_kinematics", "mj_comPos"))


@pytest.mark.simulator
@pytest.mark.usefixtures("stage")
def test_kernel_binding():
    from neuron_sim.rigid.core.camlight import kernel as camlight

    assert contract.BINDING is camlight.BINDING is numpy_ref.BINDING


@pytest.mark.simulator
@pytest.mark.usefixtures("stage")
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("nenv,group", [(1, 1), (7, 4), (129, 1)])
def test_against_reference(name, nenv, group):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_against_reference("camlight", name, nenv, group, 41)


@pytest.mark.simulator
@pytest.mark.usefixtures("stage")
@pytest.mark.parametrize("name", MODELS)
def test_padding(name):
    from tests.support import kernel_contract_checks as _testing

    _testing.check_padding("camlight", name)


@pytest.mark.compiled
@pytest.mark.usefixtures("stage")
@pytest.mark.parametrize("name", MODELS)
def test_compiles(name):
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_compiles("camlight", name) > 0


@pytest.mark.compiled
@pytest.mark.usefixtures("stage")
@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("group", [1, 4])
def test_compiled_values(name, group, tmp_path):
    from neuron_sim.rigid.core.camlight import kernel as camlight
    from tests.support import kernel_contract_checks as _testing

    assert _testing.check_capacity("camlight", name, group) > 0
    compiler = compiled.fresh()
    model, data = _testing.fixture("camlight", name, 7, 37)
    kernel = camlight.build(model, group)
    neff, outputs = compiler.compile_trn2(kernel.function, *next(kernel.batches(data)),
                                         artifacts_dir=str(tmp_path), simulate_compiled=True)
    assert Path(neff).stat().st_size > 0
    expected = numpy_ref.run(model, data)
    want = {key: getattr(expected, key) for key in kernel.output_names}
    got = {key: array.reshape(-1, *want[key].shape[1:])[:7] for key, array in zip(want, outputs, strict=True)}
    _testing.assert_kernel_fields("camlight", name, got, want)


@pytest.mark.simulator
@pytest.mark.usefixtures("stage")
def test_all_modes_and_degenerate_axes():
    from neuron_sim.rigid.core.camlight import kernel as camlight
    from tests.support import kernel_contract_checks as _testing

    attachments = "".join(
        f'<{kind} mode="{mode}" pos=".4 -.2 .7" {orientation} {target}/>'
        for kind, orientation in (("camera", 'quat=".6 .3 -.2 .1"'), ("light", 'dir="1 -2 3"'))
        for mode in ("fixed", "track", "trackcom", "targetbody", "targetbodycom")
        for target in [('target="target"' if mode.startswith("target") else "")]
    )
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
        <body><freejoint/><geom size=".1"/>{attachments}</body>
        <body name="target"><freejoint/><geom pos=".2 .5 -.1" size=".3"/></body>
        </worldbody></mujoco>''')
    model = loader.put_model(mjm).cast(np.float32)
    states = testing.staged(mjm, testing.states(mjm, 7, 385), "mj_kinematics", "mj_comPos")
    data = loader.put_data(mjm, states, model, np.float32)
    data.xpos[:2, 1] = 0
    data.xmat[:2, 1] = np.eye(3)
    data.xpos[:2, 2] = model.cam_pos[3]
    data.xpos[1, 2, 2] += 1
    expected = numpy_ref.run(model, data)
    with _testing.simulator_only():
        actual = camlight.build(model, 4).simulate(data)
    _testing.assert_kernel_fields("camlight", "*", {key: getattr(actual, key) for key in camlight.BINDING.writes},
                                  {key: getattr(expected, key) for key in camlight.BINDING.writes})
    np.testing.assert_array_equal(actual.light_xdir[0, 3], [1, 0, 0])


BINDING = numpy_ref.BINDING
FIELDS = {"cam_xpos", "cam_xmat", "light_xpos", "light_xdir"}


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    mjm = testing.model("humanoid")
    assert mjm.ncam > 0 and mjm.nlight > 0
    assert set(BINDING.writes) == FIELDS
    poses = testing.staged(mjm, testing.states(mjm, 2, seed=30), "mj_kinematics", "mj_comPos")
    model = loader.put_model(mjm)
    inputs = loader.put_data(mjm, poses, model, np.float32)
    reference = loader.put_data(mjm, testing.staged(mjm, poses, "mj_camlight"), model, np.float64)
    binary = np.empty(mujoco.mj_sizeModel(mjm), dtype=np.uint8)
    mujoco.mj_saveModel(mjm, buffer=binary)
    fields = {"mjb": binary, **{name: getattr(inputs, name) for name in BINDING.reads},
              **{name: getattr(reference, name) for name in BINDING.writes}}
    path = tmp_path_factory.mktemp("camlight") / "humanoid.npz"
    np.savez(path, **fields)
    with np.load(path, allow_pickle=False) as saved:
        assert set(saved.files) == fields.keys()
        for name, original in fields.items():
            restored = saved[name]
            assert (restored.shape, restored.dtype) == (original.shape, original.dtype), name
            assert restored.tobytes() == original.tobytes(), name
    return path


def compiled_outputs(kernel, data, folder):
    compiler = compiled.fresh()
    chunks = {name: [] for name in kernel.output_names}
    assert chunks.keys() == FIELDS
    for batch, args in enumerate(kernel.batches(data)):
        neff, tiles = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder / str(batch)),
                                            simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        for name, tile in zip(kernel.output_names, tiles, strict=True):
            assert tile.shape == (128, kernel.G, *getattr(data, name).shape[1:]), name
            chunks[name].append(tile.reshape(-1, *tile.shape[2:]))
    return {name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()}


@pytest.fixture(scope="module", params=("nki", pytest.param("compiled", marks=pytest.mark.compiled)))
def replay(request, packet, tmp_path_factory):
    from neuron_sim.rigid.core.camlight import kernel as camlight
    from tests.support import kernel_contract_checks as _testing

    with np.load(packet, allow_pickle=False) as saved:
        mjm = mujoco.MjModel.from_binary_path("humanoid.mjb", {"humanoid.mjb": saved["mjb"].tobytes()})
        inputs = {name: saved[name] for name in BINDING.reads}
        reference = {name: saved[name] for name in BINDING.writes}
    model = loader.put_model(mjm).cast(np.float32)
    kernel = camlight.build(model, G=1)

    def run(rows):
        data = loader.make_data(model, len(rows), np.float32).replace(**{k: v[rows] for k, v in inputs.items()})
        expected = {name: array[rows] for name, array in reference.items()}
        if request.param == "nki":
            with _testing.simulator_only():
                result = kernel.simulate(data)
            actual = {name: getattr(result, name) for name in BINDING.writes}
            reference_result = numpy_ref.run(model, data)
            _testing.assert_kernel_fields("camlight", "humanoid", actual,
                                          {name: getattr(reference_result, name) for name in BINDING.writes})
        else:
            actual = compiled_outputs(kernel, data, tmp_path_factory.mktemp("compiled"))
        testing.assert_fields(actual, expected, "camlight", "humanoid", np.float32)
        return actual, expected

    return run


@pytest.mark.simulator
@pytest.mark.parametrize("nenv", [1, 7])
def test_frozen_replay(replay, nenv):
    replay(np.arange(nenv) % 2)


@pytest.mark.simulator
def test_pose_isolation(replay):
    rows = np.arange(129) % 2
    baseline, reference = replay(rows)
    changed = 63
    rows[changed] = 1 - rows[changed]
    actual, _ = replay(rows)
    unchanged = np.arange(len(rows)) != changed
    for name in BINDING.writes:
        assert actual[name][unchanged].tobytes() == baseline[name][unchanged].tobytes(), name
        assert not np.array_equal(actual[name][changed], baseline[name][changed]), name
        with pytest.raises(AssertionError, match=rf"^{name}: "):
            testing.assert_fields({name: baseline[name][:2]}, {name: reference[name][[1, 0]]},
                                  "camlight", "humanoid", np.float32)
