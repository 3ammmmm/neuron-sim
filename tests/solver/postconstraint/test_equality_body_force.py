"""Equality body wrenches checked against MuJoCo C, and four frozen inputs exported and replayed to the inline kernel.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.loader import put_data, put_model
from neuron_sim.solver.postconstraint.equality_body_force import equality_body_force
from tests.solver.postconstraint.test_postconstraint_equality_force import _wrapper
from tests.support import fixtures as testing

FIELDS = ("efc_force", "xpos", "xquat", "subtree_com")
MODULE = "tests.solver.postconstraint.test_equality_body_force"
SEGMENT = "rne_postconstraint"


def export(folder):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><default><geom size=".2" mass="1" contype="0" conaffinity="0"/>
        </default><worldbody><body name="left"><freejoint/><geom/></body>
        <body name="right" pos="2 1 0"><freejoint/><geom/></body></worldbody><equality>
        <connect body1="left" body2="right" anchor=".25 -.5 1"/>
        <weld body1="left" body2="right" torquescale="2.5"/></equality></mujoco>''')
    states = []
    for lane in range(129):
        state = mujoco.MjData(mjm)
        case = lane % 4
        if case in (1, 3):
            state.qpos[3:7] = (0, 0, 0, 1)
        mujoco.mj_forward(mjm, state)
        assert not state.ncon and not state.xfrc_applied.any()
        state.efc_force[:] = 0
        scale = 1 + lane // 4
        if case != 2:
            state.efc_force[state.efc_id == 0] = np.array([2, -3, 5]) * scale
        if case >= 2:
            state.efc_force[state.efc_id == 1] = np.array([0, 0, 0, 3, -1, 4]) * scale
        if case == 3:
            state.efc_force[state.efc_id == 0] *= 20
            state.efc_force[state.efc_id == 1] = np.array([0, 0, 0, -13, 22, 16]) * (4 * scale)
        mujoco.mj_rnePostConstraint(mjm, state)
        states.append(state)
    data = loader.put_data(mjm, states, loader.put_model(mjm), np.float32)
    folder.mkdir(parents=True, exist_ok=False)
    mujoco.mj_saveModel(mjm, str(folder / "model.mjb"))
    np.savez_compressed(folder / "inputs.npz", **{name: getattr(data, name) for name in FIELDS})
    np.save(folder / "cfrc_ext.npy", np.stack([state.cfrc_ext for state in states]))


def restore(folder, nenv):
    binary = (folder / "model.mjb").read_bytes()
    mjm = mujoco.MjModel.from_binary_path("model.mjb", {"model.mjb": binary})
    model = loader.put_model(mjm)
    with np.load(folder / "inputs.npz", allow_pickle=False) as archive:
        assert set(archive.files) == set(FIELDS)
        fields = tuple(archive[name][:nenv] for name in FIELDS)
    assert nenv > 0 and all(field.shape[0] == nenv and field.dtype == np.float32 for field in fields)
    return model, fields, hashlib.sha256(binary).hexdigest()


def execute(model, fields, backend, artifacts):
    import nki

    from tests.support import kernel_contract_checks as _testing

    nenv = len(fields[0])
    group = (nenv + 127) // 128
    sizes = [(field.shape[1], field.shape[2] if field.ndim == 3 else 1) for field in fields]
    kernel, context = _wrapper(model, group, sizes)
    lanes = np.minimum(np.arange(128 * group), nenv - 1)
    args = [field[lanes].reshape(128, group, *size) for field, size in zip(fields, sizes, strict=True)]
    digest = hashlib.sha256()
    for name, arg in zip(FIELDS, args, strict=True):
        digest.update(f"{name}:{arg.dtype.str}:{arg.shape}:".encode())
        digest.update(arg.tobytes())
    if backend == "nki":
        with _testing.simulator_only():
            output = nki.simulate(kernel)(*args)
    elif backend == "trn2":
        from tests.support import compiled

        compile_trn2 = compiled.namespace()["compile_trn2"]
        neff, output = compile_trn2(kernel, *args, artifacts_dir=artifacts, simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        raise ValueError(backend)
    assert output.shape == (128, group, model.nbody, 6)
    return output.reshape(-1, model.nbody, 6)[:nenv], digest.hexdigest(), context.peak


def check(actual, expected):
    testing.assert_fields({"cfrc_ext": actual}, {"cfrc_ext": expected}, SEGMENT, dtype=np.float32)


def replay(folder, backend, nenv, artifacts):
    from tests.support import kernel_contract_checks as _testing

    model, fields, model_id = restore(folder, nenv)
    actual, inputs_id, peak = execute(model, fields, backend, artifacts)
    expected = np.load(folder / "cfrc_ext.npy", allow_pickle=False)[:nenv]
    check(actual, expected)
    np.testing.assert_array_equal(actual, expected, err_msg="exact dyadic cfrc_ext fixture")
    numpy_ref = equality_body_force(model, *fields)
    _testing.assert_kernel_fields(SEGMENT, "*", {"cfrc_ext": actual}, {"cfrc_ext": numpy_ref})
    return dict(backend=backend, nenv=nenv, model_sha256=model_id, args_sha256=inputs_id, sbuf=peak,
                max_abs_c=float(abs(actual - expected).max()), max_abs_reference=float(abs(actual - numpy_ref).max()))


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("export").add_argument("folder", type=Path)
    reader = commands.add_parser("replay")
    reader.add_argument("folder", type=Path)
    reader.add_argument("backend", choices=("nki", "trn2"))
    reader.add_argument("--nenv", type=int, default=129)
    reader.add_argument("--artifacts", type=Path)
    args = parser.parse_args()
    if args.command == "export":
        export(args.folder)
    else:
        sys.stdout.write(json.dumps(replay(args.folder, args.backend, args.nenv, args.artifacts)) + "\n")


@pytest.fixture(scope="module")
def packet(tmp_path_factory):
    folder = tmp_path_factory.mktemp("equality") / "packet"
    subprocess.run([sys.executable, "-c", f"from {MODULE} import main; main()", "export", str(folder)], check=True)
    return folder


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize("nenv", [1, 7, 129])
def test_same_packet(packet, nenv, tmp_path):
    identities = []
    for backend in ("nki", "trn2"):
        command = [sys.executable, "-c", f"from {MODULE} import main; main()", "replay", str(packet), backend,
                   "--nenv", str(nenv), "--artifacts", str(tmp_path / "compile")]
        stdout = subprocess.check_output(command, text=True)
        record = json.loads(stdout.splitlines()[-1])
        assert (record["backend"], record["nenv"]) == (backend, nenv)
        identities.append((record["model_sha256"], record["args_sha256"]))
    assert identities[0] == identities[1]


def test_frozen_pose_pair(packet):
    _, fields, _ = restore(packet, 3)
    for name, field in zip(FIELDS, fields, strict=True):
        if name == "xquat":
            assert not np.array_equal(field[0, 1], field[1, 1])
            np.testing.assert_array_equal(field[0, [0, 2]], field[1, [0, 2]])
        else:
            np.testing.assert_array_equal(field[0], field[1])
    first, rotated, weld = np.load(packet / "cfrc_ext.npy", allow_pickle=False)[:3]
    np.testing.assert_array_equal(first[:, 3:], rotated[:, 3:])
    np.testing.assert_array_equal(first[1, 3:], [2, -3, 5])
    np.testing.assert_array_equal(first[1, 3:], -first[2, 3:])
    assert not np.array_equal(first[1, :3], rotated[1, :3])
    np.testing.assert_array_equal(weld[:, 3:], 0)
    np.testing.assert_array_equal(weld[1, :3], -weld[2, :3])
    assert weld[1, :3].any()


@pytest.mark.simulator
@pytest.mark.parametrize("fault", ["missing_weld_rotation", "swapped_endpoints"])
def test_reject_fault(packet, fault):
    model, fields, _ = restore(packet, 4)
    if fault == "missing_weld_rotation":
        from neuron_sim.runtime.layout_constraint import make_constraint_layout

        family = next(f for f in make_constraint_layout(model).families if f.name == "equality_weld")
        fields[0][:, family.rows.start + 3:family.rows.stop] = 0
    actual, _, _ = execute(model, fields, "nki", None)
    if fault == "swapped_endpoints":
        actual = actual[:, [0, 2, 1]]
    with pytest.raises(AssertionError, match=r"^cfrc_ext: .+ > .+"):
        check(actual, np.load(packet / "cfrc_ext.npy", allow_pickle=False)[:4])


def compare(model, states, dtype):
    for state in states:
        assert state.ncon == 0 and not state.xfrc_applied.any() and not state.qfrc_applied.any()
        mujoco.mj_rnePostConstraint(model, state)
    expected = np.stack([state.cfrc_ext for state in states])
    static = put_model(model)
    batch = put_data(model, states, static, dtype)
    result = equality_body_force(static, batch.efc_force, batch.xpos, batch.xquat, batch.subtree_com)
    testing.assert_fields({"cfrc_ext": result}, {"cfrc_ext": expected}, "rne_postconstraint", dtype=dtype)
    return result


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("sites", [False, True])
def test_rotating_parent(dtype, sites):
    ends = 'site1="tip" site2="base"' if sites else 'body1="slider" body2="parent" anchor="1 0 0"'
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody><body name="parent" mocap="true">
        <geom size=".2" contype="0" conaffinity="0"/><site name="base" pos="1 0 0"/>
        <body name="slider"><joint type="slide" axis="0 0 1"/><geom size=".1"/>
        <site name="tip" pos="1 0 0"/></body></body></worldbody>
        <equality><connect {ends}/></equality></mujoco>''')
    states = []
    for quat in ([1, 0, 0, 0], [0, 0, 0, 1]):
        state = mujoco.MjData(model)
        state.qpos[:] = .125
        state.mocap_quat[0] = quat
        mujoco.mj_forward(model, state)
        states.append(state)
    np.testing.assert_array_equal(states[0].efc_force, states[1].efc_force)
    result = compare(model, states, dtype)
    slider = model.body("slider").id
    np.testing.assert_array_equal(result, np.stack([state.cfrc_ext for state in states]).astype(dtype))
    assert result[0, slider, 1] != 0
    np.testing.assert_array_equal(result[0, slider, :3], -result[1, slider, :3])
    np.testing.assert_array_equal(result[:, slider, 3:], np.stack([s.efc_force for s in states]).astype(dtype))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("sites", [False, True])
@pytest.mark.parametrize("angular_only", [False, True])
def test_weld(dtype, sites, angular_only):
    ends = ('site1="first" site2="second"' if sites else
            'body1="left" body2="right" relpose=".5 -.25 .125 .5 -.5 .5 .5" anchor=".25 0 -.5"')
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>
        <body name="left" pos="1 2 3" quat=".5 .5 .5 -.5"><freejoint/><geom size=".1"/>
        <site name="first" pos="-.5 0 .25" quat="0 1 0 0"/></body>
        <body name="right" quat="0 0 1 0"><freejoint/><geom size=".1"/>
        <site name="second" pos=".125 .25 0" quat=".5 .5 -.5 .5"/></body></worldbody>
        <equality><weld {ends} torquescale="2.5"/><connect body1="left" anchor="0 1 0"/></equality></mujoco>''')
    state = mujoco.MjData(model)
    mujoco.mj_forward(model, state)
    linear = [0, 0, 0] if angular_only else [2, -3, 5]
    state.efc_force[state.efc_id == 0] = linear + [3, -1, 4]
    state.efc_force[state.efc_id == 1] = [0, 0, 0] if angular_only else [1, 2, 3]
    result = compare(model, [state], dtype)
    assert np.any(result[0, 1:, :3])
    np.testing.assert_array_equal(result[0], state.cfrc_ext.astype(dtype))
    if angular_only:
        np.testing.assert_array_equal(result[..., 3:], 0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_root_com_and_inactive_rows(dtype):
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
        <body><freejoint/><geom size=".1" mass="1"/>
        <body name="child" pos="2 0 0"><joint name="slide" type="slide" axis="0 0 1"/>
        <geom size=".1" mass="1"/></body></body></worldbody>
        <equality><joint joint1="slide"/><connect body1="child" anchor="0 0 0"/></equality></mujoco>''')
    states = []
    for active in (True, False):
        state = mujoco.MjData(model)
        state.eq_active[1] = active
        mujoco.mj_forward(model, state)
        state.efc_force[state.efc_id == 0] = 19
        if active:
            state.efc_force[state.efc_id == 1] = [0, 0, 2]
        states.append(state)
    result = compare(model, states, dtype)
    np.testing.assert_array_equal(result[0, model.body("child").id], [0, -2, 0, 0, 0, 2])
    np.testing.assert_array_equal(result[1], 0)
