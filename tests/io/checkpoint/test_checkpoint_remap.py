"""Version 3 checkpoints: the structure record, restores into a re-ordered model, and every refusal."""

import json
from hashlib import sha256

import numpy as np
import pytest

from neuron_sim.io.archive.archive_model_compat import describe_structure
from neuron_sim.io.checkpoint.checkpoint_step_extension import restore_state, save_state
from neuron_sim.io.checkpoint.state_archive import STATE_FIELDS
from neuron_sim.runtime.step_extension import enable, read_state
from neuron_sim.sim import Sim
from tests.runtime.test_step_extension_behaviour import ADVANCE
from tests.runtime.test_step_extension_behaviour import implementations as implementations

_ARM = ('<body name="arm" pos="0 0 1"><joint name="hinge" type="hinge" axis="0 1 0" damping="0.1"/>'
        '<geom type="capsule" fromto="0 0 0 0 0 -0.4" size="0.05" mass="1" contype="0" conaffinity="0"/></body>')
_CART = ('<body name="cart" pos="1 0 0"><joint name="rail" type="slide" axis="1 0 0" damping="0.2"/>'
         '<geom type="box" size="0.1 0.1 0.1" mass="2" contype="0" conaffinity="0"/></body>')
_MOCAP = ('<body name="near" mocap="true" pos="0 1 0"/>', '<body name="far" mocap="true" pos="0 2 0"/>')
_MOTORS = ('<motor name="push" joint="rail" gear="2"/>', '<motor name="turn" joint="hinge"/>')
_LINKS = ('<joint name="pin" joint1="hinge"/>', '<joint name="lock" joint1="rail"/>')


def _xml(swap=False, timestep="0.01", rename=None):
    """Two jointed bodies, two mocap bodies, two motors and two equalities; ``swap`` reverses each pair."""
    def pair(items):
        return "".join(items[::-1] if swap else items)

    text = (f'<mujoco><option timestep="{timestep}"/><worldbody>{pair((_ARM, _CART))}{pair(_MOCAP)}</worldbody>'
            f'<actuator>{pair(_MOTORS)}</actuator><equality>{pair(_LINKS)}</equality></mujoco>')
    if rename:
        text = text.replace(*rename)
    return text


# Column of each named element in the plain and in the swapped model.
QPOS = {"plain": {"hinge": 0, "rail": 1}, "swapped": {"hinge": 1, "rail": 0}}
CTRL = {"plain": {"push": 0, "turn": 1}, "swapped": {"push": 1, "turn": 0}}
MOCAP = {"plain": {"near": 0, "far": 1}, "swapped": {"near": 1, "far": 0}}
EQ = {"plain": {"pin": 0, "lock": 1}, "swapped": {"pin": 1, "lock": 0}}
BODY = {"plain": {"arm": 1, "cart": 2, "near": 3, "far": 4}, "swapped": {"arm": 2, "cart": 1, "near": 4, "far": 3}}
COLUMNS = {
    "qpos": QPOS, "qvel": QPOS, "qacc_warmstart": QPOS, "qfrc_applied": QPOS, "ctrl": CTRL, "eq_active": EQ,
    "xfrc_applied": BODY, "mocap_pos": MOCAP, "mocap_quat": MOCAP,
}
DEVICES = ["cpu", pytest.param("simulator", marks=pytest.mark.simulator)]


def _filled(shape, start, dtype):
    """Distinct values for every entry, so a misplaced column or row shows."""
    return (start + np.arange(np.prod(shape)).reshape(shape) / 16).astype(dtype)


def _source(nenv=3, device="cpu", swap=False):
    """A batch whose rows and columns all hold different values, stepped so the warm start is set too."""
    sim = Sim(_xml(swap), nenv, device)
    dtype = sim.dtype
    sim.write(qpos=_filled((nenv, 2), 0.1, dtype), qvel=_filled((nenv, 2), -0.2, dtype),
              ctrl=_filled((nenv, 2), 0.3, dtype), qfrc_applied=_filled((nenv, 2), -0.05, dtype),
              xfrc_applied=_filled((nenv, 5, 6), 0.01, dtype), mocap_pos=_filled((nenv, 2, 3), 0.5, dtype))
    if sim._adapter is None:
        sim._data.eq_active[:] = np.arange(2 * nenv).reshape(nenv, 2) % 3 == 0
    sim.step(3)
    return sim


def _state(sim):
    return sim.read(*STATE_FIELDS)


def _assert_mapped(actual, saved, source="plain", target="swapped"):
    """Every named column of ``actual`` equals, bit for bit, the same name's column of ``saved``."""
    np.testing.assert_array_equal(actual["time"], saved["time"], strict=True)
    for field, columns in COLUMNS.items():
        assert actual[field].dtype == saved[field].dtype, field
        for name in columns[source]:
            got = actual[field][:, columns[target][name]]
            want = saved[field][:, columns[source][name]]
            assert got.tobytes() == want.tobytes(), (field, name)


def _header(path):
    return json.loads(path.read_bytes().partition(b"\n")[0])


@pytest.mark.parametrize("device", DEVICES)
def test_remap_into_reordered_model(tmp_path, device):
    path = tmp_path / "plain"
    source = _source(device=device)
    saved = _state(source)
    save_state(source, path, structure=True)
    target = Sim(_xml(swap=True), 3, device)
    restore_state(target, path, remap=True)
    _assert_mapped(_state(target), saved)


def test_remap_then_step_follows_the_source(tmp_path):
    path = tmp_path / "plain"
    source = _source()
    save_state(source, path, structure=True)
    target = Sim(_xml(swap=True), 3)
    restore_state(target, path, remap=True)
    source.step(10)
    target.step(10)
    expected, actual = source.read("qpos", "qvel"), target.read("qpos", "qvel")
    for field in ("qpos", "qvel"):
        for name, column in QPOS["plain"].items():
            np.testing.assert_allclose(actual[field][:, QPOS["swapped"][name]], expected[field][:, column],
                                       rtol=1e-4, atol=1e-5)


def test_remap_is_symmetric(tmp_path):
    path = tmp_path / "swapped"
    source = _source(swap=True)
    saved = _state(source)
    save_state(source, path, structure=True)
    target = Sim(_xml(), 3)
    restore_state(target, path, remap=True)
    _assert_mapped(_state(target), saved, source="swapped", target="plain")


def test_remap_keeps_labels_and_selected(tmp_path):
    path = tmp_path / "labelled"
    source = _source()
    saved = _state(source)
    save_state(source, path, env_ids=[10, 11, 12], structure=True)
    target = Sim(_xml(swap=True), 3)
    before = _state(target)
    mask = np.array([True, False, True])
    restore_state(target, path, env_ids=[12, 11, 10], selected=mask, remap=True)
    after = _state(target)
    # Target rows 0 and 2 carry labels 12 and 10: the saved rows 2 and 0. Row 1 is not selected.
    _assert_mapped({name: value[[0, 2]] for name, value in after.items()},
                   {name: value[[2, 0]] for name, value in saved.items()})
    for name, value in before.items():
        assert after[name][1].tobytes() == value[1].tobytes(), name


def test_physics_only_change_restores_directly(tmp_path):
    path = tmp_path / "plain"
    source = _source()
    saved = _state(source)
    save_state(source, path, structure=True)
    target = Sim(_xml(timestep="0.02"), 3)
    with pytest.raises(ValueError, match="incompatible archive header"):
        restore_state(target, path)
    restore_state(target, path, remap=True)
    _assert_mapped(_state(target), saved, source="plain", target="plain")


def test_same_model_ignores_remap(tmp_path):
    path = tmp_path / "plain"
    source = _source()
    save_state(source, path, structure=True)
    source.step(5)
    plain, remapped = Sim(_xml(), 3), Sim(_xml(), 3)
    restore_state(plain, path)
    restore_state(remapped, path, remap=True)
    for name, value in _state(plain).items():
        assert _state(remapped)[name].tobytes() == value.tobytes(), name


def test_without_remap_a_reordered_model_is_refused(tmp_path):
    path = tmp_path / "plain"
    save_state(_source(), path, structure=True)
    target = Sim(_xml(swap=True), 3)
    before = _state(target)
    with pytest.raises(ValueError, match="incompatible archive header"):
        restore_state(target, path)
    for name, value in _state(target).items():
        assert value.tobytes() == before[name].tobytes(), name


def test_file_without_structure_is_refused(tmp_path):
    path = tmp_path / "old"
    save_state(_source(), path, env_ids=[0, 1, 2])
    assert _header(path)["version"] == 2
    with pytest.raises(ValueError, match="no structure record") as info:
        restore_state(Sim(_xml(swap=True), 3), path, remap=True)
    assert info.value.remap


def test_renamed_element_is_refused(tmp_path):
    path = tmp_path / "plain"
    save_state(_source(), path, structure=True)
    target = Sim(_xml(swap=True, rename=('name="cart"', 'name="trolley"')), 3)
    before = _state(target)
    with pytest.raises(ValueError, match="does not match this model: body 'trolley', identity") as info:
        restore_state(target, path, remap=True)
    assert info.value.remap
    for name, value in _state(target).items():
        assert value.tobytes() == before[name].tobytes(), name


def test_changed_connection_is_refused(tmp_path):
    path = tmp_path / "plain"
    save_state(_source(), path, structure=True)
    target = Sim(_xml(swap=True, rename=('name="push" joint="rail"', 'name="push" joint="hinge"')), 3)
    with pytest.raises(ValueError, match="actuator 'push', actuator_trnid"):
        restore_state(target, path, remap=True)


def test_topic_state_in_the_file_is_refused(tmp_path):
    path = tmp_path / "extended"
    source = _source()
    enable(source, ADVANCE)
    save_state(source, path, structure=True)
    assert "memory" in [field["name"] for field in _header(path)["fields"]]
    with pytest.raises(ValueError, match="topic state") as info:
        restore_state(Sim(_xml(swap=True), 3), path, remap=True)
    assert info.value.remap


def test_topic_state_in_the_sim_is_refused(tmp_path):
    path = tmp_path / "plain"
    save_state(_source(), path, structure=True)
    target = Sim(_xml(swap=True), 3)
    enable(target, ADVANCE)
    memory = read_state(target)["memory"]
    with pytest.raises(ValueError, match="topic state"):
        restore_state(target, path, remap=True)
    np.testing.assert_array_equal(read_state(target)["memory"], memory, strict=True)


def test_other_precision_is_refused(tmp_path):
    path = tmp_path / "plain"
    save_state(_source(), path, structure=True)
    with pytest.raises(ValueError, match="incompatible archive header"):
        restore_state(Sim(_xml(swap=True), 3, dtype=np.float64), path, remap=True)


def test_version_3_header(tmp_path):
    path = tmp_path / "plain"
    source = _source()
    save_state(source, path, structure=True)
    header = _header(path)
    assert header["version"] == 3
    assert list(header) == ["version", "model", "nenv", "fields", "extensions", "env_ids", "structure"]
    assert header["extensions"] == [] and header["env_ids"] is None
    assert header["structure"] == json.loads(json.dumps(describe_structure(source._model)))
    payload = path.read_bytes()
    assert sha256(payload[:-32]).digest() == payload[-32:]


def test_without_structure_the_format_is_unchanged(tmp_path):
    source = _source()
    plain, labelled = tmp_path / "plain", tmp_path / "labelled"
    save_state(source, plain)
    save_state(source, labelled, env_ids=[4, 5, 6])
    assert _header(plain)["version"] == 1 and "structure" not in _header(plain)
    assert _header(labelled)["version"] == 2 and "structure" not in _header(labelled)
    payload = plain.read_bytes()
    body = payload[payload.index(b"\n") + 1:-32]
    assert sha256(body).digest() == payload[-32:]


@pytest.mark.parametrize("ids", [None, [7, 8, 9]])
def test_version_3_restores_without_remap(tmp_path, ids):
    path = tmp_path / "plain"
    source = _source()
    saved = _state(source)
    save_state(source, path, env_ids=ids, structure=True)
    target = Sim(_xml(), 3)
    restore_state(target, path, env_ids=ids)
    for name, value in saved.items():
        assert _state(target)[name].tobytes() == value.tobytes(), name


def test_version_3_with_topic_state_restores_without_remap(tmp_path):
    path = tmp_path / "extended"
    source = _source()
    enable(source, ADVANCE, memory=np.full((3, 2), 0.5, source.dtype))
    save_state(source, path, structure=True)
    target = Sim(_xml(), 3)
    enable(target, ADVANCE)
    restore_state(target, path)
    np.testing.assert_array_equal(read_state(target)["memory"], read_state(source)["memory"], strict=True)


def test_structure_record_is_covered_by_the_digest(tmp_path):
    path = tmp_path / "plain"
    save_state(_source(), path, structure=True)
    line, _, rest = path.read_bytes().partition(b"\n")
    header = json.loads(line)
    header["structure"]["kinds"]["jnt"]["labels"][0] = "elbow"
    path.write_bytes(json.dumps(header).encode() + b"\n" + rest)
    for remap in (False, True):
        with pytest.raises(ValueError, match="corrupt archive payload"):
            restore_state(Sim(_xml(), 3), path, remap=remap)


def test_version_3_without_structure_is_invalid(tmp_path):
    path = tmp_path / "plain"
    save_state(_source(), path, structure=True)
    line, _, rest = path.read_bytes().partition(b"\n")
    header = json.loads(line)
    del header["structure"]
    path.write_bytes(json.dumps(header).encode() + b"\n" + rest)
    with pytest.raises(ValueError, match="invalid archive header"):
        restore_state(Sim(_xml(), 3), path)
