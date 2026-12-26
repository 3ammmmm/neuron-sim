"""Save, restore, get_state and set_state: round trips are bitwise, misuse raises the package errors."""

import json

import numpy as np
import pytest

import neuron_sim as ns
from neuron_sim.errors import InvalidTypeError, StateError, UnknownNameError
from neuron_sim.state import State

PENDULUM = """
<mujoco>
  <option timestep="0.01"/>
  <worldbody>
    <body name="pole" pos="0 0 1">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="0.05"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.05" mass="1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""

FREE_BOX = """
<mujoco>
  <option timestep="0.01"/>
  <worldbody>
    <geom type="plane" size="2 2 0.1"/>
    <body name="box" pos="0 0 0.5">
      <freejoint name="root"/>
      <geom type="box" size="0.1 0.1 0.1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""

# The rigid integration state, in file order, for a Sim with no attached Options.
STATE_FIELDS = ("time", "qpos", "qvel", "act", "qacc_warmstart", "ctrl", "qfrc_applied", "xfrc_applied",
                "eq_active", "mocap_pos", "mocap_quat")
TRAJECTORY = ("qpos", "qvel", "time")
DEVICES = ["cpu", pytest.param("simulator", marks=pytest.mark.simulator)]


def _pendulum(nenv=4, device="cpu", dtype=np.float32):
    """A batch of pendulums, each started at a different angle so rows are told apart."""
    sim = ns.Sim(PENDULUM, nenv=nenv, device=device, dtype=dtype)
    angles = (0.3 + 0.1 * np.arange(nenv)).astype(sim.dtype)[:, None]
    sim.write(qpos=angles)
    return sim


def _assert_bitwise(actual, expected, rows=slice(None)):
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        got = actual[name][rows]
        want = value[rows]
        assert got.dtype == want.dtype and got.shape == want.shape, name
        assert got.tobytes() == want.tobytes(), name


def _differs(first, second):
    return any(first[name].tobytes() != second[name].tobytes() for name in first)


def _file_round_trip(path, device, nenv=4):
    sim = _pendulum(nenv, device)
    sim.step(20)
    sim.save(path)
    sim.step(30)
    first = sim.read(*TRAJECTORY)
    sim.restore(path)
    sim.step(30)
    second = sim.read(*TRAJECTORY)
    _assert_bitwise(second, first)


def _memory_round_trip(device, nenv=4):
    sim = _pendulum(nenv, device)
    sim.step(20)
    state = sim.get_state()
    sim.step(30)
    first = sim.read(*TRAJECTORY)
    sim.set_state(state)
    sim.step(30)
    second = sim.read(*TRAJECTORY)
    _assert_bitwise(second, first)


@pytest.mark.parametrize("device", DEVICES)
def test_save_restore_round_trip_is_bitwise(tmp_path, device):
    _file_round_trip(tmp_path / "state.bin", device, nenv=2 if device == "simulator" else 4)


@pytest.mark.parametrize("device", DEVICES)
def test_get_set_state_round_trip_is_bitwise(device):
    _memory_round_trip(device, nenv=2 if device == "simulator" else 4)


@pytest.mark.chip
def test_round_trips_on_trainium(tmp_path):
    _file_round_trip(tmp_path / "state.bin", "trainium")
    _memory_round_trip("trainium")


def test_restore_returns_to_the_saved_state(tmp_path):
    sim = _pendulum()
    sim.step(20)
    saved = sim.read(*TRAJECTORY)
    path = tmp_path / "state.bin"
    sim.save(path)
    sim.step(30)
    assert _differs(sim.read(*TRAJECTORY), saved)
    sim.restore(path)
    _assert_bitwise(sim.read(*TRAJECTORY), saved)


def test_state_arrays_match_read_and_are_read_only():
    sim = _pendulum()
    sim.step(5)
    expected = sim.read(*STATE_FIELDS)
    state = sim.get_state()
    assert isinstance(state, State)
    assert state.nenv == sim.nenv == 4
    assert state.fields == STATE_FIELDS
    assert repr(state) == f"State(nenv=4, fields={len(STATE_FIELDS)})"
    _assert_bitwise(dict(state.arrays), expected)
    np.testing.assert_array_equal(state.arrays["qpos"], expected["qpos"], strict=True)
    for name in STATE_FIELDS:
        array = state[name]
        assert array is state.arrays[name]
        assert not array.flags.writeable
    with pytest.raises(ValueError):
        state.arrays["qpos"][0] = 0
    with pytest.raises(TypeError):
        state.arrays["qpos"] = expected["qpos"]
    sim.step(5)
    _assert_bitwise(dict(state.arrays), expected)


def test_state_field_lookup():
    state = _pendulum().get_state()
    assert "qpos" in state and "nope" not in state and 3 not in state
    assert list(state) == list(STATE_FIELDS)
    with pytest.raises(UnknownNameError, match="qpos") as info:
        state["qpso"]
    assert isinstance(info.value, KeyError)


def test_bytes_and_files_hold_the_same_payload(tmp_path):
    sim = _pendulum()
    sim.step(7)
    state = sim.get_state()
    payload = state.to_bytes()
    assert isinstance(payload, bytes)
    assert State.from_bytes(payload).to_bytes() == payload
    assert State.from_bytes(bytearray(payload)).to_bytes() == payload
    assert State.from_bytes(memoryview(payload)).to_bytes() == payload

    written = tmp_path / "from_state.bin"
    state.save(written)
    assert written.read_bytes() == payload
    assert State.load(written).to_bytes() == payload
    assert State.load(str(written)).to_bytes() == payload

    saved = tmp_path / "from_sim.bin"
    sim.save(saved)
    assert saved.read_bytes() == payload
    assert State.load(saved).to_bytes() == payload


def test_a_file_written_by_state_save_restores(tmp_path):
    sim = _pendulum()
    sim.step(7)
    expected = sim.read(*TRAJECTORY)
    path = tmp_path / "state.bin"
    sim.get_state().save(path)
    sim.step(10)
    sim.restore(path)
    _assert_bitwise(sim.read(*TRAJECTORY), expected)


def test_restoring_another_model_raises_state_error(tmp_path):
    path = tmp_path / "pendulum.bin"
    _pendulum().save(path)
    state = State.load(path)

    other = ns.Sim(FREE_BOX, nenv=4, device="cpu")
    before = other.read(*TRAJECTORY)
    with pytest.raises(StateError, match="same model") as info:
        other.restore(path)
    assert isinstance(info.value, ValueError)
    with pytest.raises(StateError, match="same model"):
        other.set_state(state)
    _assert_bitwise(other.read(*TRAJECTORY), before)


def test_restoring_another_dtype_raises_state_error(tmp_path):
    path = tmp_path / "float32.bin"
    _pendulum().save(path)
    wide = _pendulum(dtype=np.float64)
    with pytest.raises(StateError, match="same dtype"):
        wide.restore(path)


def test_restore_of_a_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        _pendulum().restore(tmp_path / "missing.bin")
    with pytest.raises(FileNotFoundError):
        State.load(tmp_path / "missing.bin")


def test_restore_of_a_file_that_is_not_a_state_raises_state_error(tmp_path):
    path = tmp_path / "garbage.bin"
    path.write_bytes(b"this is not a state\nat all")
    with pytest.raises(StateError):
        _pendulum().restore(path)


def test_set_state_takes_only_a_state():
    sim = _pendulum()
    with pytest.raises(InvalidTypeError, match="get_state") as info:
        sim.set_state({"qpos": np.zeros((4, 1), np.float32)})
    assert isinstance(info.value, TypeError)
    with pytest.raises(InvalidTypeError):
        sim.set_state(sim.get_state().to_bytes())


def test_from_bytes_takes_only_bytes():
    with pytest.raises(InvalidTypeError) as info:
        State.from_bytes("not bytes")
    assert isinstance(info.value, TypeError)


def _edit_header(payload, **changes):
    line, _, rest = payload.partition(b"\n")
    header = json.loads(line)
    header.update(changes)
    return json.dumps(header).encode() + b"\n" + rest


def _flip_first_array_byte(payload):
    start = payload.index(b"\n") + 1
    return payload[:start] + bytes([payload[start] ^ 1]) + payload[start + 1:]


def _first_field(payload, **changes):
    line, _, _ = payload.partition(b"\n")
    fields = json.loads(line)["fields"]
    fields[0] = {**fields[0], **changes}
    return _edit_header(payload, fields=fields)


DAMAGE = {
    "empty": lambda payload: b"",
    "no header line": lambda payload: b"garbage",
    "not json": lambda payload: b"{not json\n" + payload,
    "not utf-8": lambda payload: b"\xff\xfe\n" + payload,
    "header is a list": lambda payload: b"[]\n" + payload.partition(b"\n")[2],
    "truncated": lambda payload: payload[:-1],
    "extra byte": lambda payload: payload + b"\0",
    "flipped array byte": _flip_first_array_byte,
    "flipped digest byte": lambda payload: payload[:-1] + bytes([payload[-1] ^ 1]),
    "unknown version": lambda payload: _edit_header(payload, version=99),
    "negative nenv": lambda payload: _edit_header(payload, nenv=-1),
    "boolean nenv": lambda payload: _edit_header(payload, nenv=True),
    "other nenv": lambda payload: _edit_header(payload, nenv=5),
    "no fields": lambda payload: _edit_header(payload, fields=[]),
    "no model digest": lambda payload: _edit_header(payload, model=None),
    "object dtype": lambda payload: _first_field(payload, dtype="O"),
    "missing dtype": lambda payload: _first_field(payload, dtype=None),
    "bad shape": lambda payload: _first_field(payload, shape="4"),
    "negative size": lambda payload: _first_field(payload, shape=[4, -1]),
    "duplicate field": lambda payload: _first_field(payload, name="qpos"),
}


@pytest.mark.parametrize("damage", list(DAMAGE.values()), ids=list(DAMAGE))
def test_malformed_bytes_raise_state_error(damage):
    payload = _pendulum().get_state().to_bytes()
    with pytest.raises(StateError, match="not a neuron_sim state file") as info:
        State.from_bytes(damage(payload))
    assert isinstance(info.value, ValueError)


@pytest.mark.parametrize("via", ["file", "memory"])
def test_selected_restores_only_the_masked_rows(tmp_path, via):
    sim = _pendulum(nenv=4)
    sim.step(10)
    saved = sim.read(*TRAJECTORY)
    path = tmp_path / "state.bin"
    sim.save(path)
    state = State.load(path)
    sim.step(15)
    moved = sim.read(*TRAJECTORY)
    assert _differs(moved, saved)

    mask = np.array([True, False, True, False])
    if via == "file":
        sim.restore(path, selected=mask)
    else:
        sim.set_state(state, selected=mask)
    after = sim.read(*TRAJECTORY)
    _assert_bitwise(after, saved, rows=mask)
    _assert_bitwise(after, moved, rows=~mask)

    sim.step(15)
    _assert_bitwise(sim.read(*TRAJECTORY), moved, rows=mask)


def test_selected_must_be_a_boolean_row_mask(tmp_path):
    sim = _pendulum(nenv=4)
    path = tmp_path / "state.bin"
    sim.save(path)
    with pytest.raises(StateError, match="selected"):
        sim.restore(path, selected=np.array([True, False]))
    with pytest.raises(StateError, match="selected"):
        sim.restore(path, selected=np.array([1, 0, 1, 0]))


def test_labels_map_rows_by_identity(tmp_path):
    sim = _pendulum(nenv=3)
    sim.step(5)
    saved = sim.read(*TRAJECTORY)
    assert saved["qpos"][0].tobytes() != saved["qpos"][2].tobytes()
    path = tmp_path / "state.bin"
    sim.save(path, labels=[10, 11, 12])
    sim.step(5)

    sim.restore(path, labels=[12, 11, 10])
    permuted = {name: value[[2, 1, 0]] for name, value in saved.items()}
    _assert_bitwise(sim.read(*TRAJECTORY), permuted)

    sim.restore(path, labels=np.array([10, 11, 12]))
    _assert_bitwise(sim.read(*TRAJECTORY), saved)


def test_label_errors_raise_state_error(tmp_path):
    sim = _pendulum(nenv=3)
    path = tmp_path / "state.bin"
    with pytest.raises(StateError, match="labels"):
        sim.save(path, labels=[1, 1, 2])
    with pytest.raises(StateError, match="labels"):
        sim.save(path, labels=[1, 2])
    with pytest.raises(StateError, match="labels"):
        sim.save(path, labels=[-1, 0, 1])

    sim.save(path, labels=[10, 11, 12])
    before = sim.read(*TRAJECTORY)
    with pytest.raises(StateError, match="labels"):
        sim.restore(path, labels=[10, 11, 13])
    with pytest.raises(StateError, match="labels"):
        sim.restore(path)  # positional identities 0, 1, 2 are not in the file
    _assert_bitwise(sim.read(*TRAJECTORY), before)


def test_state_is_a_public_name():
    assert ns.State is State


# Version 3 files: the structure record, older versions, remap through the state functions, and load.

TWO_LINKS = """
<mujoco>
  <option timestep="0.01"/>
  <worldbody>
    {bodies}
  </worldbody>
  <actuator>{motors}</actuator>
</mujoco>
"""
_LINKS = ('<body name="left" pos="0 0 1"><joint name="swing" type="hinge" axis="0 1 0" damping="0.05"/>'
          '<geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.05" mass="1" contype="0" conaffinity="0"/></body>',
          '<body name="right" pos="1 0 0"><joint name="slide" type="slide" axis="1 0 0" damping="0.1"/>'
          '<geom type="box" size="0.1 0.1 0.1" mass="2" contype="0" conaffinity="0"/></body>')
_MOTORS = ('<motor name="turn" joint="swing"/>', '<motor name="push" joint="slide"/>')


def _two_links(swap=False, nenv=3):
    """Two jointed bodies and two motors; ``swap`` reverses the order of both pairs."""
    def pair(items):
        return "".join(items[::-1] if swap else items)

    sim = ns.Sim(TWO_LINKS.format(bodies=pair(_LINKS), motors=pair(_MOTORS)), nenv=nenv, device="cpu")
    values = (0.1 + np.arange(2 * nenv).reshape(nenv, 2) / 8).astype(sim.dtype)
    sim.write(qpos=values, qvel=-values, ctrl=values / 2)
    sim.step(5)
    return sim


def _header(payload):
    return json.loads(payload.partition(b"\n")[0])


def test_files_are_version_3_with_a_structure_record(tmp_path):
    sim = _pendulum()
    path = tmp_path / "state.bin"
    sim.save(path)
    header = _header(path.read_bytes())
    assert header["version"] == 3
    assert isinstance(header["structure"], dict)
    assert header["structure"]["kinds"]["jnt"]["labels"] == ["hinge"]
    assert header["structure"]["kinds"]["body"]["labels"] == ["world", "pole"]
    assert _header(sim.get_state().to_bytes())["version"] == 3
    assert State.load(path).fields == STATE_FIELDS


@pytest.mark.parametrize("labels", [None, [5, 6, 7, 8]], ids=["version 1", "version 2"])
def test_older_versions_still_load_and_restore(tmp_path, labels):
    from neuron_sim.io.checkpoint.checkpoint_step_extension import save_state

    sim = _pendulum()
    sim.step(4)
    expected = sim.read(*TRAJECTORY)
    path = tmp_path / "old.bin"
    save_state(sim, path, env_ids=labels)
    assert _header(path.read_bytes())["version"] == (1 if labels is None else 2)
    state = State.load(path)
    assert state.nenv == 4 and state.fields == STATE_FIELDS
    sim.step(6)
    sim.restore(path, labels=labels)
    _assert_bitwise(sim.read(*TRAJECTORY), expected)
    sim.step(6)
    sim.set_state(state, labels=labels)
    _assert_bitwise(sim.read(*TRAJECTORY), expected)


VERSION_DAMAGE = {
    "version 2 with a structure record": lambda payload: _edit_header(payload, version=2),
    "version 1 with a structure record": lambda payload: _edit_header(payload, version=1),
    "version 3 without a structure record": lambda payload: _edit_header(payload, structure=None),
    "structure record is a list": lambda payload: _edit_header(payload, structure=[]),
    "edited structure record": lambda payload: _edit_header(
        payload, structure={**_header(payload)["structure"], "axes": {}}),
}


@pytest.mark.parametrize("damage", list(VERSION_DAMAGE.values()), ids=list(VERSION_DAMAGE))
def test_malformed_version_3_bytes_raise_state_error(damage):
    payload = _pendulum().get_state().to_bytes()
    with pytest.raises(StateError, match="not a neuron_sim state file"):
        State.from_bytes(damage(payload))


def test_restore_remap_into_a_reordered_model(tmp_path):
    from neuron_sim.state import restore, set_state

    source = _two_links()
    saved = source.read("qpos", "qvel", "ctrl", "time")
    path = tmp_path / "links.bin"
    source.save(path)
    state = source.get_state()
    swapped = [1, 0]

    target = _two_links(swap=True)
    with pytest.raises(StateError, match="same model"):
        target.restore(path)
    restore(target, path, remap=True)
    restored = target.read("qpos", "qvel", "ctrl", "time")
    _assert_bitwise({name: value[:, swapped] if value.ndim == 2 else value for name, value in restored.items()},
                    saved)

    other = _two_links(swap=True)
    set_state(other, state, remap=True)
    _assert_bitwise(other.read("qpos", "qvel", "ctrl", "time"), restored)


def test_remap_errors_raise_state_error(tmp_path):
    from neuron_sim.state import restore

    path = tmp_path / "links.bin"
    _two_links().save(path)
    target = _pendulum(nenv=3)
    before = target.read(*TRAJECTORY)
    with pytest.raises(StateError, match="remap=True needs") as info:
        restore(target, path, remap=True)
    assert isinstance(info.value, ValueError)
    _assert_bitwise(target.read(*TRAJECTORY), before)
    with pytest.raises(InvalidTypeError, match="remap"):
        restore(target, path, remap="yes")


def test_load_returns_a_new_sim_with_the_saved_state(tmp_path):
    from neuron_sim.state import load

    sim = _pendulum()
    sim.step(9)
    saved = sim.read(*TRAJECTORY)
    path = tmp_path / "state.bin"
    sim.save(path)
    sim.step(11)
    moved = sim.read(*TRAJECTORY)

    branch = load(path, like=sim)
    assert isinstance(branch, ns.Sim) and branch is not sim
    assert (branch.nenv, branch.dtype) == (sim.nenv, sim.dtype)
    _assert_bitwise(branch.read(*TRAJECTORY), saved)
    _assert_bitwise(sim.read(*TRAJECTORY), moved)

    branch.step(11)
    _assert_bitwise(branch.read(*TRAJECTORY), moved)
    branch.step(3)
    _assert_bitwise(sim.read(*TRAJECTORY), moved)


def test_load_needs_a_sim(tmp_path):
    from neuron_sim.state import load

    path = tmp_path / "state.bin"
    _pendulum().save(path)
    with pytest.raises(InvalidTypeError, match="like") as info:
        load(path, like="not a sim")
    assert isinstance(info.value, TypeError)
    with pytest.raises(TypeError):
        load(path)
