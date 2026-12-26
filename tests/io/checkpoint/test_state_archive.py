"""Integration archives: bitwise state, real forward, and uninterrupted trajectories."""

import json
import threading
from dataclasses import dataclass, replace
from hashlib import sha256

import mujoco
import numpy as np
import pytest

import neuron_sim
from neuron_sim import randomize
from neuron_sim.sim import Sim
from neuron_sim.io.checkpoint import checkpoint_step_extension, state_archive
from neuron_sim.io.checkpoint.state_archive import restore_state, save_state

BOX = str(neuron_sim.asset("boxstack/boxstack.xml"))
PENDULA = str(neuron_sim.asset("pendula/pendula.xml"))
FILTER = """<mujoco>
  <option><flag constraint="disable"/></option>
  <worldbody>
    <body mocap="true"/>
    <body><joint type="slide" name="slide"/><geom type="sphere" size=".1" mass="2"/></body>
  </worldbody>
  <equality><joint joint1="slide"/></equality>
  <actuator><general joint="slide" dyntype="filter" dynprm=".05"/></actuator>
</mujoco>"""
INTEGRATION = ("time", "qpos", "qvel", "act", "qacc_warmstart", "ctrl", "qfrc_applied",
               "xfrc_applied", "eq_active", "mocap_pos", "mocap_quat")


def _new(source, count, dtype):
    if source == PENDULA:
        source = mujoco.MjModel.from_xml_path(source)
        source.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
    return Sim(source, count, dtype=dtype)


def _advanced(source, dtype, count):
    sim = _new(source, count, dtype)
    rows = np.random.default_rng(19).permutation(count).astype(dtype) + 1
    inputs = sim.read("qvel", "ctrl", "qfrc_applied", "xfrc_applied", "mocap_pos", "mocap_quat")
    inputs["qvel"][:, 0] = rows * .001
    inputs["qfrc_applied"][:, 0] = rows * .002
    inputs["xfrc_applied"][:, -1, 2] = rows * .003
    if source != BOX:
        inputs["ctrl"][:, 0] = rows * .01
    if source == FILTER:
        inputs["mocap_pos"][:, 0, 1] = rows
        inputs["mocap_quat"][:, 0] = [0, 1, 0, 0]
        sim._data.eq_active[::2] = False
    sim.write(time=rows / 8, **inputs)
    sim.step(10 if source == BOX else 3)
    return sim


def _exact(sim, expected):
    actual = sim.read(*expected)
    for name, value in expected.items():
        assert actual[name].shape == value.shape and actual[name].dtype == value.dtype, name
        assert actual[name].tobytes() == value.tobytes(), name


def _compare(runner, model, segment, sim, expected, steps=None):
    table = runner.metrics.Tolerances.load().for_model(model)
    for name, value in sim.read(*expected).items():
        limits = table.lookup(segment, name, value.dtype.name, steps)
        result = runner.metrics.check_array(name, value, expected[name].astype(np.float64), *limits, value.dtype)
        assert result.ok, result.line()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("source,count", [(FILTER, 1), (FILTER, 7), (FILTER, 129), (BOX, 3), (PENDULA, 3)],
                         ids=["single", "mixed", "tail", "boxstack", "pendula"])
def test_resume(tmp_path, monkeypatch, source, count, dtype):
    from tests.support.mujoco_reference import runner

    live = _advanced(source, dtype, count)
    saved = live.read(*INTEGRATION)
    assert np.unique(saved["time"]).size == count and np.all(saved["time"] > 0)
    assert np.any(saved["qvel"]) and np.any(saved["qacc_warmstart"])
    if source == BOX:
        assert live._data.efc_active.any() and np.any(live._data.qfrc_constraint)
        model, segment = "boxstack", "step"
    else:
        assert np.any(saved["ctrl"]) and not live._data.ncon.any()
        if source == FILTER:
            assert saved["act"].size and np.all(saved["act"])
        model, segment = ("filter" if source == FILTER else "pendula"), "step_smooth"

    path = tmp_path / "state"
    save_state(live, path)
    resumed = _new(source, count, dtype)
    restore_state(resumed, path)
    _exact(resumed, saved)
    _exact(live, saved)
    if source == BOX:
        assert resumed._data.ncon.min() > 0 and resumed._data.efc_active.any()
        assert np.any(resumed._data.qfrc_constraint)
    else:
        assert not resumed._data.efc_active.any()
        if source == FILTER:
            np.testing.assert_array_equal(resumed._data.xpos[:, 2, 2], saved["qpos"][:, 0])

    for iteration in (1, 2, 3):
        live.step()
        resumed.step()
        assert np.all(resumed._data.time > saved["time"])
        expected = live.read(*runner.seglib.get(segment).writes)
        _compare(runner, model, segment, resumed, expected, iteration)
        forces = ("qacc", "qfrc_constraint") if source == BOX else ("qacc", "act_dot")
        _compare(runner, model, segment.replace("step", "forward"), resumed, live.read(*forces))


def test_archive_matches_c_integration_signature(tmp_path, monkeypatch):
    from tests.support.mujoco_reference import runner

    sim = _advanced(FILTER, np.float64, 3)
    sim._data.xfrc_applied[:, 0, 0] = -0.0
    path = tmp_path / "state"
    save_state(sim, path)
    line, raw = path.read_bytes().split(b"\n", 1)
    header = json.loads(line)
    assert header["nenv"] == 3 and header["version"] == 1
    assert sha256(raw[:-32]).digest() == raw[-32:]
    state = sim.read(*INTEGRATION)
    assert header["fields"] == [dict(name=name, dtype=value.dtype.str, shape=list(value.shape))
                                for name, value in state.items()]
    assert raw[:-32] == b"".join(value.tobytes() for value in state.values())
    restored = Sim(FILTER, 3, dtype=np.float64)
    restore_state(restored, path)
    _exact(restored, state)
    model = mujoco.MjModel.from_xml_string(FILTER)
    signature = mujoco.mjtState.mjSTATE_INTEGRATION
    references = []
    for env in range(3):
        data = mujoco.MjData(model)
        packed = np.concatenate([value[env].ravel() for value in state.values()])
        mujoco.mj_setState(model, data, packed, signature)
        for name in INTEGRATION:
            np.testing.assert_array_equal(getattr(data, name), state[name][env])
        mujoco.mj_step(model, data)
        expected = np.empty(mujoco.mj_stateSize(model, signature))
        mujoco.mj_getState(model, data, expected, signature)
        assert expected[0] == state["time"][env] + model.opt.timestep
        references.append(data)
    restored.step()
    fields = runner.seglib.get("step_smooth").writes
    expected = {name: np.stack([getattr(data, name) for data in references]) for name in fields}
    _compare(runner, "filter", "step_smooth", restored, expected)


def test_empty_batch(tmp_path):
    path = tmp_path / "empty"
    source = Sim(FILTER, 0)
    target = Sim(FILTER, 0)
    save_state(source, path)
    restore_state(target, path)
    _exact(target, source.read(*INTEGRATION))


@pytest.mark.parametrize("fault", ["time", "qacc_warmstart", "shape", "dtype", "extra", "version",
                                   "empty", "truncated", "trailing", "bitflip", "checksum"])
def test_invalid_archive_is_atomic(tmp_path, fault):
    path = tmp_path / "state"
    save_state(_advanced(FILTER, np.float32, 3), path)
    line, raw = path.read_bytes().split(b"\n", 1)
    header = json.loads(line)
    fields = header["fields"]
    if fault in ("time", "qacc_warmstart"):
        fields.remove(next(field for field in fields if field["name"] == fault))
    elif fault == "shape":
        fields[1]["shape"] = [1, 3]
    elif fault == "dtype":
        fields[1]["dtype"] = "<i4"
    elif fault == "extra":
        fields.append(fields[0])
    elif fault == "version":
        header["version"] += 1
    elif fault == "truncated":
        raw = raw[:-1]
    elif fault == "trailing":
        raw += b"!"
    elif fault in ("bitflip", "checksum"):
        damaged = bytearray(raw)
        damaged[0 if fault == "bitflip" else -1] ^= 1
        raw = bytes(damaged)
    path.write_bytes(b"" if fault == "empty" else json.dumps(header).encode() + b"\n" + raw)
    target = _advanced(FILTER, np.float32, 3)
    target.step()
    before = target.read(*target._fields)
    with pytest.raises(ValueError):
        restore_state(target, path)
    _exact(target, before)


@pytest.mark.parametrize("source,count,dtype", [
    (FILTER, 2, np.float32), (FILTER, 3, np.float64), (BOX, 3, np.float32),
    (FILTER.replace('mass="2"', 'mass="3"'), 3, np.float32),
    (FILTER.replace("<option>", '<option timestep=".01">'), 3, np.float32),
], ids=["nenv", "precision", "different-model", "same-shape-mass", "same-shape-option"])
def test_incompatible_target(tmp_path, source, count, dtype):
    path = tmp_path / "state"
    save_state(_advanced(FILTER, np.float32, 3), path)
    target = Sim(source, count, dtype=dtype)
    target.step()
    before = target.read(*target._fields)
    with pytest.raises(ValueError):
        restore_state(target, path)
    _exact(target, before)


def test_forward_failure_is_atomic(tmp_path, monkeypatch):
    path = tmp_path / "state"
    save_state(_advanced(FILTER, np.float32, 3), path)
    target = Sim(FILTER, 3)
    before = target.read(*target._fields)

    def fail(sim):
        sim._data.qpos[:] = -1
        raise RuntimeError("forward failed")

    monkeypatch.setattr(Sim, "forward", fail)
    with pytest.raises(RuntimeError, match="forward failed"):
        restore_state(target, path)
    _exact(target, before)


# The model digest: plain models hash as they always did; configuration objects count by value.


@dataclass(frozen=True)
class _Gains:
    """A static configuration object kept in the model's static values."""

    kp: float
    kv: tuple


_OFFSETS = (lambda x: x + 1, lambda x: x + 2)


def _offset(value):
    return lambda x: x + value


def _old_digest(model):
    """The digest as v1 archives computed it before configuration objects were described."""
    digest = sha256()
    for group in (model.sizes, model.arrays, model.stat, vars(model.opt)):
        for name, value in sorted(group.items()):
            array = np.asarray(value)
            digest.update(json.dumps([name, array.dtype.str, array.shape]).encode())
            digest.update(array.tobytes())
    return digest.hexdigest()


def _configured(model, value):
    return replace(model, stat={**model.stat, "config": value})


@pytest.mark.parametrize("source", [FILTER, BOX])
def test_plain_model_digest_is_unchanged(source):
    model = Sim(source, 1)._model
    assert state_archive._model_digest(model) == _old_digest(model)


def test_digest_stream_is_what_the_digest_hashes():
    model = _configured(Sim(FILTER, 1)._model, _Gains(2., (1, 3)))
    parts = []
    state_archive._digest_stream(model, parts.append)
    assert sha256(b"".join(parts)).hexdigest() == state_archive._model_digest(model)


def test_configuration_objects_count_by_value():
    model = Sim(FILTER, 1)._model
    first = state_archive._model_digest(_configured(model, _Gains(2., (1, 3))))
    assert first == state_archive._model_digest(_configured(model, _Gains(2., (1, 3))))
    assert first != state_archive._model_digest(_configured(model, _Gains(2., (1, 4))))
    assert first != state_archive._model_digest(model)
    same = [state_archive._model_digest(_configured(model, _offset(1))) for _ in range(2)]
    assert same[0] == same[1]
    assert same[0] != state_archive._model_digest(_configured(model, _offset(2)))
    left, right = (state_archive._model_digest(_configured(model, value)) for value in _OFFSETS)
    assert left != right


def test_checkpoint_digest_is_unchanged():
    """The checkpoint path hashes its contract model, whose configuration values are already stable bytes."""
    sim = Sim(FILTER, 1)
    sim._model = _configured(sim._model, (_Gains(2., (1, 3)), _offset(1)))
    contract = checkpoint_step_extension._contract(sim)[0]
    assert contract.stat["config"].dtype == np.uint8
    assert state_archive._model_digest(contract) == _old_digest(contract)


def test_configuration_without_a_stable_description_is_refused(tmp_path):
    sim = Sim(FILTER, 1)
    sim._model = _configured(sim._model, (threading.Lock(),))
    with pytest.raises(ValueError, match="static configuration 'config' cannot be saved"):
        save_state(sim, tmp_path / "state")
    assert not (tmp_path / "state").exists()


def test_restore_into_a_sim_with_an_equal_configuration(tmp_path):
    saved = _advanced(FILTER, np.float32, 3)
    saved._model = _configured(saved._model, _Gains(2., (1, 3)))
    path = tmp_path / "state"
    save_state(saved, path)
    target = Sim(FILTER, 3)
    target._model = _configured(target._model, _Gains(2., (1, 3)))
    restore_state(target, path)
    _exact(target, saved.read(*INTEGRATION))
    other = Sim(FILTER, 3)
    other._model = _configured(other._model, _Gains(2., (1, 4)))
    with pytest.raises(ValueError, match="incompatible state archive header"):
        restore_state(other, path)


def test_sim_with_attached_topic_is_refused(tmp_path):
    """The archive holds integration state only: a topic's state would be lost, so both sides refuse."""
    topic = [randomize.Options(mass=(0.5, 1.5), seed=5)]
    attached = Sim(FILTER, 4, options=topic)
    path = tmp_path / "state"
    with pytest.raises(ValueError, match="sim.save / sim.restore"):
        save_state(attached, path)
    assert not path.exists()
    save_state(_advanced(FILTER, np.float32, 4), path)
    target = Sim(FILTER, 4, options=topic)
    before = target.read(*INTEGRATION)
    with pytest.raises(ValueError, match="sim.save / sim.restore"):
        restore_state(target, path)
    _exact(target, before)
