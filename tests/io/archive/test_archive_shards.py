"""Bit-exact global row routing and all-or-nothing reference archive restore."""

import json
from dataclasses import dataclass, replace
from hashlib import sha256

import numpy as np
import pytest

from neuron_sim import randomize
from neuron_sim.io.archive.archive_shards import restore_shards, save_shards
from neuron_sim.sim import Sim
from neuron_sim.io.checkpoint.state_archive import _digest_stream, _model_digest, save_state

MODEL = """<mujoco>
  <option><flag constraint="disable"/></option>
  <worldbody>
    <body mocap="true"/>
    <body><joint name="axis" type="slide"/><geom size=".1" mass="3"/></body>
  </worldbody>
  <equality><joint joint1="axis"/></equality>
  <actuator><general joint="axis" dyntype="filter" dynprm=".02"/></actuator>
</mujoco>"""
FIELDS = ("time", "qpos", "qvel", "act", "qacc_warmstart", "ctrl", "qfrc_applied",
          "xfrc_applied", "eq_active", "mocap_pos", "mocap_quat")


def _source(groups, dtype=np.float32, model=MODEL):
    batches, snapshots = [], {}
    for ids in groups:
        sim = Sim(model, len(ids), dtype=dtype)
        for local, identity in enumerate(ids):
            row = {}
            for index, name in enumerate(FIELDS):
                array = getattr(sim._data, name)
                offsets = np.arange(array[local].size).reshape(array.shape[1:])
                values = (int(identity) * 1000 + index * 32 + offsets) / 1024
                if name == "eq_active":
                    values = int(identity) % 2 == 0
                if name == "mocap_quat":
                    values = np.roll([1, 0, 0, 0], int(identity) % 4)
                array[local] = values
                row[name] = array[local].copy()
            snapshots[int(identity)] = row
        batches.append((sim, ids))
    return batches, snapshots


def _check(batches, snapshots):
    for sim, ids in batches:
        for name, actual in sim.read(*FIELDS).items():
            expected = np.stack([snapshots[int(identity)][name] for identity in ids])
            assert actual.shape == expected.shape and actual.dtype == expected.dtype, name
            assert actual.tobytes() == expected.tobytes(), name
        np.testing.assert_array_equal(sim._data.xpos[:, 2, 2], sim._data.qpos[:, 0])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("count,write_cuts,read_cuts", [(1, [], []), (7, [], [2, 3]), (7, [1, 6], []),
                                                       (129, [31, 128], [1, 65, 98])])
def test_repartition(tmp_path, dtype, count, write_cuts, read_cuts):
    rng = np.random.default_rng(423)
    source, snapshots = _source(np.split(rng.permutation(count), write_cuts), dtype)
    save_shards(tmp_path, source)
    for sim, _ in source:
        sim.reset()
    if write_cuts:
        first, last = tmp_path / "0.shard", tmp_path / "2.shard"
        first.rename(tmp_path / "swap")
        last.rename(first)
        (tmp_path / "swap").rename(last)
    targets = [(Sim(MODEL, len(ids), dtype=dtype), ids) for ids in np.split(rng.permutation(count), read_cuts)]
    restore_shards(tmp_path, targets)
    _check(targets, snapshots)


def test_shared_constants_and_state_record_bytes(tmp_path):
    batches, _ = _source([[17, 20], [91]])
    root = tmp_path / "archive"
    save_shards(root, batches)
    assert {path.name for path in root.iterdir()} == {"constants.bin", "manifest.json", "0.shard", "1.shard"}
    manifest = json.loads((root / "manifest.json").read_bytes())
    assert manifest["nenv"] == 3
    assert manifest["schema"]["model"] == sha256((root / "constants.bin").read_bytes()).hexdigest()
    for ordinal, (sim, ids) in enumerate(batches):
        save_state(sim, tmp_path / "reference")
        line, payload = (tmp_path / "reference").read_bytes().split(b"\n", 1)
        assert json.loads(line)["model"] == manifest["schema"]["model"]
        assert manifest["shards"][ordinal]["ids"] == ids
        assert (root / f"{ordinal}.shard").read_bytes() == ordinal.to_bytes(8, "little") + payload[:-32]


def test_sparse_ids_empty_fields_and_special_bits(tmp_path):
    model = '<mujoco><worldbody><body><joint/><geom size=".1"/></body></worldbody></mujoco>'
    sim = Sim(model, 3)
    bits = np.array([0x80000000, 0x7FC00123, 0x7F800000], dtype=np.uint32)
    sim._data.time[:] = bits.view(np.float32)
    save_shards(tmp_path, [(sim, [2**63 + 7, 9, 3])])
    sim.reset()
    restore_shards(tmp_path, [(sim, [3, 2**63 + 7, 9])])
    np.testing.assert_array_equal(sim._data.time.view(np.uint32), bits[[2, 0, 1]])
    assert sim._data.ctrl.shape == (3, 0)


@pytest.mark.parametrize("ids", [[0, 0], [0, -1], [0, True], [0, 1.0], [[0], [1]], [0], []])
def test_bad_write_ids(tmp_path, ids):
    with pytest.raises(ValueError):
        save_shards(tmp_path, [(Sim(MODEL, 2), ids)])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("problem", ["duplicate", "precision", "model", "same_sim"])
def test_incompatible_batches(tmp_path, problem):
    first = Sim(MODEL)
    second = Sim(MODEL.replace('mass="3"', 'mass="4"') if problem == "model" else MODEL,
                 dtype=np.float64 if problem == "precision" else np.float32)
    batches = [(first, [1]), (first if problem == "same_sim" else second, [1 if problem == "duplicate" else 2])]
    with pytest.raises(ValueError, match="duplicate|incompatible"):
        save_shards(tmp_path, batches)
    assert not list(tmp_path.iterdir())


@pytest.fixture
def archive(tmp_path):
    batches, _ = _source([[1, 3], [2]])
    save_shards(tmp_path, batches)
    return tmp_path


@pytest.mark.parametrize("problem,match", [
    ("tail", "missing"), ("duplicate_file", "duplicate"), ("short", "truncated"), ("extra", "corrupt"),
    ("bit", "corrupt"), ("constants", "constants"), ("duplicate_id", "duplicate"), ("swap_ids", "mapping"),
    ("dtype", "layout"), ("shape", "layout"), ("field", "layout"), ("version", "layout"), ("count", "set"),
])
def test_bad_archive_before_forward(archive, monkeypatch, problem, match):
    tail = archive / "1.shard"
    raw = tail.read_bytes()
    path = archive / "manifest.json"
    manifest = json.loads(path.read_bytes())
    field = manifest["schema"]["fields"][1]
    if problem == "tail":
        tail.unlink()
    elif problem == "duplicate_file":
        tail.write_bytes((archive / "0.shard").read_bytes())
    elif problem == "short":
        tail.write_bytes(raw[:-1])
    elif problem == "extra":
        tail.write_bytes(raw + b"!")
    elif problem == "bit":
        tail.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    elif problem == "constants":
        (archive / "constants.bin").write_bytes(b"")
    elif problem == "duplicate_id":
        manifest["shards"][1]["ids"] = [1]
    elif problem == "swap_ids":
        manifest["shards"][0]["ids"].reverse()
    elif problem == "dtype":
        field["dtype"] = "<f8"
    elif problem == "shape":
        field["shape"] = [1, 1]
    elif problem == "field":
        field["name"] = "qvel"
    elif problem == "version":
        manifest["version"] = 2
    elif problem == "count":
        manifest["nenv"] = 4
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(Sim, "forward", lambda self: pytest.fail("premature forward"))
    with pytest.raises(ValueError, match=match):
        restore_shards(archive, [(Sim(MODEL), [3]), (Sim(MODEL, 2), [2, 1])])


@pytest.mark.parametrize("ids", [[1, 2], [1, 2, 4], [1, 2, 2], [1, 2, 3, 4]])
def test_wrong_destination_set(archive, ids):
    with pytest.raises(ValueError, match="set mismatch|duplicate"):
        restore_shards(archive, [(Sim(MODEL, len(ids)), ids)])


@pytest.mark.parametrize("model,dtype", [(MODEL, np.float64), (MODEL.replace('mass="3"', 'mass="4"'), np.float32)])
def test_wrong_destination_schema(archive, model, dtype):
    with pytest.raises(ValueError, match="layout"):
        restore_shards(archive, [(Sim(model, 3, dtype=dtype), [1, 2, 3])])


def test_late_forward_failure_is_atomic(archive, monkeypatch):
    targets = [(Sim(MODEL), [2]), (Sim(MODEL, 2), [1, 3])]
    before = [(sim._data, sim._recorder) for sim, _ in targets]
    forward = Sim.forward

    def fail_second(sim):
        if sim._data.nenv == 2:
            raise RuntimeError("late failure")
        forward(sim)

    monkeypatch.setattr(Sim, "forward", fail_second)
    with pytest.raises(RuntimeError, match="late failure"):
        restore_shards(archive, targets)
    for (sim, _), (data, recorder) in zip(targets, before, strict=True):
        assert sim._data is data and sim._recorder is recorder
        assert not sim._data.time.any()


# Shared constants: the same stream the model digest hashes, with configuration objects described by value.


@dataclass(frozen=True)
class _Gains:
    """A static configuration object kept in the model's static values."""

    kp: float
    kv: tuple


def _configured(sim, gains):
    sim._model = replace(sim._model, stat={**sim._model.stat, "config": gains})
    return sim


def _old_constants(model):
    """The bytes constants.bin held before configuration objects were described."""
    parts = []
    for group in (model.sizes, model.arrays, model.stat, vars(model.opt)):
        for name, value in sorted(group.items()):
            array = np.asarray(value)
            parts += [json.dumps([name, array.dtype.str, array.shape]).encode(), array.tobytes()]
    return b"".join(parts)


def test_plain_constants_are_unchanged(tmp_path):
    batches, _ = _source([[4, 8], [6]])
    save_shards(tmp_path, batches)
    assert (tmp_path / "constants.bin").read_bytes() == _old_constants(batches[0][0]._model)


def test_constants_are_the_digest_stream(tmp_path):
    sim = _configured(Sim(MODEL, 2), _Gains(2., (1, 3)))
    save_shards(tmp_path, [(sim, [5, 7])])
    parts = []
    _digest_stream(sim._model, parts.append)
    raw = (tmp_path / "constants.bin").read_bytes()
    assert raw == b"".join(parts)
    manifest = json.loads((tmp_path / "manifest.json").read_bytes())
    assert sha256(raw).hexdigest() == manifest["schema"]["model"] == _model_digest(sim._model)


def test_round_trip_with_an_equal_configuration(tmp_path):
    batches, snapshots = _source([[1, 3], [2]])
    for sim, _ in batches:
        _configured(sim, _Gains(2., (1, 3)))
    save_shards(tmp_path, batches)
    targets = [(_configured(Sim(MODEL, 3), _Gains(2., (1, 3))), [3, 1, 2])]
    restore_shards(tmp_path, targets)
    _check(targets, snapshots)
    other = [(_configured(Sim(MODEL, 3), _Gains(2., (1, 4))), [3, 1, 2])]
    with pytest.raises(ValueError, match="layout"):
        restore_shards(tmp_path, other)


def test_sim_with_attached_topic_is_refused(tmp_path):
    topic = [randomize.Options(mass=(0.5, 1.5), seed=5)]
    with pytest.raises(ValueError, match="sim.save / sim.restore"):
        save_shards(tmp_path / "saved", [(Sim(MODEL, 2, options=topic), [0, 1])])
    batches, _ = _source([[0, 1]])
    save_shards(tmp_path / "plain", batches)
    with pytest.raises(ValueError, match="sim.save / sim.restore"):
        restore_shards(tmp_path / "plain", [(Sim(MODEL, 2, options=topic), [0, 1])])
