"""Sharded state archives of device cpu. Each (Sim, global_ids) pair describes local row order.

The manifest holds the common state_archive schema without the batch dimension.
Each .shard starts with its little-endian ordinal, then the same field-major
bytes as a state archive. File names and directory iteration order are immaterial.
Like a state archive, a shard holds the integration state only: a Sim with
attached topics is refused on save and on restore (use ``sim.save`` /
``sim.restore`` per Sim instead).
"""

import json
from copy import copy
from hashlib import file_digest, sha256
from pathlib import Path

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime import loader
from neuron_sim.runtime.accounting import Recorder
from neuron_sim.io.checkpoint.state_archive import STATE_FIELDS, _digest_stream, _header

OPERATOR = Operator(
    name="archive_shards",
    summary="Save and restore cpu state archives split into shards by global environment ID.",
    reference=(),
    kernel=(),
    static=(),
    host=("save_shards", "restore_shards"),
    device_entry=None,
    status="reference",
    internal=True,
)


def _ids(values, seen):
    if not isinstance(values, (list, tuple, range, np.ndarray)) or np.ndim(values) != 1 or not len(values):
        raise ValueError("expected a nonempty vector of global environment IDs")
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError("global environment IDs must be nonnegative integers")
        identity = int(value)
        if identity in seen:
            raise ValueError(f"duplicate global environment ID: {identity}")
        seen[identity] = len(seen)
        result.append(identity)
    return result


def _layout(shards):
    batches, positions = {}, {}
    schema = None
    for sim, values in shards:
        if sim in batches:
            raise ValueError("duplicate Sim in shard layout")
        ids = _ids(values, positions)
        current = json.loads(_header(sim))
        if current.pop("nenv") != len(ids):
            raise ValueError("expected one global ID per environment")
        for field in current["fields"]:
            if field["shape"].pop(0) != len(ids):
                raise ValueError("incompatible field batch dimension")
        if schema is not None and schema != current:
            raise ValueError("incompatible shard layouts")
        schema = current
        batches[sim] = ids
    if not batches:
        raise ValueError("empty shard layout")
    return batches, positions, schema


def _write_constants(model, path):
    """Store, once, the static model stream that state_archive._model_digest hashes (see _digest_stream).

    Static configuration objects are written as their stable descriptions, so the file hashes to the
    model digest of the manifest in every process.
    """
    with path.open("wb") as stream:
        _digest_stream(model, stream.write)


def save_shards(directory, shards):
    """Save nonempty cpu batches to a new or empty directory, publishing the manifest last."""
    batches, positions, schema = _layout(shards)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("archive directory must be empty")
    _write_constants(next(iter(batches))._model, root / "constants.bin")
    entries = []
    for ordinal, (sim, ids) in enumerate(batches.items()):
        digest = sha256(json.dumps(ids).encode())
        with (root / f"{ordinal}.shard").open("wb") as stream:
            stream.write(ordinal.to_bytes(8, "little"))
            for name in STATE_FIELDS:
                raw = getattr(sim._data, name).tobytes()
                stream.write(raw)
                digest.update(raw)
        entries.append({"ids": ids, "sha256": digest.hexdigest()})
    manifest = {"version": 1, "schema": schema, "nenv": len(positions), "shards": entries}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _reassemble(root, schema, positions):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("version") != 1 or manifest.get("schema") != schema:
        raise ValueError("incompatible archive layout")
    entries = manifest.get("shards")
    if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
        raise ValueError("invalid shard directory")
    seen = {}
    for entry in entries:
        _ids(entry.get("ids"), seen)
    if manifest.get("nenv") != len(seen) or seen.keys() != positions.keys():
        raise ValueError("global environment set mismatch")
    with (root / "constants.bin").open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != schema["model"]:
            raise ValueError("corrupt shared constants")

    state = {field["name"]: np.empty((len(seen), *field["shape"]), field["dtype"]) for field in schema["fields"]}
    pending = set(range(len(entries)))
    for path in root.glob("*.shard"):
        with path.open("rb") as stream:
            header = stream.read(8)
            ordinal = int.from_bytes(header, "little")
            if len(header) != 8 or ordinal not in pending:
                raise ValueError("duplicate or invalid shard ordinal")
            pending.remove(ordinal)
            entry = entries[ordinal]
            ids = entry["ids"]
            rows = [positions[identity] for identity in ids]
            digest = sha256(json.dumps(ids).encode())
            for array in state.values():
                size = array.nbytes // len(seen) * len(rows)
                raw = stream.read(size)
                if len(raw) != size:
                    raise ValueError("truncated shard")
                digest.update(raw)
                array[rows] = np.frombuffer(raw, array.dtype).reshape(len(rows), *array.shape[1:])
            if stream.read(1) or digest.hexdigest() != entry.get("sha256"):
                raise ValueError("corrupt shard or environment mapping")
    if pending:
        raise ValueError(f"missing shards: {sorted(pending)}")
    return state


def restore_shards(directory, shards):
    """Restore exactly the saved ID set, committing only after all forward passes succeed."""
    batches, positions, schema = _layout(shards)
    state = _reassemble(Path(directory), schema, positions)
    staged = []
    start = 0
    for sim, ids in batches.items():
        stop = start + len(ids)
        fields = {name: array[start:stop].copy() for name, array in state.items()}
        candidate = copy(sim)
        candidate._recorder = Recorder()
        # The constraint row keys are not saved and no step writes them: they take their reset value.
        blank = sim._with_row_keys(loader.make_data(sim._model, len(ids), sim._data.dtype), np.arange(len(ids)))
        candidate._data = blank.replace(**fields)
        candidate.forward()
        staged.append((sim, candidate))
        start = stop
    for sim, candidate in staged:
        sim._data = candidate._data
        sim._recorder = candidate._recorder
