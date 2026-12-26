"""Byte-exact host restore checks against independent per-identity row copies."""

import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.io.archive.archive_restore_transaction import archive_restore_transaction, model_digest
from neuron_sim.types import Data, make_data_class


def _model(name="axis", mass=1, samples=0, userdata=0):
    return loader.put_model(loader.compile_source(f"""
        <mujoco><size nuserdata="{userdata}"/><worldbody><body>
          <joint name="{name}"/><geom size=".1" mass="{mass}"/>
        </body></worldbody><actuator><motor joint="{name}" nsample="{samples}"/></actuator></mujoco>
    """))


def _arrays(data):
    return {key: value for key, value in vars(data).items() if isinstance(value, np.ndarray)}


def _case(size=7, dtype=np.float64, model=None):
    model = _model() if model is None else model
    arrays = _arrays(loader.make_data(model, size, dtype))
    arrays["ring"] = np.empty((size, 3, 2), dtype=dtype)
    arrays["cursor"] = np.empty(size, dtype=np.int32)
    snapshot = {}
    for index, (name, array) in enumerate(arrays.items()):
        values = np.arange(array.size).reshape(array.shape) + 1 + index
        if array.dtype.kind == "b":
            values = values % 2
        array[...] = values
        snapshot[name] = (1 - values).astype(array.dtype)
    current = make_data_class(arrays)(size, dtype, **arrays)
    ids = np.arange(size, dtype=np.uint64) * 13 + 2**63
    return dict(model=model, current=current, snapshot=snapshot, archive_digest=model_digest(model),
                env_ids=ids, archive_ids=ids[::-1], history_fields=("ring", "cursor"))


def _freeze(arrays):
    return {name: (array, array.view(), array.copy(), array.flags.writeable) for name, array in arrays.items()}


def _equal(actual, expected, name):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, name
    assert actual.tobytes() == expected.tobytes(), name


def _unchanged(arrays, before):
    assert arrays.keys() == before.keys()
    for name, (original, alias, expected, writable) in before.items():
        assert arrays[name] is original and original.flags.writeable == writable, name
        _equal(original, expected, name)
        _equal(alias, expected, name)


def _reject(case, message):
    current = case["current"]
    before = _freeze(_arrays(current))
    saved = _freeze(case["snapshot"])
    with pytest.raises(ValueError, match=message):
        archive_restore_transaction(**case)
    _unchanged(_arrays(current), before)
    _unchanged(case["snapshot"], saved)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("size,partial", [(0, False), (1, False), (7, True), (129, False), (129, True)])
def test_restore_by_identity(size, partial, dtype, monkeypatch):
    case = _case(size, dtype)
    current, snapshot = case["current"], case["snapshot"]
    mask = np.ones(size, bool)
    if partial:
        mask[::3] = False
        case["selected"] = mask
        case["archive_ids"] = case["archive_ids"][mask[::-1]]
        for name in snapshot:
            snapshot[name] = snapshot[name][mask[::-1]]
    snapshot["qpos"][:3, 0] = np.array([-0.0, np.nan, np.inf])[:len(snapshot["qpos"])]
    original = _freeze(_arrays(current))
    saved = _freeze(snapshot)
    constants = _freeze(case["model"].arrays)
    calls = []

    def commit(self, **changes):
        calls.append(set(changes))
        _unchanged(_arrays(self), original)
        return Data.replace(self, **changes)

    monkeypatch.setattr(type(current), "replace", commit)
    result = archive_restore_transaction(**case)
    assert result is not current and (result.nenv, result.dtype) == (size, dtype)
    assert calls == [set(snapshot)]
    for name, output in _arrays(result).items():
        expected = original[name][2].copy()
        for row, identity in enumerate(case["env_ids"]):
            if mask[row]:
                source = list(case["archive_ids"]).index(identity)
                expected[row] = saved[name][2][source]
        _equal(output, expected, name)
        assert output.flags.writeable and not np.shares_memory(output, snapshot[name]), name
        assert not np.shares_memory(output, getattr(current, name)), name
        output.fill(0)
    _unchanged(_arrays(current), original)
    _unchanged(snapshot, saved)
    _unchanged(case["model"].arrays, constants)


@pytest.mark.parametrize("position", ["first", "middle", "last"])
@pytest.mark.parametrize("fault", ["shape", "dtype", "missing", "rows"])
def test_field_rollback(position, fault, monkeypatch):
    case = _case()
    snapshot = case["snapshot"]
    name = list(snapshot)[{"first": 0, "middle": len(snapshot) // 2, "last": -1}[position]]
    if fault == "shape":
        snapshot[name] = snapshot[name][..., None]
    elif fault == "dtype":
        snapshot[name] = snapshot[name].astype(np.int16)
    elif fault == "missing":
        del snapshot[name]
    else:
        snapshot[name] = snapshot[name][:-1]
    monkeypatch.setattr(Data, "replace", lambda *args, **kwargs: pytest.fail("premature commit"))
    _reject(case, "fields" if fault == "missing" else name)


@pytest.mark.parametrize("key,values", [
    ("env_ids", [0] * 7), ("archive_ids", [1] * 7), ("env_ids", [0, 1]),
    ("archive_ids", np.arange(7)), ("env_ids", [False, 1, 2, 3, 4, 5, 6]),
    ("archive_ids", np.arange(7.0)), ("archive_ids", np.arange(-1, 6)),
    ("env_ids", np.arange(7)[:, None]), ("selected", np.ones(7, int)),
    ("selected", np.ones(6, bool)), ("history_fields", ["absent"]),
    ("history_fields", ["ring", "ring"]), ("history_fields", "ring"),
])
def test_invalid_metadata(key, values):
    case = _case()
    case[key] = values
    _reject(case, "identit|selected|history")


@pytest.mark.parametrize("change", [dict(name="bend"), dict(mass=2)])
def test_same_dimensions_wrong_model(change):
    case = _case()
    case["model"] = _model(**change)
    _reject(case, "model mismatch")


@pytest.mark.parametrize("selected", [None, [False, False]])
def test_loader_data_from_equivalent_model(selected):
    source, target = _model(), _model()
    current = loader.make_data(target, 2)
    snapshot = _arrays(loader.make_data(source, 3))
    snapshot["qpos"][:, 0] = [1, 2, 3]
    snapshot["qacc_warmstart"][:, 0] = [4, 5, 6]
    result = archive_restore_transaction(
        target, current, snapshot, archive_digest=model_digest(source),
        env_ids=[71, 93], archive_ids=[93, 12, 71], selected=selected,
    )
    assert type(result) is type(current)
    for name, array in _arrays(result).items():
        expected = snapshot[name][[2, 0]] if selected is None else getattr(current, name)
        _equal(array, expected, name)


@pytest.mark.parametrize("field", ["history", "userdata"])
def test_model_required_state(field):
    model = _model(samples=3) if field == "history" else _model(userdata=2)
    case = _case(model=model)
    _reject(case, field)
    arrays = _arrays(case["current"])
    width = getattr(model, "n" + field)
    arrays[field] = np.zeros((7, width))
    case["current"] = make_data_class(arrays)(7, np.float64, **arrays)
    case["snapshot"][field] = np.arange(7 * width, dtype=float).reshape(7, width)
    result = archive_restore_transaction(**case)
    _equal(getattr(result, field), case["snapshot"][field][::-1], field)


def test_malformed_target_cannot_define_schema():
    case = _case()
    case["current"] = case["current"].replace(qvel=np.zeros((7, 2)))
    case["snapshot"]["qvel"] = np.ones((7, 2))
    _reject(case, "target field: qvel")


def test_empty_selection_still_checks_all_fields():
    case = _case()
    case["selected"] = np.zeros(7, bool)
    case["snapshot"]["extra"] = np.zeros(7)
    _reject(case, "fields")
    del case["snapshot"]["extra"]
    del case["snapshot"]["qacc_warmstart"]
    _reject(case, "fields")


def test_overlapping_inputs_and_read_only_broadcast():
    case = _case()
    current = case["current"]
    case["current"] = current.replace(qvel=current.qpos, ring=np.broadcast_to(42., current.ring.shape))
    case["snapshot"]["qvel"] = current.qpos
    case["snapshot"]["qpos"] = current.qpos[::-1]
    case["selected"] = np.arange(7) % 2 == 0
    original = _freeze(_arrays(case["current"]))
    result = archive_restore_transaction(**case)
    expected = current.qpos.copy()
    expected[::2] = current.qpos[::-2]
    _equal(result.qvel, expected, "qvel")
    _equal(result.qpos, current.qpos, "qpos")
    assert np.all(result.ring[1::2] == 42) and result.ring.flags.writeable
    assert not np.shares_memory(result.qvel, result.qpos)
    _unchanged(_arrays(case["current"]), original)


def test_staging_failure_after_partial_copy(monkeypatch):
    case = _case()
    case["selected"] = np.arange(7) > 1
    original = _freeze(_arrays(case["current"]))
    saved = _freeze(case["snapshot"])
    allocate = np.array

    def fail_last(value, *args, **kwargs):
        if value is case["current"].cursor:
            raise MemoryError("last field")
        return allocate(value, *args, **kwargs)

    monkeypatch.setattr(np, "array", fail_last)
    with pytest.raises(MemoryError, match="last field"):
        archive_restore_transaction(**case)
    _unchanged(_arrays(case["current"]), original)
    _unchanged(case["snapshot"], saved)
