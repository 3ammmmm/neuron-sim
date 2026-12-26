# Copyright 2021 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_collision_driver.c (MuJoCo 4.1.0).
"""Replay the pair-local filter from unfiltered pair-limit and retained-origin prism slots, without an answer port.

Run the pair-local filter on pre-limit records from the pair-limit and retained-origin scenes.
"""

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.contact.core.mesh import make_convex
from neuron_sim.contact.hfield import hfield_capsule_pair as pair
from neuron_sim.runtime import loader
from tests.constraint.core.test_efc_jac import compile_program
from tests.contact.hfield import test_hfield_capsule_retained_origin as origin
from tests.contact.hfield.test_hfield_capsule_pair import AT_LIMIT, OVER_LIMIT, _check_environment
from tests.contact.hfield.test_hfield_capsule_pair import _check, _scene
from tests.support import compiled
from tests.support import fixtures as testing

MODULE = 'tests.contact.hfield.test_hfield_capsule_limit'
POINTS = ((.07, .13, .84), AT_LIMIT, OVER_LIMIT)
FIELDS = pair.Contacts._fields


def scene(family, dtype):
    with patch.object(pair, '_limit_contacts', lambda valid, dist, pos: valid):
        if family == 'counts':
            raw, refs = _scene(POINTS, dtype, crowded=True)
            np.testing.assert_array_equal(raw.valid.sum(1), [41, 50, 79])
            return raw, refs, None
        model = origin._model(9, 13, [1.5, 1, .25, .5], float(dtype(.87)))
        row, col = np.indices((9, 13))
        model.hfield_data[:] = ((3 * row + 5 * col + row * col) % 17 / 32).ravel()
        cast = loader.put_model(model).cast(dtype)
        terrain = make_convex(cast).hfields[cast.geom_dataid[0]]
        positions = np.array([[-.393, -.213, .32], [.418, .243, .32]], dtype=dtype)
        rotations = np.broadcast_to(np.eye(3, dtype=dtype), (2, 3, 3))
        raw = pair.hfield_capsule_pair(terrain, np.zeros_like(positions), rotations, positions, rotations,
                                       cast.geom_size[1], (0, 1))
    refs = [origin._collide(model, np.zeros(3), position) for position in positions]
    by_prism = [origin._by_prism(terrain, float(cast.geom_size[1, 0]), position) for position in positions]
    for mask, records in zip(raw.valid, by_prism, strict=True):
        np.testing.assert_array_equal(np.flatnonzero(mask), sorted(records))
    np.testing.assert_array_equal(raw.valid.sum(1), [91, 94])
    return raw, refs, by_prism


def freeze(path, raw, rows):
    fields = {name: field[rows] for name, field in raw._asdict().items()}
    np.savez(path, **fields, prism=np.arange(raw.valid.shape[1], dtype=np.int32))


def replay(backend, packet, output):
    import nki

    from neuron_sim.contact.hfield import hfield_capsule_limit as limit
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    with np.load(packet, allow_pickle=False) as saved:
        assert set(saved.files) == {*FIELDS, 'prism'}
        nenv, count = saved['valid'].shape
        np.testing.assert_array_equal(saved['prism'], np.arange(count, dtype=np.int32), strict=True)
        group = (nenv + 127) // 128
        lanes = np.arange(128 * group) % nenv
        kernel = limit.build(count, group)
        assert kernel.sbuf_peak <= _conv.CAPACITY
        args = [saved[name][lanes].astype(dtype, copy=False).reshape(128, group, count, -1)
                for name, dtype in zip(kernel.reads, kernel.input_dtypes, strict=True)]
    if backend == 'sim':
        with _testing.simulator_only():
            outputs = nki.simulate(kernel.function)(*args)
    elif backend == 'compiled':
        outputs, _, _ = compile_program(kernel, args, output.parent / 'compiler')
    else:
        raise ValueError(backend)
    results = {}
    for name, tile, width in zip(kernel.writes, outputs, (1, 1, 2, 1, 3, 9), strict=True):
        assert tile.shape == (128, group, count, width)
        results[name] = tile.reshape(-1, count, width)[:nenv]
    np.savez(output, **results)


def check_geometry(result, raw, refs, by_prism, rows):
    dtype = raw.dist.dtype
    seen = set()
    for env, row in enumerate(rows):
        mask = result.valid[env]
        slots = np.flatnonzero(mask)
        assert len(slots) == refs[row].ncon == min(50, raw.valid[row].sum())
        assert raw.valid[row, slots].all()
        for out, field in zip(result[1:], raw[1:], strict=True):
            np.testing.assert_array_equal(out[env, slots], field[row, slots], strict=True)
        key = (row, slots.tobytes())
        if key in seen:
            continue
        seen.add(key)
        local = pair.Contacts(*(field[env:env + 1] for field in result))
        if by_prism is None:
            if POINTS[row] == POINTS[0]:
                _check(local, refs[row:row + 1], dtype)
            else:
                captured = tuple(field[row:row + 1] for field in (raw.valid, raw.dist, raw.pos))
                _check_environment(local, captured, 0, refs[row], POINTS[row], dtype)
        else:
            records = by_prism[row]
            assert origin._legal_selection(records, slots, dtype), 'illegal prism set'
            want = {name: np.stack([records[slot][name] for slot in slots]) for name in records[slots[0]]}
            got = {name: getattr(result, name.removeprefix('contact_'))[env, slots] for name in want}
            testing.assert_fields(got, want, 'narrowphase_hfield_capsule', dtype=dtype)
            if dtype == np.float64:
                _check(local, refs[row:row + 1], dtype)


def check_output(outputs, raw, refs, by_prism, rows, prism):
    keep = outputs['keep'][..., 0]
    assert np.isin(keep, (0, 1)).all()
    mask = keep.astype(bool)
    np.testing.assert_array_equal(outputs['source'][..., 0], np.where(mask, prism, -1), strict=True, err_msg='source')
    result = pair.Contacts(mask, *(outputs[name].reshape(len(rows), *field.shape[1:])
                                   for name, field in zip(FIELDS[1:], raw[1:], strict=True)))
    check_geometry(result, raw, refs, by_prism, rows)


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize(('family', 'nenv'), [('counts', 1), ('counts', 7), ('origins', 129)])
def test_replay(tmp_path, family, nenv):
    raw, refs, by_prism = scene(family, np.float32)
    rows = (np.arange(nenv) + 2) % len(raw.valid)
    packet = tmp_path / 'before.npz'
    freeze(packet, raw, rows)
    with np.load(packet, allow_pickle=False) as saved:
        prism = saved['prism']
    command = ('import sys; from pathlib import Path; '
               f'from {MODULE} import replay; replay(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))')
    for backend in ('sim', 'compiled'):
        output = tmp_path / f'{backend}.npz'
        subprocess.run([sys.executable, '-c', command, backend, packet, output],
                       cwd=Path(__file__).resolve().parents[3], check=True)
        with np.load(output, allow_pickle=False) as outputs:
            check_output(dict(outputs), raw, refs, by_prism, rows, prism)


@pytest.mark.parametrize('family', ['counts', 'origins'])
def test_double(family):
    raw, refs, by_prism = scene(family, np.float64)
    selected = raw._replace(valid=pair._limit_contacts(raw.valid, raw.dist, raw.pos))
    check_geometry(selected, raw, refs, by_prism, np.arange(len(raw.valid)))


@pytest.mark.simulator
def test_reject_wrong_set_and_source(tmp_path):
    raw, refs, by_prism = scene('origins', np.float32)
    rows = np.array([0])
    packet, output = tmp_path / 'before.npz', tmp_path / 'after.npz'
    freeze(packet, raw, rows)
    replay('sim', packet, output)
    with np.load(output, allow_pickle=False) as archive:
        outputs = dict(archive)
    prism = np.arange(raw.valid.shape[1], dtype=np.int32)
    check_output(outputs, raw, refs, by_prism, rows, prism)
    mask = outputs['keep'].astype(bool)
    compact = np.where(mask, mask.cumsum(axis=1, dtype=np.int32) - 1, -1)
    with pytest.raises(AssertionError, match='source'):
        check_output(dict(outputs, source=compact), raw, refs, by_prism, rows, prism)
    prefix = (raw.valid[rows] & (raw.valid[rows].cumsum(1) <= 50))[..., None]
    wrong = dict(outputs, keep=prefix.astype(np.float32), source=np.where(prefix, prism[:, None], -1))
    with pytest.raises(AssertionError, match='illegal prism set'):
        check_output(wrong, raw, refs, by_prism, rows, prism)


def run(raw, nenv, folder=None):
    import nki

    from neuron_sim.contact.hfield import hfield_capsule_limit as limit
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    batch, count = raw.valid.shape
    group = (nenv + 127) // 128
    lanes = (np.arange(128 * group) // 3 + np.arange(128 * group)) % batch
    lanes[:batch] = np.arange(batch)
    fields = [raw.valid.astype(np.float32), raw.geom.astype(np.int32), raw.dist, raw.pos, raw.frame]
    args = [field[lanes].reshape(128, group, count, -1) for field in fields]
    kernel = limit.build(count, group)
    assert kernel.sbuf_peak <= _conv.CAPACITY
    if folder is None:
        with _testing.simulator_only():
            outputs = nki.simulate(kernel.function)(*args)
    else:
        compiler = compiled.fresh()
        neff, outputs = compiler.compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        assert Path(neff).stat().st_size
    keep, source, *payload = [field.reshape(len(lanes), count, -1) for field in outputs]
    keep, source = keep[..., 0], source[..., 0]
    assert np.isin(keep, (0, 1)).all()
    keep = keep.astype(bool)
    assert not (keep & ~raw.valid[lanes]).any()
    np.testing.assert_array_equal(source, np.where(keep, np.arange(count, dtype=np.int32), -1), strict=True)
    np.testing.assert_array_equal(keep.sum(1), np.minimum(raw.valid[lanes].sum(1), 50))
    np.testing.assert_array_equal(keep[:nenv], keep[lanes[:nenv]])
    records = [out.reshape(len(lanes), *field.shape[1:]) for out, field in zip(payload, fields[1:], strict=True)]
    for out, field in zip(records, fields[1:], strict=True):
        np.testing.assert_array_equal(out[keep], field[lanes][keep], strict=True)
    return pair.Contacts(keep[:batch], *(out[:batch] for out in records))


@pytest.mark.parametrize('mode', [pytest.param('sim', marks=pytest.mark.simulator),
                                  pytest.param('compiled', marks=pytest.mark.compiled),
                                  'double'])
def test_counts(mode, tmp_path):
    dtype = np.float64 if mode == 'double' else np.float32
    points = [AT_LIMIT, OVER_LIMIT, (.07, .13, .84)]
    with patch.object(pair, '_limit_contacts', lambda valid, dist, pos: valid):
        raw, refs = _scene(points, dtype, crowded=True)
    assert 0 < raw.valid[2].sum() < 50
    if mode == 'double':
        result = raw._replace(valid=pair._limit_contacts(raw.valid, raw.dist, raw.pos))
    else:
        result = run(raw, 7, tmp_path if mode == 'compiled' else None)
    for env, point in enumerate(points[:2]):
        _check_environment(result, (raw.valid, raw.dist, raw.pos), env, refs[env], point, dtype)
    np.testing.assert_array_equal(result.valid[2], raw.valid[2])
    _check(pair.Contacts(*(field[2:] for field in result)), refs[2:], dtype)


@pytest.mark.parametrize('filtered', [False, True])
@pytest.mark.parametrize('mode', [pytest.param('sim', marks=pytest.mark.simulator),
                                  pytest.param('compiled', marks=pytest.mark.compiled),
                                  'double'])
def test_origins(filtered, mode, tmp_path, monkeypatch):
    def select(*args):
        with patch.object(pair, '_limit_contacts', lambda valid, dist, pos: valid):
            raw = pair.hfield_capsule_pair(*args)
        return run(raw, 129, tmp_path if mode == 'compiled' else None)

    if mode != 'double':
        monkeypatch.setattr(origin, 'hfield_capsule_pair', select)
    origin.test_retained_origins(np.float64 if mode == 'double' else np.float32, filtered)


@pytest.mark.simulator
def test_coincident_prisms():
    count = 53
    valid = np.ones((1, count), bool)
    field = np.zeros((1, count), np.float32)
    raw = pair.Contacts(valid, np.zeros((1, count, 2), np.int32), field, np.zeros((1, count, 3), np.float32),
                        np.zeros((1, count, 3, 3), np.float32))
    result = run(raw, 1)
    assert result.valid.sum() == 50


@pytest.mark.simulator
@pytest.mark.parametrize('count', [9, 63])
def test_empty_and_sparse(count):
    valid = np.zeros((2, count), bool)
    valid[1, 2::4] = True
    field = np.where(valid, 0., np.nan).astype(np.float32)
    raw = pair.Contacts(valid, np.zeros((2, count, 2), np.int32), field, np.repeat(field[..., None], 3, axis=-1),
                        np.zeros((2, count, 3, 3), np.float32))
    np.testing.assert_array_equal(run(raw, 7).valid, valid)
