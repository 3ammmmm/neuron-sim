"""Independent tick enumeration for FEM-rigid substep windows."""

from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from neuron_sim.coupling.fem_rigid import fem_rigid_substep_windows as windows

PARTITIONS = ((0, 8), (0, 4, 8), (0, 1, 4, 6, 8), (0, 3, 5, 8))


def _config(size=1, offset=2, dtype=np.float32):
    rows = [windows.Partition(900 - row, PARTITIONS[(row + offset) % 4], PARTITIONS[(row + 3) % 4])
            for row in range(size)]
    return windows.StepConfig(dtype(0.125), 8, rows)


def _version(version):
    return version.step, version.env_id, version.index, version.tick


def _check(config, step, batch):
    assert batch.step == step
    for row, moves, settlement in zip(config.rows, batch.advances, batch.settlements, strict=True):
        assert (settlement.step, settlement.env_id, settlement.commit_tick) == (step, row.env_id, config.ticks)
        for index, ((left, right), move) in enumerate(zip(pairwise(row.material), moves, strict=True)):
            sample = max(tick for tick in row.rigid if tick <= left)
            assert _version(move.material) == (step, row.env_id, index, left)
            assert _version(move.rigid) == (step, row.env_id, row.rigid.index(sample), sample)
            assert _version(move.commit) == (step, row.env_id, index + 1, right)
            assert move.dt == (right - left) / 64
        assert len(settlement.spans) == len(set(row.material + row.rigid)) - 1
        for tick in range(config.ticks):
            source = sum(edge <= tick for edge in row.material) - 1
            target = min(edge for edge in row.rigid if edge > tick)
            span, = [part for part in settlement.spans if part.start <= tick < part.end]
            assert span.source == moves[source]
            assert _version(span.rigid_commit) == (step, row.env_id, row.rigid.index(target), target)


@pytest.mark.parametrize('material', PARTITIONS)
@pytest.mark.parametrize('rigid', PARTITIONS)
def test_tick_ownership(material, rigid):
    config = windows.StepConfig(0.125, 8, (windows.Partition(35, material, rigid),))
    _check(config, 7, windows.build_windows(config, 7))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_substep_precision(dtype):
    row = windows.Partition(3, (0, 1, 5), (0, 2, 5))
    config = windows.StepConfig(dtype(0.1), 5, (row,))
    batch = windows.build_windows(config, 0)
    assert type(config.timestep) is dtype
    for move, fraction in zip(batch.advances[0], (dtype(0.2), dtype(0.8)), strict=True):
        assert type(move.dt) is dtype
        assert move.dt == dtype(0.1) * fraction
        assert move.input_versions()[0]['dt'] is move.dt


def test_precision_switch_rejects_old_config():
    config = _config(dtype=np.float32)
    batch = windows.build_windows(config, 0)
    with pytest.raises(ValueError):
        windows.validate(_config(dtype=np.float64), 0, batch)


def test_declared_input_sources():
    move = windows.build_windows(_config(), 12).advances[0][2]
    material, exchange = move.input_versions()
    frame = windows.Version(12, 900, 0, 0)
    motion = windows.Version(12, 900, 2, 4)
    rigid = windows.Version(12, 900, 1, 3)
    assert material == dict(position=motion, velocity=motion, valid=frame, fixed=frame, dt=2 / 64,
                            density=frame, acceleration=frame)
    assert exchange == dict(position=motion, velocity=motion, fixed=frame, xpos=rigid, xquat=rigid,
                            body_velocity=rigid, omega=rigid, body_fixed=rigid, stiffness=frame,
                            damping=frame, active=frame)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('size', [0, 1, 7, 129])
def test_consecutive_batches_and_switch(size, dtype):
    cursor = windows.SettlementCursor(11)
    for step, count in enumerate((size, size, 3, size), 11):
        config = _config(count, step, dtype)
        batch = windows.build_windows(config, step)
        _check(config, step, batch)
        assert cursor.commit(config, batch) == batch.settlements
        with pytest.raises(ValueError):
            cursor.commit(config, batch)


@pytest.mark.parametrize('fault', ['missing', 'overlap', 'future', 'old_sample', 'old_source', 'other_env',
                                   'gap', 'double_span', 'early', 'duplicate', 'missing_row', 'old_window'])
def test_reject_bad_batch_without_consuming_frame(fault):
    config = _config(2)
    batch = windows.build_windows(config, 4)
    previous = windows.build_windows(config, 3)
    moves, other = batch.advances
    first, second = batch.settlements
    spans = first.spans
    middle = moves[1]
    if fault == 'missing':
        moves = moves[:1] + moves[2:]
    elif fault == 'overlap':
        moves = (replace(moves[0], commit=middle.commit), *moves[1:])
    elif fault in ('future', 'old_sample'):
        sample = moves[2].rigid if fault == 'future' else previous.advances[0][1].rigid
        moves = (moves[0], replace(middle, rigid=sample), *moves[2:])
    elif fault in ('old_source', 'other_env'):
        source = previous.advances[0][0] if fault == 'old_source' else other[0]
        first = replace(first, spans=(replace(spans[0], source=source), *spans[1:]))
    elif fault == 'gap':
        first = replace(first, spans=spans[:1] + spans[2:])
    elif fault == 'double_span':
        first = replace(first, spans=(spans[0], *spans))
    elif fault == 'early':
        first = replace(first, commit_tick=7)
    elif fault == 'old_window':
        first = previous.settlements[0]
    settlements = {'duplicate': (first, first, second), 'missing_row': (first,)}.get(fault, (first, second))
    bad = replace(batch, advances=(moves, other), settlements=settlements)
    cursor = windows.SettlementCursor(4)
    with pytest.raises(ValueError):
        cursor.commit(config, bad)
    assert cursor.commit(config, batch) == batch.settlements


def test_expected_schedule_is_external():
    config = _config()
    batch = windows.build_windows(config, 0)
    for changed in (_config(offset=1), replace(config, timestep=0.25), _config(0)):
        with pytest.raises(ValueError):
            windows.validate(changed, 0, batch)
    with pytest.raises(ValueError):
        windows.validate(config, 1, batch)


@pytest.mark.parametrize('edges', [(), (0,), (1, 8), (0, 0, 8), (0, 6, 5, 8), (0, 7), (0, 9),
                                   (0, True, 8), (0, 2.5, 8)])
def test_invalid_partition(edges):
    for material, rigid in ((edges, (0, 8)), ((0, 8), edges)):
        with pytest.raises(ValueError):
            windows.StepConfig(0.125, 8, (windows.Partition(3, material, rigid),))


@pytest.mark.parametrize('dt', [0, -1, np.nan, np.inf, True])
def test_invalid_duration(dt):
    with pytest.raises(ValueError):
        replace(_config(), timestep=dt)


def test_snapshot_and_ids():
    edges = np.array([0, 2, 8], np.int32)
    row = windows.Partition(9, edges, edges)
    edges[1] = 0
    assert row.material == row.rigid == (0, 2, 8)
    with pytest.raises(ValueError):
        windows.StepConfig(0.125, 8, (row, row))
    with pytest.raises(ValueError):
        windows.build_windows(_config(), -1)
