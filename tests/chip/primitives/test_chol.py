"""Standalone Cholesky launches, not a solver segment measurement.

One on-chip factorization, three successive in-place solves.

Shrink and regrow disconnected Cholesky systems in one HBM workspace.

Distinguish RHS history from curvature history on one trn2 workspace.

Switch only the active off-diagonals in a resident Cholesky workspace.

Coordinate changes on the standalone Cholesky device program.

Refresh one signed coupling without changing the diagonal or force.
"""

import json
import os
from contextlib import nullcontext
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.primitives.chol import reference as numpy_ref
from tests.primitives.test_small_cholesky_replay import freeze
from tests.primitives.test_cholesky_active_block import _check_active, _systems
from tests.primitives.test_cholesky_numeric_refresh import _check_numeric, _reference
from tests.primitives.test_chol import RESIDUAL_ENTRY, _residual_tolerance, check_residual, close, spd_inputs
from tests.support import machine
from tests.support.chip_probe import resources
from tests.support.segment_chip_measure import metrics

pytestmark = pytest.mark.chip


def _digest(*arrays):
    digest = sha256()
    for array in arrays:
        digest.update(array.tobytes())
    return digest.hexdigest()


@pytest.fixture(scope='module')
def records():
    from neuron_sim.primitives.chol import kernel as _chol
    from neuron_sim.runtime import device as _device

    image = machine.image(target='trn2')
    assert _device._DEVICE.is_char_device()
    cases = []
    report = dict(started_utc=datetime.now(UTC).isoformat(), target=image['target'], core=_device._CORE,
                  runtime='nrtpy blocking execute', scope='standalone Cholesky only',
                  versions={key: image['versions'][key] for key in ('nki', 'neuronx-cc', 'nrtpy', 'numpy')},
                  kernel_sha256=sha256(Path(_chol.__file__).read_bytes()).hexdigest(), cases=cases)
    yield cases
    if (destination := os.getenv('CHOLESKY_MIXED_REPORT')) and len(cases) == 8:
        Path(destination).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def _load(kernel, directory, case):
    from neuron_sim.runtime import conv as _conv, device as _device
    from tests.support import kernel_contract_checks as _testing

    assert kernel.sbuf_peak <= _conv.CAPACITY
    started = perf_counter()
    with patch.object(_device, 'TemporaryDirectory', return_value=nullcontext(str(directory))):
        executable = _device._compile(kernel)
    case['compile_load_seconds'] = perf_counter() - started
    neff = (directory / 'kernel.neff').read_bytes()
    assert neff
    opcodes = {}
    for stats in directory.rglob('instruction_stats.txt'):
        for line in stats.read_text().splitlines():
            cells = line.split('│')
            if len(cells) >= 3 and cells[2].strip().isdigit():
                key = cells[1].strip()
                opcodes[key] = opcodes.get(key, 0) + int(cells[2])
    case.update(_testing.instruction_report(kernel), neff_bytes=len(neff), neff_sha256=sha256(neff).hexdigest(),
                compiled_opcodes=opcodes)
    return executable


def _workspace(kernel, directory, case):
    from neuron_sim.runtime import device as _device

    runtime, session = _device._runtime()
    model, sources, targets = _load(kernel, directory, case)
    matrix_shape, rhs_shape = kernel.shapes
    shapes = dict(matrix=matrix_shape, rhs=rhs_shape, lower=matrix_shape, failed=(128, kernel.G, 1, 1),
                  solution=rhs_shape)
    tensors = {}
    for name, shape in shapes.items():
        dtype = np.int32 if name == 'failed' else np.float32
        tensors[name] = runtime.NrtpyTensor.from_numpy(np.zeros(shape, dtype), name, core_id=_device._CORE)
    inputs = {key: tensors[name].tensor_ref for key, name in sources.items()}
    outputs = {key: tensors[name].tensor_ref for key, name in targets.items()}

    def launch(matrix, rhs, change_padding):
        rows = np.arange(128 * kernel.G)
        rows[len(matrix):] = int(change_padding)
        ports = [np.ascontiguousarray(array[rows].reshape(shape))
                 for array, shape in zip((matrix, rhs), kernel.shapes, strict=True)]
        for name, port in zip(kernel.reads, ports, strict=True):
            session.tensor_write_from_pybuffer(tensors[name].tensor_ref, port, 0)
        started = perf_counter()
        session.execute(model.model_ref, inputs, outputs)
        elapsed = perf_counter() - started
        result = []
        for name in kernel.writes:
            physical = tensors[name].numpy().reshape(len(rows), *shapes[name][2:])
            logical = physical[:len(matrix)].copy()
            assert physical.tobytes() == logical[rows].tobytes(), name
            result.append(logical)
        return result, dict(executed='chip', seconds=elapsed, ports_sha256=_digest(*ports),
                            outputs_sha256=_digest(*result))

    return launch


def _batches(matrix, rhs, active):
    def split(base, mask):
        return base * (mask[:, :, None] == mask[:, None, :])

    yield 'first', active, split(matrix, active), rhs
    mask = np.roll(~active, 1, axis=1)
    middle = active.sum(axis=1) * 2 == active.shape[1]
    mask[middle, 0] = ~mask[middle, 0]
    block = split(2 * matrix, mask)
    force = 3 - 2 * rhs
    yield 'second', mask, block, force
    yield 'inactive_matrix', mask, np.where(mask[:, :, None], block, 8 * block), force
    yield 'inactive_rhs', mask, block, np.where(mask[:, :, None], force, 64 - force)
    yield 'repeat', mask, block, force
    if len(matrix) == 129:
        yield 'padding', mask, block, force
    changed = force.copy()
    changed[-1, mask[-1]] += 7
    yield 'last_env', mask, block, changed


def _validate(active, matrix, rhs, result):
    lower, failed, solution = result
    assert failed.dtype == np.int32 and not failed.any()
    assert solution.dtype == np.float32 and np.isfinite(solution).all()
    np.testing.assert_array_equal(np.triu(lower, 1), 0)
    factor = _check_numeric('lower', lower, np.linalg.cholesky(matrix.astype(np.float64)))
    full = check_residual(matrix, solution, rhs, 'kernel')
    condition, forward, residual = _check_active(matrix, rhs, active, solution)
    errors = []
    worst = 0.
    for env, mask in enumerate(active):
        order = int(mask.sum())
        if not order:
            errors.append(None)
            continue
        block = matrix[env][mask][:, mask]
        error = check_residual(block[None], solution[env, mask][None], rhs[env, mask][None], 'kernel')
        errors.append(float(error))
        worst = max(worst, error / _residual_tolerance(order, RESIDUAL_ENTRY['kernel']))
    return dict(factor_ratio=factor, full_backward_error=full, max_condition=condition, forward_ratio=forward,
                residual_ratio=residual, active_backward_ratio=worst, active_backward_by_env=errors)


@pytest.mark.parametrize('nenv', [128, 129])
@pytest.mark.parametrize('size', [6, 27])
@pytest.mark.parametrize('nrhs', [1, 3])
def test_mixed_workspace(nenv, size, nrhs, tmp_path, records):
    from neuron_sim.primitives.chol import kernel as _chol

    seed = 51 + size
    packet = tmp_path / 'replay.npz'
    freeze(packet, size, nenv, nrhs, seed)
    with np.load(packet, allow_pickle=False) as replay:
        matrix, rhs = replay['matrix'], replay['rhs']
    _, active, _, _ = next(_systems(nenv, size, nrhs))
    case = dict(model='SPD replay / disconnected active blocks', nv=size, nrhs=nrhs, nenv=nenv, seed=seed,
                replay_sha256=_digest(matrix, rhs), launches=[])
    kernel = _chol.build(nv=size, nrhs=nrhs, G=(nenv + 127) // 128)
    launch = _workspace(kernel, tmp_path, case)
    for name, mask, block, force in _batches(matrix, rhs, active):
        result, run = launch(block, force, name == 'padding')
        if name in ('first', 'second'):
            case[name] = dict(orders=mask.sum(axis=1).tolist(), active_bits=(mask @ (1 << np.arange(size))).tolist())
        run.update(name=name, layout='first' if name == 'first' else 'second', mask_sha256=_digest(mask))
        run.update(_validate(mask, block, force, result))
        case['launches'].append(run)
        if name == 'second':
            assert np.all(mask.sum(axis=1) != active.sum(axis=1))
            baseline = result
        elif name.startswith('inactive_'):
            square = mask[:, :, None] & mask[:, None, :]
            assert result[0][square].tobytes() == baseline[0][square].tobytes()
            assert result[2][mask].tobytes() == baseline[2][mask].tobytes()
            assert np.any(result[2][~mask] != baseline[2][~mask])
        elif name in ('repeat', 'padding', 'last_env'):
            stop = -1 if name == 'last_env' else nenv
            for actual, previous in zip(result, baseline, strict=True):
                assert actual[:stop].tobytes() == previous[:stop].tobytes()
            if name == 'last_env':
                assert np.any(result[2][-1, mask[-1]] != baseline[2][-1, mask[-1]])
    records.append(case)


def _build(size, count):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.primitives.chol import kernel as _chol
    from neuron_sim.runtime import conv as _conv

    context = _conv.Context(1)
    lower = context.temp(size, size)
    rhs = context.temp(size, count)
    inverse, failed = _chol.emit_factor(context, lower)
    stages = [tuple(context.ops)]
    for _ in range(3):
        start = len(context.ops)
        _chol.emit_solve(context, lower, inverse, rhs)
        stages.append(tuple(context.ops[start:]))
    blocks = tuple(stages)
    shapes = tuple(context.shapes)
    diagonal, flag = inverse.slot, failed.slot
    context.instructions['DMA'] += 1 + 3 * 2 + 4 * 3

    @nki.jit
    def sequence(matrix, forces):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) for shape in shapes]
        factors = nl.ndarray((128, 4, size, size), dtype=nl.float32, buffer=nl.shared_hbm)
        inverses = nl.ndarray((128, 4, size, 1), dtype=nl.float32, buffer=nl.shared_hbm)
        flags = nl.ndarray((128, 4, 1, 1), dtype=nl.int32, buffer=nl.shared_hbm)
        answers = nl.ndarray((128, 3, size, count), dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=slots[0], src=matrix)
        for step, block in enumerate(blocks):
            if step:
                nisa.dma_copy(dst=slots[1], src=forces[:, step - 1:step, :, :])
            _chol.execute_ops(slots, block)
            if step:
                nisa.dma_copy(dst=answers[:, step - 1:step, :, :], src=slots[1])
            nisa.dma_copy(dst=factors[:, step:step + 1, :, :], src=slots[0])
            nisa.dma_copy(dst=inverses[:, step:step + 1, :, :], src=slots[diagonal])
            nisa.dma_copy(dst=flags[:, step:step + 1, :, :], src=slots[flag])
        return factors, inverses, flags, answers

    return _conv.Kernel('cholesky_rhs', ('matrix', 'forces'), ('factors', 'inverses', 'flags', 'answers'),
                        1, context.instructions, context.peak, sequence, (shapes[0], (128, 3, size, count)))


def _sequence_launcher(kernel, folder, report):
    from neuron_sim.runtime import device as _device

    runtime, session = _device._runtime()
    model, sources, targets = _load(kernel, folder, report)
    matrix_shape, force_shape = kernel.shapes
    size = matrix_shape[-1]
    shapes = dict(matrix=matrix_shape, forces=force_shape, factors=(128, 4, size, size),
                  inverses=(128, 4, size, 1), flags=(128, 4, 1, 1), answers=force_shape)
    tensors = {name: runtime.NrtpyTensor.from_numpy(np.zeros(shape, np.int32 if name == 'flags' else np.float32),
                                                   name, core_id=_device._CORE) for name, shape in shapes.items()}
    inputs = {key: tensors[name].tensor_ref for key, name in sources.items()}
    outputs = {key: tensors[name].tensor_ref for key, name in targets.items()}

    def launch(matrix, forces):
        rows = np.arange(128) % len(matrix)
        ports = matrix[rows, None], forces[rows]
        for name, port in zip(kernel.reads, ports, strict=True):
            session.tensor_write_from_pybuffer(tensors[name].tensor_ref, port, 0)
        start = perf_counter()
        session.execute(model.model_ref, inputs, outputs)
        elapsed = perf_counter() - start
        for name, port in zip(kernel.reads, ports, strict=True):
            assert tensors[name].numpy().tobytes() == port.tobytes()
        result = []
        for name in kernel.writes:
            physical = tensors[name].numpy()
            logical = physical[:len(matrix)].copy()
            assert physical.tobytes() == logical[rows].tobytes(), name
            result.append(logical)
        return result, dict(executed='chip', seconds=elapsed, ports_sha256=_digest(*ports),
                            outputs_sha256=_digest(*result))

    return launch


@pytest.fixture(scope='module')
def cholesky_rhs_records():
    from neuron_sim.runtime import device as _device

    image = machine.image(target='trn2')
    assert _device._DEVICE.is_char_device()
    report = dict(started_utc=datetime.now(UTC).isoformat(), target=image['target'], core=_device._CORE,
                  runtime='nrtpy blocking execute', versions=image['versions'], builds=[], cases=[])
    yield report
    if (path := os.getenv('CHOLESKY_RHS_REPORT')) and len(report['cases']) == 8:
        Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


@pytest.fixture(scope='module', params=[(6, 1), (6, 3), (9, 1), (9, 3)])
def programs(request, cholesky_rhs_records, tmp_path_factory):
    from neuron_sim.primitives.chol import kernel as _chol

    size, count = request.param
    build = dict(nv=size, nrhs=count, sequence={}, independent={})
    sequence = _sequence_launcher(_build(size, count), tmp_path_factory.mktemp('sequence'), build['sequence'])
    single = _workspace(_chol.build(nv=size, nrhs=count), tmp_path_factory.mktemp('single'), build['independent'])
    cholesky_rhs_records['builds'].append(build)
    return size, count, sequence, single


def _verify(active, matrix, forces, outputs, single):
    factors, inverses, flags, answers = outputs
    for history in (factors, inverses, flags):
        for step in range(1, 4):
            assert history[:, step].tobytes() == history[:, 0].tobytes()
    assert answers[:, 0].tobytes() == answers[:, 2].tobytes()
    checks = []
    for step in range(3):
        rhs, solution = forces[:, step], answers[:, step]
        result = factors[:, step + 1], flags[:, step + 1], solution
        step_metrics = _validate(active, matrix, rhs, result)
        step_metrics.pop('active_backward_by_env')
        lower, answer = _reference(matrix, rhs)
        close(result[0], lower.astype(np.float32))
        close(solution, answer.astype(np.float32))
        inverse = 1 / np.diagonal(lower, axis1=1, axis2=2)[..., None]
        step_metrics['inverse_ratio'] = _check_numeric('inverse', inverses[:, step + 1], inverse)
        step_metrics['solution_ratio'] = _check_numeric('solution', solution, answer)
        independent, launch = single(matrix, rhs, False)
        for actual, fresh in zip(result, independent, strict=True):
            assert actual.tobytes() == fresh.tobytes()
        if step:
            with pytest.raises(AssertionError):
                check_residual(matrix, answers[:, step - 1], rhs, 'kernel')
        checks.append(dict(step=step, independent=launch, **step_metrics))
    return dict(solves=checks, stale_rejected=[1, 2])


@pytest.mark.parametrize('nenv', [129, 133])
def test_repeated_rhs(programs, nenv, cholesky_rhs_records):
    size, count, sequence, single = programs
    _, active, matrix, first = next(_systems(nenv, size, count))
    middle = np.roll(first, 1, axis=1)
    middle[::2, :, 0] = 0
    if count > 1:
        middle[:, :, 1] = -first[:, :, 1]
    forces = np.stack((first, middle, first), axis=1)
    case = dict(nv=size, nrhs=count, nenv=nenv, seed=1212 + nenv + size + count,
                orders=np.unique(active.sum(axis=1)).tolist(), batches=[])
    for start in range(0, nenv, 128):
        batch = slice(start, start + 128)
        outputs, launch = sequence(matrix[batch], forces[batch])
        checks = _verify(active[batch], matrix[batch], forces[batch], outputs, single)
        changed = forces[batch].copy()
        inactive = ~active[batch]
        changed[:, 1][inactive] += 4
        other, replay = sequence(matrix[batch], changed)
        for original, repeated in zip(outputs[:3], other[:3], strict=True):
            assert original.tobytes() == repeated.tobytes()
        before, after = outputs[-1], other[-1]
        assert before[:, (0, 2)].tobytes() == after[:, (0, 2)].tobytes()
        assert before[:, 1][~inactive].tobytes() == after[:, 1][~inactive].tobytes()
        assert np.any(before[:, 1][inactive] != after[:, 1][inactive])
        replay['full_backward_error'] = check_residual(matrix[batch], after[:, 1], changed[:, 1], 'kernel')
        case['batches'].append(dict(start=start, sequence=launch, inactive_rhs=replay, **checks))
    cholesky_rhs_records['cases'].append(case)


CASES = [(nenv, size, nrhs) for nenv in (7, 128, 129) for size, nrhs in ((6, 1), (27, 3))]


@pytest.fixture(scope='module')
def factor_extent_records():
    from neuron_sim.primitives.chol import kernel as _chol
    from neuron_sim.runtime import device as _device

    image = machine.image(target='trn2')
    assert _device._DEVICE.is_char_device()
    cases = []
    report = dict(started_utc=datetime.now(UTC).isoformat(), target=image['target'], core=_device._CORE,
                  runtime='nrtpy blocking execute, one model and five fixed tensors per case',
                  scope='standalone Cholesky, disconnected principal blocks; bit 0 is row 0',
                  versions={key: image['versions'][key] for key in ('nki', 'neuronx-cc', 'nrtpy', 'numpy')},
                  kernel_sha256=sha256(Path(_chol.__file__).read_bytes()).hexdigest(), cases=cases)
    yield cases
    if (destination := os.getenv('FACTOR_EXTENT_REPORT')) and len(cases) == len(CASES):
        Path(destination).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def _factor_extent_systems(nenv, size, nrhs, seed):
    env = np.arange(nenv)
    rank = np.random.default_rng(seed).random((nenv, size)).argsort(axis=1)
    rank[::4] = np.arange(size)
    large = rank < (size - env % 3)[:, None]
    small = rank < (env % (size - 2))[:, None]
    assert np.all(small <= large) and np.all(small.sum(1) < large.sum(1))

    def disconnected(mask, offset):
        matrix, rhs = spd_inputs(size, nrhs, nenv, seed + offset)
        matrix[mask[:, :, None] != mask[:, None, :]] = 0
        return matrix, rhs

    first, original = disconnected(large, 1)
    original[~small] += np.broadcast_to((32 + env[:, None, None]), original.shape)[~small]
    reduced, force = disconnected(small, 2)
    inactive = ~small[:, :, None] & ~small[:, None, :]
    reduced[inactive] = first[inactive]
    force[~small] = original[~small]
    restored, fresh = disconnected(large, 3)
    yield 'large', large, first, original
    yield 'small', small, reduced, force
    yield 'regrown', large, restored, fresh
    yield 'tail_matrix', small, np.where(inactive, 8 * reduced, reduced), force
    yield 'tail_rhs', small, reduced, np.where(small[:, :, None], force, -force)
    yield 'repeat_small', small, reduced, force
    yield 'repeat_regrown', large, restored, fresh
    neighbor, other = restored.copy(), fresh.copy()
    neighbor[-1] *= 2
    other[-1, large[-1]] += 7
    yield 'last_env', large, neighbor, other
    yield 'replay_first', large, first, original


def _same(result, reference, rows):
    for actual, expected in zip(result, reference, strict=True):
        assert actual[rows].tobytes() == expected[rows].tobytes()


@pytest.mark.parametrize('nenv,size,nrhs', CASES)
def test_factor_extent(nenv, size, nrhs, tmp_path, factor_extent_records):
    from neuron_sim.primitives.chol import kernel as _chol

    seed = 1524 + 10 * nenv + size
    kernel = _chol.build(nv=size, nrhs=nrhs, G=(nenv + 127) // 128)
    case = dict(nenv=nenv, nv=size, nrhs=nrhs, seed=seed, launches=[])
    launch = _workspace(kernel, tmp_path, case)
    for name, mask, matrix, rhs in _factor_extent_systems(nenv, size, nrhs, seed):
        matrix.setflags(write=False)
        rhs.setflags(write=False)
        result, run = launch(matrix, rhs, False)
        run.update(name=name, orders=mask.sum(1).tolist(), active_bits=(mask @ (1 << np.arange(size))).tolist(),
                   original_sha256=_digest(matrix, rhs), **_validate(mask, matrix, rhs, result))
        case['launches'].append(run)
        if name == 'large':
            first = result
        elif name == 'small':
            small, reduced = mask, result
        elif name == 'regrown':
            restored = result
            grown = mask & ~small
            for previous in (first, reduced):
                assert np.all(np.diagonal(result[0], axis1=1, axis2=2)[grown] !=
                              np.diagonal(previous[0], axis1=1, axis2=2)[grown])
                assert np.all(np.any(result[2][grown] != previous[2][grown], axis=1))
        elif name.startswith('tail_'):
            square = mask[:, :, None] & mask[:, None, :]
            assert result[0][square].tobytes() == reduced[0][square].tobytes()
            assert result[2][mask].tobytes() == reduced[2][mask].tobytes()
            assert np.all(np.any(result[2][~mask] != reduced[2][~mask], axis=1))
        elif name == 'last_env':
            _same(result, restored, slice(None, -1))
            for index in (0, 2):
                assert np.any(result[index][-1, mask[-1]] != restored[index][-1, mask[-1]])
        else:
            baseline = {'repeat_small': reduced, 'repeat_regrown': restored, 'replay_first': first}
            _same(result, baseline[name], slice(None))
    factor_extent_records.append(case)


SIZES = (1, 7, 128, 129)
EDGES = ((0, 1), (2, 4), (4, 5))


@pytest.fixture(scope='module')
def workspace(tmp_path_factory):
    from neuron_sim.runtime import device as _device

    image = machine.image(target='trn2')
    assert _device._DEVICE.is_char_device()
    report = dict(started_utc=datetime.now(UTC).isoformat(), target=image['target'], core=_device._CORE,
                  runtime='nrtpy blocking execute', versions=image['versions'], nv=6, nrhs=2,
                  sequence=['A', 'B', 'A'], build={}, cases=[])
    launch = _sequence_launcher(_build(6, 2), tmp_path_factory.mktemp('aba'), report['build'])
    yield launch, report['cases']
    if (path := os.getenv('CURVATURE_RHS_REPORT')) and len(report['cases']) == len(SIZES) * len(EDGES):
        Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def _inputs(nenv, edge):
    base = np.full((6, 6), 0.25, np.float32)
    np.fill_diagonal(base, np.arange(4, 10))
    changed = base.copy()
    changed[edge] = changed[edge[::-1]] = -1
    assert np.count_nonzero(changed != base) == 2
    scale = 1 + np.arange(nenv, dtype=np.float32)[:, None] / 128
    first = scale * [1, -2, 3, -4, 5, -6]
    second = (3 - scale) * [2, 0, -1, 0, 3, 0]
    third = (scale - 0.5) * [0, 1, 0, 2, 0, -3]
    assert np.all(np.linalg.matrix_rank(np.stack((first, second, third), axis=-1)) == 3)
    outer = np.stack((first, second), axis=-1)
    middle = np.stack((third, 2 * first - second), axis=-1)
    forces = np.stack((outer, middle, outer), axis=1).astype(np.float32)
    return base[None].repeat(nenv, axis=0), changed[None].repeat(nenv, axis=0), forces


def _cholesky_rhs_verify(matrix, forces, outputs):
    factors, inverses, flags, answers = outputs
    assert flags.dtype == np.int32 and not flags.any()
    for history in (factors, inverses, flags):
        for step in range(1, 4):
            assert history[:, step].tobytes() == history[:, 0].tobytes()
    assert answers[:, 0].tobytes() == answers[:, 2].tobytes()
    curvature = matrix.astype(np.float64)
    lower, failed = numpy_ref.factor(curvature)
    assert not failed.any()
    factor = factors[:, 0]
    np.testing.assert_array_equal(np.triu(factor, 1), 0)
    close(factor, lower.astype(np.float32))
    inverse = 1 / lower.diagonal(axis1=1, axis2=2)[..., None]
    actual = factor.astype(np.float64)
    condition = np.linalg.cond(curvature, np.inf)[:, None, None]
    checks = dict(factor_ratio=_check_numeric('lower', factor, lower),
                  inverse_ratio=_check_numeric('inverse', inverses[:, 0], inverse),
                  reconstruction=check_residual(curvature, np.broadcast_to(np.eye(6), curvature.shape),
                                                actual @ actual.swapaxes(1, 2), 'kernel'),
                  max_condition=condition.max(), solves=[])
    bound = 16 * float(np.finfo(np.float32).eps)
    for step in range(3):
        rhs, solution = forces[:, step], answers[:, step]
        force, answer = rhs.astype(np.float64), solution.astype(np.float64)
        expected = numpy_ref.solve(lower, force)
        reference, solved = _reference(matrix, rhs)
        close(factor, reference.astype(np.float32))
        close(solution, solved.astype(np.float32))
        backward = check_residual(curvature, answer, force, 'kernel')
        forward = np.abs(answer - expected) / (bound * condition * (1 + np.abs(expected)))
        scale = np.abs(curvature) @ np.abs(answer) + np.abs(force) + 1
        residual = np.abs(curvature @ answer - force) / (bound * scale)
        assert forward.max() <= 1 and residual.max() <= 1
        if step:
            with pytest.raises(AssertionError):
                check_residual(curvature, answers[:, step - 1], force, 'kernel')
        checks['solves'].append(dict(backward=backward, forward_ratio=forward.max(), residual_ratio=residual.max(),
                                     solution_ratio=_check_numeric('solution', solution, expected)))
    combined = 2 * answers[:, 0, :, 0].astype(np.float64) - answers[:, 0, :, 1]
    checks['linearity_ratio'] = _check_numeric('combination', answers[:, 1, :, 1], combined)
    return checks


@pytest.mark.parametrize('nenv', SIZES)
@pytest.mark.parametrize('edge', EDGES)
def test_curvature_rhs(workspace, nenv, edge):
    launch, cases = workspace
    base, changed, forces = _inputs(nenv, edge)
    case = dict(nenv=nenv, edge=edge, inputs_sha256=_digest(base, changed, forces), batches=[])
    for start in range(0, nenv, 128):
        batch = slice(start, start + 128)
        rhs = forces[batch]
        record = dict(start=start, launches=[])
        for name, matrix in (('base', base[batch]), ('changed', changed[batch]), ('restore', base[batch])):
            outputs, run = launch(matrix, rhs)
            run.update(name=name, **_cholesky_rhs_verify(matrix, rhs, outputs))
            record['launches'].append(run)
            if name == 'base':
                original = outputs
            elif name == 'changed':
                for target, stale in ((matrix, original), (base[batch], outputs)):
                    with pytest.raises(AssertionError, match='lower:'):
                        _check_numeric('lower', stale[0][:, 0], numpy_ref.factor(target.astype(np.float64))[0])
                    for step in range(3):
                        with pytest.raises(AssertionError):
                            check_residual(target, stale[-1][:, step], rhs[:, step], 'kernel')
            else:
                for before, restored in zip(original, outputs, strict=True):
                    assert before.tobytes() == restored.tobytes()
        case['batches'].append(record)
    cases.append(case)


@pytest.fixture(scope='module')
def factor_coupling_switch_records():
    from neuron_sim.runtime import device as _device

    image = machine.image(target='trn2')
    assert _device._DEVICE.is_char_device()
    report = dict(started_utc=datetime.now(UTC).isoformat(), target=image['target'], core=_device._CORE,
                  runtime='nrtpy blocking execute', versions=image['versions'], cases=[])
    yield report['cases']
    if (path := os.getenv('FACTOR_COUPLING_SWITCH_REPORT')) and len(report['cases']) == 8:
        Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def _pair(nenv, size, nrhs):
    _, active, base, rhs = next(_systems(max(5, nenv), size, nrhs))
    active, base, rhs = active[-nenv:], base[-nenv:], rhs[-nenv:]
    first = base * np.eye(size, dtype=np.float32)
    second = first.copy()
    for mask, left, right in zip(active, first, second, strict=True):
        rows = np.flatnonzero(mask)
        if len(rows) < 2:
            continue
        start, middle = rows[:2]
        left[start, middle] = left[middle, start] = 0.5
        right[start, middle] = right[middle, start] = -0.5
        if len(rows) >= 3:
            end = rows[-1]
            left[middle, end] = left[end, middle] = -0.375
            right[start, end] = right[end, start] = 0.375
    np.testing.assert_array_equal(first.diagonal(axis1=1, axis2=2), second.diagonal(axis1=1, axis2=2))
    changed = active.sum(axis=1) >= 2
    moved = active.sum(axis=1) >= 3
    assert moved.any()
    np.testing.assert_array_equal((first * second < 0).any(axis=(1, 2)), changed)
    np.testing.assert_array_equal(((first != 0) != (second != 0)).any(axis=(1, 2)), moved)
    assert np.all((first == second) | (active[:, :, None] & active[:, None, :]))
    return active, first, second, rhs


def _reject(matrix, rhs, lower, solution):
    expected, answer = _reference(matrix, rhs)
    with pytest.raises(AssertionError):
        close(lower, expected.astype(np.float32))
    with pytest.raises(AssertionError):
        close(solution, answer.astype(np.float32))
    with pytest.raises(AssertionError):
        check_residual(matrix, solution, rhs, 'kernel')
    return float(np.max(np.abs(matrix.astype(np.float64) @ solution - rhs)))


@pytest.mark.parametrize('nenv', [1, 7, 128, 129])
@pytest.mark.parametrize('size,nrhs', [(6, 1), (9, 3)])
def test_coupling_switch(nenv, size, nrhs, tmp_path, factor_coupling_switch_records):
    from neuron_sim.primitives.chol import kernel as _chol

    active, first, second, rhs = _pair(nenv, size, nrhs)
    group = (nenv + 127) // 128
    orders = active.sum(axis=1)
    case = dict(nenv=nenv, nv=size, nrhs=nrhs, G=group, seed=1212 + max(5, nenv) + size + nrhs,
                orders=np.unique(orders).tolist(), active_sha256=_digest(active), rhs_sha256=_digest(rhs),
                diagonal_sha256=_digest(first.diagonal(axis1=1, axis2=2)), launches=[])
    launch = _workspace(_chol.build(nv=size, nrhs=nrhs, G=group), tmp_path, case)
    for step, matrix in zip('ABA', (first, second, first), strict=True):
        result, run = launch(matrix, rhs, False)
        checks = _validate(active, matrix, rhs, result)
        checks.pop('active_backward_by_env')
        lower, answer = _reference(matrix, rhs)
        close(result[0], lower.astype(np.float32))
        close(result[2], answer.astype(np.float32))
        run.update(step=step, solution_ratio=_check_numeric('solution', result[2], answer), **checks)
        case['launches'].append(run)
        if len(case['launches']) == 1:
            baseline = result
        elif step == 'B':
            for actual, previous in zip(result[::2], baseline[::2], strict=True):
                np.testing.assert_array_equal((actual != previous).any(axis=(1, 2)), orders >= 2)
            stale = numpy_ref.solve(baseline[0], rhs)
            case['stale_factor_max_abs_residual'] = _reject(matrix, rhs, baseline[0], stale)
            diagonal = matrix.diagonal(axis1=1, axis2=2)
            omitted = np.sqrt(matrix * np.eye(size, dtype=np.float32))
            case['diagonal_only_max_abs_residual'] = _reject(matrix, rhs, omitted, rhs / diagonal[..., None])
        else:
            for actual, previous in zip(result, baseline, strict=True):
                assert actual.tobytes() == previous.tobytes()
    factor_coupling_switch_records.append(case)


BOUND = 16 * float(np.finfo(np.float32).eps)
CHOLESKY_PERMUTATION_SIZES = (6, 9)
BATCHES = (1, 127, 129)


@pytest.fixture(scope='module')
def cholesky_permutation_records():
    from neuron_sim.runtime import device as _device

    image = machine.image(target='trn2')
    assert _device._DEVICE.is_char_device()
    cases = []
    report = dict(started_utc=datetime.now(UTC).isoformat(), target=image['target'], core=_device._CORE,
                  versions={key: image['versions'][key] for key in ('numpy', 'nki', 'neuronx-cc', 'nrtpy')},
                  runtime='nrtpy blocking execute', cases=cases)
    yield cases
    if (path := os.getenv('CHOLESKY_PERMUTATION_REPORT')) and \
            len(cases) == len(CHOLESKY_PERMUTATION_SIZES) * len(BATCHES):
        Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def _program(kernel, directory, case):
    from nki.compiler import driver

    from neuron_sim.runtime import conv as _conv

    compile_neff = driver._compile_bir_to_neff

    def observe(graph, options, inputs):
        args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
        return compile_neff(graph, replace(options, neuronx_cc_args=args), inputs)

    with patch.object(driver, '_compile_bir_to_neff', observe):
        launch = _workspace(kernel, directory, case)
    case['build_sbuf_bytes_per_partition'] = case.pop('sbuf_bytes_per_partition')
    case.update(resources(directory))
    assert 0 < case['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    return launch


def _peak(values):
    index = np.unravel_index(np.argmax(values), values.shape)
    return dict(value=float(values[index]), env=int(index[0]), component=list(map(int, index[1:])))


def _check(stats, name, error, limit):
    ratio = _peak(error / limit)
    assert ratio['value'] <= 1, (name, ratio)
    stats[name] = dict(error=_peak(error), ratio=ratio)


def _backward(matrix, solution, rhs):
    return np.stack([metrics.backward_error(matrix, solution[..., column], rhs[..., column])
                     for column in range(rhs.shape[-1])], axis=-1) / RESIDUAL_ENTRY['floor']


def _equation(matrix, rhs, solution):
    coeff = matrix.astype(np.float64)
    force = rhs.astype(np.float64)
    actual = solution.astype(np.float64)
    reference = np.linalg.solve(coeff, force)
    condition = np.linalg.cond(coeff, np.inf)
    stats = dict(condition=_peak(condition))
    limit = _residual_tolerance(matrix.shape[-1], RESIDUAL_ENTRY['kernel'])
    _check(stats, 'backward', _backward(coeff, actual, force), limit)
    _check(stats, 'residual', np.abs(coeff @ actual - force),
           BOUND * (np.abs(coeff) @ np.abs(actual) + np.abs(force) + 1))
    _check(stats, 'forward', np.abs(actual - reference), BOUND * condition[:, None, None] * (1 + np.abs(reference)))
    return stats


def _reconstruct(matrix, lower):
    factor = lower.astype(np.float64)
    identity = np.broadcast_to(np.eye(matrix.shape[-1]), matrix.shape)
    error = _backward(matrix, identity, factor @ factor.swapaxes(1, 2))
    stats = {}
    _check(stats, 'reconstruction', error, _residual_tolerance(matrix.shape[-1], RESIDUAL_ENTRY['kernel']))
    return stats


def _cholesky_permutation_validate(matrix, rhs, result):
    lower, failed, solution = result
    expected, flags = numpy_ref.factor(matrix)
    answer = numpy_ref.solve(expected, rhs)
    assert not flags.any() and failed.dtype == np.int32
    np.testing.assert_array_equal(failed.reshape(-1), flags)
    np.testing.assert_array_equal(np.triu(lower, 1), 0)
    assert np.all(lower.diagonal(axis1=1, axis2=2) > 0)
    stats = _reconstruct(matrix, lower)
    for name, actual, reference in [('lower32', lower, expected), ('solution32', solution, answer),
                                    ('lower64', lower, np.linalg.cholesky(matrix.astype(np.float64)))]:
        assert actual.dtype == np.float32 and actual.shape == reference.shape and np.isfinite(actual).all()
        _check(stats, name, np.abs(actual.astype(np.float64) - reference), BOUND * (1 + np.abs(reference)))
    stats.update(_equation(matrix, rhs, solution))
    return stats


def _orders(nenv, size):
    identity = np.arange(size)
    cycle = np.roll(identity, 1)
    swap = identity.copy()
    swap[[0, -1]] = swap[[-1, 0]]
    choices = np.stack((identity, cycle, swap))
    for name, order in [('original', identity), ('cycle', cycle), ('swap', swap)]:
        yield name, np.broadcast_to(order, (nenv, size))
    if nenv > 1:
        yield 'mixed', choices[np.arange(nenv) % 3]


@pytest.mark.parametrize('size', CHOLESKY_PERMUTATION_SIZES)
@pytest.mark.parametrize('nenv', BATCHES)
def test_permutation(size, nenv, tmp_path, cholesky_permutation_records):
    from neuron_sim.primitives.chol import kernel as _chol

    seed = 1938 + size + nenv
    matrix, rhs = spd_inputs(size, 2, nenv, seed)
    assert np.all(np.linalg.matrix_rank(rhs.astype(np.float64)) == 2)
    assert np.all(matrix[:, 0, -1] != 0)
    case = dict(nv=size, nenv=nenv, nrhs=2, seed=seed, launches=[])
    kernel = _chol.build(nv=size, nrhs=2, G=(nenv + 127) // 128)
    launch = _program(kernel, tmp_path, case)
    env = np.arange(nenv)[:, None]
    for name, order in _orders(nenv, size):
        block = matrix[env[:, :, None], order[:, :, None], order[:, None, :]]
        force = rhs[env, order]
        result, run = launch(block, force, False)
        run.update(name=name, local=_cholesky_permutation_validate(block, force, result))
        inverse = np.argsort(order, axis=1)
        mapped = result[2][env, inverse]
        run['original'] = _equation(matrix, rhs, mapped)
        case['launches'].append(run)
        if name == 'original':
            baseline = result
        elif name in ('cycle', 'swap'):
            with pytest.raises(AssertionError, match='reconstruction'):
                _reconstruct(matrix[env, order], result[0])
            with pytest.raises(AssertionError, match='backward'):
                _equation(matrix, rhs, result[2])
            wrong, fault = launch(block, rhs, False)
            fault.update(name=name + '_unpermuted_rhs', local=_cholesky_permutation_validate(block, rhs, wrong))
            with pytest.raises(AssertionError, match='backward'):
                _equation(matrix, rhs, wrong[2][env, inverse])
            run['rejected'] = ['matrix_rows_only', 'missing_inverse', 'unpermuted_rhs']
            case['launches'].append(fault)
    restored = block[env[:, :, None], inverse[:, :, None], inverse[:, None, :]]
    original_rhs = force[env, inverse]
    np.testing.assert_array_equal(restored, matrix)
    np.testing.assert_array_equal(original_rhs, rhs)
    replay, run = launch(restored, original_rhs, False)
    for current, first in zip(replay, baseline, strict=True):
        assert current.tobytes() == first.tobytes()
    run.update(name='restored', bitwise_equal_to_original=True)
    case['launches'].append(run)
    cholesky_permutation_records.append(case)


CROSS_TERM_FACTOR_CASES = [(1, 4), (7, 6), (128, 8), (129, 4), (129, 6), (133, 8)]


@pytest.fixture(scope='module')
def cross_term_factor_records():
    from neuron_sim.primitives.chol import kernel as _chol
    from neuron_sim.runtime import device as _device

    image = machine.image(target='trn2')
    assert _device._DEVICE.is_char_device()
    report = dict(started_utc=datetime.now(UTC).isoformat(), target=image['target'], core=_device._CORE,
                  runtime='nrtpy blocking execute', scope='Cholesky chip only, one workspace per ABA',
                  versions={key: image['versions'][key] for key in ('nki', 'neuronx-cc', 'nrtpy', 'numpy', 'mujoco')},
                  kernel_sha256=sha256(Path(_chol.__file__).read_bytes()).hexdigest(), cases=[])
    yield report['cases']
    if (path := os.getenv('CROSS_TERM_FACTOR_REPORT')) and len(report['cases']) == len(CROSS_TERM_FACTOR_CASES):
        Path(path).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def _cross_term_factor_systems(nenv, size, seed):
    rng = np.random.default_rng(seed)
    orders = np.arange(nenv) % (size + 1)
    orders[-1] = size
    rank = rng.random((nenv, size)).argsort(axis=1)
    active = rank < orders[:, None]
    edges = np.tril(rng.uniform(0.12, 0.3, rank.shape + (size,)), -1).astype(np.float32)
    edges *= active[:, :, None] & active[:, None, :]
    first = edges + edges.swapaxes(1, 2)
    indices = np.arange(size)
    first[:, indices, indices] = 3 + first.sum(axis=2)
    rhs = rng.uniform(0.8, 1.2, (nenv, size, 1)).astype(np.float32) * active[:, :, None]
    changed = (orders >= 2) & (np.arange(nenv) % 5 != 3)
    changed[-1] = True
    pair = active & (rank < 2) & changed[:, None]
    flip = pair[:, :, None] & pair[:, None, :] & ~np.eye(size, dtype=bool)
    second = np.where(flip, -first, first)
    np.testing.assert_array_equal(first.diagonal(axis1=1, axis2=2), second.diagonal(axis1=1, axis2=2))
    np.testing.assert_array_equal((first != second).sum(axis=(1, 2)), 2 * changed)
    for matrix in (first, second):
        np.testing.assert_array_equal(matrix, matrix.swapaxes(1, 2))
        assert np.all(np.linalg.eigvalsh(matrix.astype(np.float64)) > 0)
    return active, changed, first, second, rhs


def _negative_controls(matrix, rhs, active, changed, previous):
    from tests.chip.primitives.test_cholesky_matrix_refresh import _reject_wrong_system

    for env in np.flatnonzero(changed):
        rows = np.flatnonzero(active[env])
        block = matrix[env][np.ix_(rows, rows)].astype(np.float64)
        force = rhs[env, rows, 0].astype(np.float64)
        stale = previous[env][np.ix_(rows, rows)].astype(np.float64)
        wrong = np.empty_like(force)
        mujoco.mju_cholSolve(wrong, stale, force)
        _reject_wrong_system(block[None], force[None, :, None], stale[None], wrong[None, :, None])
        diagonal = block.diagonal()
        _reject_wrong_system(block[None], force[None, :, None], np.diag(np.sqrt(diagonal))[None],
                             (force / diagonal)[None, :, None])


@pytest.mark.parametrize('nenv,size', CROSS_TERM_FACTOR_CASES)
def test_cross_term_factor(nenv, size, tmp_path, cross_term_factor_records):
    from neuron_sim.primitives.chol import kernel as _chol
    from tests.chip.primitives.test_cholesky_matrix_refresh import _validate as _cross_term_factor_validate

    seed = 1950 + nenv * 10 + size
    active, changed, first, second, rhs = _cross_term_factor_systems(nenv, size, seed)
    kernel = _chol.build(nv=size, nrhs=1, G=(nenv + 127) // 128)
    case = dict(nenv=nenv, nv=size, nrhs=1, seed=seed, orders=active.sum(axis=1).tolist(),
                active_bits=(active @ (1 << np.arange(size))).tolist(), rhs_sha256=_digest(rhs),
                flipped_pairs=np.argwhere(np.tril(first != second)).tolist(), launches=[])
    launch = _workspace(kernel, tmp_path, case)
    previous = None
    for stage, matrix in [('A', first), ('B', second), ('A_restore', first)]:
        result, run = launch(matrix, rhs, False)
        lower, failed, solution = result
        run.update(stage=stage, matrix_sha256=_digest(matrix),
                   diagonal_sha256=_digest(matrix.diagonal(axis1=1, axis2=2)),
                   lower_sha256=_digest(lower), solution_sha256=_digest(solution), failed_count=int(failed.sum()))
        run.update(_cross_term_factor_validate(matrix, rhs, active, result))
        if previous is not None:
            for current, old in ((lower, previous[0]), (solution, previous[2])):
                np.testing.assert_array_equal(np.any(current != old, axis=(1, 2)), changed)
            _negative_controls(matrix, rhs, active, changed, previous[0])
            run.update(stale_rejected_envs=int(changed.sum()), diagonal_only_rejected_envs=int(changed.sum()))
        if stage == 'A_restore':
            for key in ('ports_sha256', 'outputs_sha256'):
                assert run[key] == case['launches'][0][key]
        case['launches'].append(run)
        previous = result
    cross_term_factor_records.append(case)
