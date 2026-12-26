"""Independent six-row contact replay and exact rigid-step checks, then the kernel against the reference.

The kernel cases cover physical launches, float32 replay and cross-frame state checks.
The compiled cases compile and replay every physical batch, including subsequent history commits.
"""

import re
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.pgs.pgs_rigid_step.reference import ContactHistory, pgs_rigid_step
from neuron_sim.solver.pgs.pgs_rigid_step.reference import pgs_rigid_step as numpy_ref


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _disk(pair, radius):
    length = np.linalg.norm(pair)
    return pair if length <= radius else pair * (radius / length)


def _replay(cvel, inv_mass, inv_inertia, body_id, arm, frame, contact_id, valid, friction, iterations, history):
    count = len(valid)
    size = cvel.size
    inverse = np.zeros((size, size))
    for body, mass in enumerate(inv_mass):
        start = 6 * body
        inverse[start:start + 3, start:start + 3] = inv_inertia[body]
        inverse[start + 3:start + 6, start + 3:start + 6] = np.eye(3) * mass
    jac = np.zeros((6 * count, size))
    for slot in np.flatnonzero(valid):
        for side, body in enumerate(body_id[slot]):
            basis = (2 * side - 1) * frame[slot]
            left, mid, right = arm[slot, side]
            skew = np.array([[0, -right, mid], [right, 0, -left], [-mid, left, 0]])
            block = jac[6 * slot:6 * slot + 6, 6 * body:6 * body + 6]
            block[:3, :3] = -basis @ skew
            block[:3, 3:] = block[3:, :3] = basis
    delta = inverse @ jac.T
    diag = np.diag(jac @ delta).reshape(count, 6)
    live = valid & np.all(diag[:, :3] > 0, axis=1)
    source = np.full(count, -1, dtype=np.intp)
    impulse = np.zeros((count, 6))
    available = {}
    for old in np.flatnonzero(history.valid):
        available.setdefault(history.contact_id[old], old)
    for slot in np.flatnonzero(live):
        old = available.pop(contact_id[slot], -1)
        source[slot] = old
        if old < 0:
            continue
        transform = frame[slot] @ history.frame[old].T
        point, torque = history.impulse[old].reshape(2, 3) @ transform.T
        load = max(0., point[0])
        bounds = friction[slot] * load
        impulse[slot, 0] = load
        impulse[slot, 1:3] = _disk(point[1:], bounds[0])
        impulse[slot, 3:] = np.clip(torque, -bounds[1:], bounds[1:])
    impulse[diag == 0] = 0
    speed = cvel.ravel() + delta @ impulse.ravel()
    forces = [impulse.copy()]
    speeds = [speed.reshape(cvel.shape).copy()]

    def commit(slot, axis, value):
        row = 6 * slot + axis
        speed[:] += delta[:, row] * (value - impulse[slot, axis])
        impulse[slot, axis] = value

    for _ in range(iterations):
        for slot in np.flatnonzero(live):
            start = 6 * slot
            load = max(0., impulse[slot, 0] - jac[start] @ speed / diag[slot, 0])
            commit(slot, 0, load)
            trial = impulse[slot, 1:3] - (jac[start + 1:start + 3] @ speed) / diag[slot, 1:3]
            for axis, value in enumerate(_disk(trial, load * friction[slot, 0]), 1):
                commit(slot, axis, value)
        for slot in np.flatnonzero(live):
            for axis in range(3, 6):
                if diag[slot, axis] > 0:
                    trial = impulse[slot, axis] - jac[6 * slot + axis] @ speed / diag[slot, axis]
                    bound = impulse[slot, 0] * friction[slot, axis - 2]
                    commit(slot, axis, max(-bound, min(bound, trial)))
        forces.append(impulse.copy())
        speeds.append(speed.reshape(cvel.shape).copy())
    return source, live, np.array(forces), np.array(speeds)


def _scene(dtype, nenv):
    rng = np.random.default_rng(2951)

    def batch(values):
        return np.repeat(np.asarray(values)[None], nenv, axis=0)

    cvel = rng.uniform(-.5, .5, (nenv, 4, 6)).astype(dtype)
    cvel[:, 1, 3] -= 1
    cvel[:, 2, 4] -= 1
    mass = batch([0, .75, 1, 0]).astype(dtype)
    inertia = mass[..., None, None] * np.array([[1, .25, 0], [.25, .75, -.125], [0, -.125, .5]], dtype)
    pairs = batch([[0, 1], [1, 2], [2, 1], [0, 3], [3, 2]])
    arm = rng.uniform(-.5, .5, (nenv, 5, 2, 3)).astype(dtype)
    frame = np.tile(np.eye(3, dtype=dtype), (nenv, 5, 1, 1))
    frame[:, 1] = np.roll(frame[:, 1], -1, axis=1)
    frame[:, 2] = [[.6, .8, 0], [-.8, .6, 0], [0, 0, 1]]
    ids = batch([8, 2, 7, 4, 9])
    valid = np.ones_like(ids, dtype=bool)
    valid[1::3, 4] = False
    pairs[~valid] = -99
    frame[~valid] = arm[~valid] = np.nan
    friction = rng.uniform(.05, .45, (nenv, 5, 4)).astype(dtype)
    friction[~valid] = np.nan
    previous = rng.uniform(-.4, .4, (nenv, 6, 6)).astype(dtype)
    previous[..., 0] += .5
    old_frame = np.tile(np.eye(3, dtype=dtype), (nenv, 6, 1, 1))
    old_frame[:, 1] = [[1, 0, 0], [0, .6, .8], [0, -.8, .6]]
    history = ContactHistory(batch([7, 8, 4, 8, 9, 12]), batch([True, True, True, True, False, True]),
                             old_frame, previous)
    return (cvel, mass, inertia, pairs, arm, frame, ids, valid, friction), history


def _check(actual, expected, dtype):
    assert actual.dtype == dtype
    error = np.abs(actual - expected)
    bound = 16 * np.finfo(dtype).eps * (1 + np.abs(expected))
    ratio = np.max(error / bound, initial=0.)
    assert ratio <= 1, ratio
    return ratio


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('iterations', [0, 1, 2, 5])
def test_dense_rounds(dtype, nenv, iterations):
    args, history = _scene(dtype, nenv)
    for field in (*args, *history):
        field.flags.writeable = False
    with np.errstate(all='raise'):
        result = pgs_rigid_step(*args, iterations, history)
    references = []
    for env in range(nenv):
        def wide(array, env=env):
            return array[env].astype(float) if array.dtype.kind == 'f' else array[env]

        old = ContactHistory(*map(wide, history))
        references.append(_replay(*map(wide, args), iterations, old))
    source, live, forces, speeds = map(np.stack, zip(*references, strict=True))
    np.testing.assert_array_equal(result.source, source, strict=True)
    np.testing.assert_array_equal(result.history.valid, live, strict=True)
    np.testing.assert_array_equal(result.history.contact_id, np.where(live, args[6], 0), strict=True)
    np.testing.assert_array_equal(result.history.frame, np.where(live[..., None, None], args[5], 0), strict=True)
    np.testing.assert_array_equal(result.history.impulse, result.impulse, strict=True)
    np.testing.assert_array_equal(result.impulse[~live], 0)
    np.testing.assert_array_equal(result.round_impulse.swapaxes(1, 2)[~live], 0)
    fixed = args[1] == 0
    np.testing.assert_array_equal(result.cvel[fixed], args[0][fixed], strict=True)
    np.testing.assert_array_equal(result.round_cvel.swapaxes(1, 2)[fixed],
                                  np.repeat(args[0][fixed, None], iterations, axis=1), strict=True)
    _check(result.round_impulse, forces[:, 1:], dtype)
    _check(result.impulse, forces[:, -1], dtype)
    _check(result.round_cvel, speeds[:, 1:], dtype)
    _check(result.cvel, speeds[:, -1], dtype)


@pytest.mark.parametrize('reverse', [False, True])
def test_fixed_and_limits(dtype, reverse):
    args, _ = _scene(dtype, 1)
    cvel, mass, inertia, pairs, arm, _, _, valid, friction = args
    valid[:, 1:] = False
    pairs[0, 0] = [1, 0] if reverse else [0, 1]
    mass[0, 1] = 1
    inertia[0, 1] = np.eye(3)
    arm.fill(0)
    friction[0, 0] = [.5, .25, .125, .5]
    cvel.fill(0)
    cvel[0, 0, 3] = .5
    sign = -1 if reverse else 1
    cvel[0, 1] = cvel[0, 0] + sign * np.array([2, -1, .25, -4, -3, 4])
    result = pgs_rigid_step(*args, 1)
    tangent = np.array([3, -4], dtype) * dtype(2 / 5)
    np.testing.assert_array_equal(result.impulse[0, 0], np.array([4, *tangent, -1, .5, -.25], dtype))
    np.testing.assert_array_equal(result.cvel[0, 0], cvel[0, 0])
    expected = cvel[0, 0] + sign * np.array([1, -.5, 0, 0, -3 + tangent[0], 4 + tangent[1]], dtype)
    np.testing.assert_array_equal(result.cvel[0, 1], expected)


def test_claim_rotate_retire(dtype):
    args, old = _scene(dtype, 1)
    args[6][0] = [8, 8, 7, 4, 9]
    old.frame[0, 1] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    old.impulse[0, 1] = [4, 3, 4, 2, 3, 4]
    args[8][0, 0] = [1.25, .25, .5, 1]
    first = pgs_rigid_step(*args, 0, old)
    np.testing.assert_array_equal(first.source, [[1, -1, 0, -1, -1]])
    np.testing.assert_array_equal(first.impulse[0, 0], [4, -4, 3, 1, -2, 3])
    np.testing.assert_array_equal(first.impulse[0, [1, 3, 4]], 0)
    args[7][:] = False
    empty = pgs_rigid_step(*args, 2, first.history)
    for field in empty.history:
        np.testing.assert_array_equal(field, 0)
    np.testing.assert_array_equal(empty.cvel, args[0])
    args[7][:] = True
    again = pgs_rigid_step(*args, 0, empty.history)
    np.testing.assert_array_equal(again.source, -1)
    np.testing.assert_array_equal(again.impulse, 0)
    np.testing.assert_array_equal(again.cvel, args[0])


def test_zero_spin_response(dtype):
    args, old = _scene(dtype, 1)
    args[2].fill(0)
    for rounds in (0, 3):
        result = pgs_rigid_step(*args, rounds, old)
        np.testing.assert_array_equal(result.impulse[..., 3:], 0)
        np.testing.assert_array_equal(result.cvel[..., :3], args[0][..., :3])


def test_no_slots(dtype):
    args, old = _scene(dtype, 7)
    result = pgs_rigid_step(*args[:3], *(field[:, :0] for field in args[3:]), 2, old)
    assert result.impulse.shape == (7, 0, 6)
    np.testing.assert_array_equal(result.cvel, args[0], strict=True)


def test_shared_chain_and_next_frame(dtype):
    args, _ = _scene(dtype, 1)
    cvel, mass, _, _, arm, frame, ids, valid, friction = args
    valid[:, 2:] = False
    mass[0, 1] = 1
    cvel.fill(0)
    cvel[0, 1:3, 3] = [-2, -4]
    arm.fill(0)
    frame[0, 1] = np.eye(3)
    friction.fill(0)
    solved = pgs_rigid_step(*args, 2)
    np.testing.assert_array_equal(solved.round_impulse[0, :, :2, 0], [[2, 2], [4, 3]])
    np.testing.assert_array_equal(solved.round_cvel[0, :, 1:3, 3], [[-2, -2], [-1, -1]])
    ids[0, :2] = ids[0, 1::-1].copy()
    args[3][0, :2] = args[3][0, 1::-1].copy()
    warm = pgs_rigid_step(*args, 0, solved.history)
    np.testing.assert_array_equal(warm.source, [[1, 0, -1, -1, -1]])
    np.testing.assert_array_equal(warm.impulse[0, :2, 0], [3, 4])
    np.testing.assert_array_equal(warm.cvel, solved.cvel)


CASES = [('dense', 1, 0), ('dense', 7, 1), ('dense', 129, 2), ('dense', 7, 3),
         ('cold', 7, 2), ('cold', 1, 0), ('chain', 1, 1), ('chain', 7, 2),
         ('rotate', 7, 0), ('rotate', 1, 2), ('fixed', 7, 1), ('no_spin', 7, 2),
         ('reverse', 1, 1), ('empty', 7, 2), ('reorder', 7, 2), ('retire', 129, 0), ('twist', 7, 2)]


def _inputs(case, nenv):
    args, history = _scene(np.float32, nenv)
    cvel, mass, inertia, bodies, arm, frame, ids, valid, friction = args
    ids[:, 0] += 2**45
    history.contact_id[:, 1] += 2**45
    if case == 'dense':
        return args, history
    count = 0 if case == 'empty' else 2
    args = (*args[:3], *(field[:, :count] for field in args[3:]))
    history = ContactHistory(*(field[:, :count] for field in history))
    if case in ('chain', 'twist', 'reverse', 'cold'):
        history = None
    if case in ('chain', 'twist'):
        mass[:, 1] = 1
        cvel.fill(0)
        cvel[:, 1:3, 3] = [-2, -4]
        arm.fill(0)
        frame[:, 1] = np.eye(3)
        friction.fill(0)
        if case == 'twist':
            inertia[:, 1:3] = np.eye(3)
            cvel[:, 1:3, 0] = [-2, -4]
            friction[:, :, 1] = 2
    elif case == 'rotate':
        ids[:, 1] = ids[:, 0]
        history.frame[:, 1] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
        history.impulse[:, 1] = [4, 3, 4, 2, 3, 4]
        friction[:, 0] = [1.25, .25, .5, 1]
    elif case == 'fixed':
        cvel[:, 0, 0] = -0.
        bodies[:, 0] = [0, 3]
        ids[:, 1] = ids[:, 0]
    elif case == 'no_spin':
        inertia.fill(0)
    elif case == 'reverse':
        bodies[:, 0] = [1, 0]
        valid[:, 1] = False
        mass[:, 1] = 1
        inertia[:, 1] = np.eye(3)
        arm.fill(0)
        friction[:, 0] = [.5, .25, .125, .5]
        cvel.fill(0)
        cvel[:, 1] = [-2, 1, -.25, 4, 3, -4]
    elif case in ('retire', 'reorder'):
        ids[:, 1] = 7
        valid[1::3, 0] = False
        if nenv > 128:
            valid[128, 1] = False
    return args, history


def _compare(name, actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == np.float32
    for classify in (np.isnan, np.isposinf, np.isneginf):
        np.testing.assert_array_equal(classify(actual), classify(expected))
    reference = expected.astype(np.float64)
    finite = np.isfinite(reference)
    ratio = np.zeros(reference.shape)
    bound = (abs(reference[finite]) + 1) * 16 * np.finfo(np.float32).eps
    ratio[finite] = abs(actual[finite] - reference[finite]) / bound
    if ratio.size:
        assert ratio.max() <= 1


def _run(kernel, launch, args, iterations, history, reference_history):
    expected = numpy_ref(*args, iterations, reference_history)
    nenv = len(args[0])
    inputs = args if history is None else (*args, *history)
    data = SimpleNamespace(nenv=nenv, **dict(zip(kernel.reads, inputs, strict=False)))
    batches = []
    for ports in kernel.batches(data):
        outputs = launch(kernel, ports)
        if not isinstance(outputs, tuple):
            outputs = (outputs,)
        for name, value in zip(kernel.output_names, outputs, strict=True):
            assert value.shape[:2] == (128, kernel.G)
            assert value.dtype == (np.int32 if name in ('source', 'history_id', 'history_valid') else np.float32)
        batches.append(kernel.unpack(outputs))
    assert len(batches) == (nenv + 128 * kernel.G - 1) // (128 * kernel.G)
    actual = {}
    fields = (expected.source, expected.impulse, expected.cvel, *expected.history,
              expected.round_impulse, expected.round_cvel)
    for name, reference in zip(kernel.writes, fields, strict=True):
        if name not in kernel.output_names:
            assert reference.size == 0
            actual[name] = np.empty_like(reference)
            continue
        values = np.concatenate([batch[name] for batch in batches]).reshape(-1, *reference.shape[1:])[:nenv]
        if name in ('source', 'history_id', 'history_valid', 'history_frame'):
            np.testing.assert_array_equal(values, reference)
        else:
            _compare(name, values, reference)
        actual[name] = values.astype(reference.dtype, copy=False)
    live = actual['history_valid']
    np.testing.assert_array_equal(actual['impulse'][~live], 0)
    np.testing.assert_array_equal(actual['history_impulse'], actual['impulse'])
    fixed = (args[1] == 0) & ~args[2].any(axis=(-1, -2))
    np.testing.assert_array_equal(actual['cvel'][fixed].view(np.uint32), args[0][fixed].view(np.uint32))
    if iterations:
        for name in ('impulse', 'cvel'):
            np.testing.assert_array_equal(actual['round_' + name][:, -1], actual[name])
        np.testing.assert_array_equal(actual['round_impulse'].swapaxes(1, 2)[~live], 0)
        np.testing.assert_array_equal(actual['round_cvel'].swapaxes(1, 2)[fixed].view(np.uint32),
                                      np.repeat(args[0][fixed, None], iterations, axis=1).view(np.uint32))
    return SimpleNamespace(**actual), expected.history


def exercise(launch, case, nenv, iterations):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.pgs.pgs_rigid_step import kernel as pgs_rigid_step

    args, history = _inputs(case, nenv)
    kernel = pgs_rigid_step.build(nbody=args[0].shape[1], ncon=args[7].shape[1], iterations=iterations,
                                  nold=0 if history is None else history.valid.shape[1])
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    result, reference = _run(kernel, launch, args, iterations, history, history)
    if case == 'twist':
        np.testing.assert_array_equal(result.round_impulse[0, :, :, 3], [[2, 2], [4, 3]])
        np.testing.assert_array_equal(result.round_cvel[0, :, 1:3, 0], [[-2, -2], [-1, -1]])
    elif case == 'chain':
        np.testing.assert_array_equal(result.round_impulse[0, :, :, 0], [[2, 2], [4, 3]][:iterations])
        np.testing.assert_array_equal(result.round_cvel[0, :, 1:3, 3], [[-2, -2], [-1, -1]][:iterations])
    elif case == 'rotate' and not iterations:
        np.testing.assert_array_equal(result.source[0], [1, -1])
        np.testing.assert_array_equal(result.impulse[0, 0], [4, -4, 3, 1, -2, 3])
    elif case == 'fixed':
        np.testing.assert_array_equal(result.source[0], [-1, 1])
    elif case == 'no_spin':
        np.testing.assert_array_equal(result.impulse[..., 3:], 0)
        np.testing.assert_array_equal(result.cvel[..., :3], args[0][..., :3])
    elif case in ('reorder', 'retire'):
        for step in range(1 if case == 'reorder' else 2):
            history = ContactHistory(result.history_id, result.history_valid, result.history_frame,
                                     result.history_impulse)
            args[0][:] *= -.5
            if case == 'retire':
                args[7][:] = bool(step)
            else:
                for field in args[3:]:
                    field[:] = field[:, ::-1].copy()
                args[5][:, :, 1:] *= -1
                args[7][:, 1] = True
            result, reference = _run(kernel, launch, args, iterations, history, reference)
            if case == 'retire':
                np.testing.assert_array_equal(result.source, -1)
                np.testing.assert_array_equal(result.impulse, 0)
                np.testing.assert_array_equal(result.cvel, args[0])
            else:
                np.testing.assert_array_equal(result.source[0], [1, 0])


def _simulate(kernel, ports):
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        return kernel.simulate_batch(*ports)


@pytest.mark.simulator
@pytest.mark.parametrize('case,nenv,iterations', CASES)
def test_rigid_step(case, nenv, iterations):
    exercise(_simulate, case, nenv, iterations)


@pytest.mark.compiled
@pytest.mark.parametrize('case,nenv,iterations', CASES)
def test_compiled_rigid_step(case, nenv, iterations, tmp_path, monkeypatch):
    from neuronxcc.proto import ir_debug_info_pb2

    from tests.support import compiled

    monkeypatch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
    monkeypatch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
    compiler = compiled.fresh()
    batches = count()

    def launch(kernel, ports):
        folder = tmp_path / str(next(batches))
        folder.mkdir()
        neff, outputs = compiler.compile_trn2(kernel.function, *ports, artifacts_dir=str(folder),
                                               simulate_compiled=True)
        counts = compiler.instruction_counts(folder)
        assert Path(neff).stat().st_size and counts
        if case != 'empty':
            assert counts['TENSOR_REDUCE'] > 0
        queues = {}
        for path in (folder / 'sg00').glob('debug_info_asm_*.dbg'):
            info = ir_debug_info_pb2.ir_debug_info.FromString(path.read_bytes())
            queues[path.stem.removeprefix('debug_info_asm_')] = len(info.instructions)
        log = (folder / 'log-neuron-cc.txt').read_text()
        # The compiler log must report the DGE scan and the DMA ring spill (same pass/fail as reading the groups).
        assert re.search(r'(\d+) DGE instructions were scanned', log)
        assert re.search(r'DMA Ring Spill\s*│\s*(\S+)', log)
        return outputs

    exercise(launch, case, nenv, iterations)
