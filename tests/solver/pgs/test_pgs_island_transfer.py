"""Independent component merging and dense row-space replay across frames, then replay independent reference and device histories through successive frames."""

from types import SimpleNamespace

import numpy as np
import pytest

from neuron_sim.solver.pgs.pgs_island_transfer.reference import CONTACT, EQUALITY, LIMIT, IslandHistory, IslandTransfer, pgs_island_transfer
from tests.constraint.core.test_efc_jac import compile_program

CASES = ('bridge', 'slots', 'retire', 'invalid', 'rotation', 'reset', 'empty', 'unresponsive')
exact = np.testing.assert_array_equal


def _scene(dtype, count=1, step=0):
    rng = np.random.default_rng(980 + step)
    pairs = [(1, 2), (0, 1), (3, 4), (0, 4), (2, 3), (0, 5)]
    shape = (count, len(pairs))
    mass = np.tile([0, 1, .75, 1.25, .5, 0, 1], (count, 1)).astype(dtype)
    inertia = np.tile([[1, .125, 0], [.125, .75, 0], [0, 0, 1.25]], (count, 7, 1, 1)).astype(dtype)
    inertia[:, [0, 5]] = 0
    frame = np.tile(np.eye(3, dtype=dtype), (*shape, 1, 1))
    if step == 1:
        frame[:, 1] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    jac = np.zeros((*shape, 3, 2, 6), dtype=dtype)
    jac[..., 1, 3:] = frame
    jac[..., 0, 3:] = -frame
    jac[..., :3] = np.cross(rng.normal(0, .2, (*shape, 1, 2, 3)), jac[..., 3:])
    active = np.ones(shape, bool)
    active[:, 4] = step == 1
    active[1::4, 4] = step != 1
    active[2::4, 2] = step != 1
    active[3::7] = False
    bias = rng.normal(0, .3, (*shape, 3)).astype(dtype)
    bias[..., 0] -= dtype(.6)
    order = [[0, 1, 2, 3, 4, 5], [2, 4, 3, 1, 0, 5], [3, 1, 0, 2, 5, 4]][step]
    data = dict(body_id=np.tile(pairs, (count, 1, 1)), efc_J=jac, bias=bias, efc_active=active,
                row_id=np.tile([7, 7, 8, 7, 9, 10], (count, 1)), frame=frame,
                kind=np.tile([EQUALITY, CONTACT, CONTACT, LIMIT, LIMIT, EQUALITY], (count, 1)),
                friction=rng.uniform(.15, .8, shape).astype(dtype))
    return dict(cvel=rng.normal(0, .2, (count, 7, 6)).astype(dtype), inv_mass=mass, inv_inertia=inertia,
                **{name: value[:, order] for name, value in data.items()})


def _disk(triple, coefficient):
    triple[0] = max(0., triple[0])
    length = np.linalg.norm(triple[1:])
    if length > coefficient * triple[0]:
        triple[1:] = triple[1:] / length * (coefficient * triple[0])


def _reference(data, iterations, cache):
    mass, inertia, ends = data['inv_mass'], data['inv_inertia'], data['body_id']
    active, kinds = data['efc_active'], data['kind']
    free = data['cvel'].astype(float).ravel()
    inverse = np.zeros((free.size, free.size))
    owners = np.full(len(mass), -1)
    for body in range(len(mass)):
        offset = 6 * body
        inverse[offset:offset + 3, offset:offset + 3] = inertia[body]
        inverse[offset + 3:offset + 6, offset + 3:offset + 6] = mass[body] * np.eye(3)
        if inverse[offset:offset + 6].any():
            owners[body] = body
    for first, second in ends[active]:
        lower, upper = sorted(owners[[first, second]])
        if lower >= 0:
            owners[owners == upper] = lower
    labels = np.full(len(active), -1)
    labels[active] = owners[ends[active]].max(axis=1)
    source = np.full_like(labels, -1)
    valid = np.zeros_like(active)
    seed = np.zeros((len(active), 3))
    impulse = np.zeros_like(seed)
    velocity = free.copy()
    updated = {}
    for owner in set(labels) - {-1}:
        rows = np.flatnonzero(labels == owner)
        basis = np.zeros((3 * len(rows), free.size))
        for index, row in enumerate(rows):
            width = 3 if kinds[row] == CONTACT else 1
            for side, body in enumerate(ends[row]):
                basis[3 * index:3 * index + width, 6 * body:6 * body + 6] = data['efc_J'][row, :width, side]
        response = inverse @ basis.T
        matrix = basis @ response
        rhs = -data['bias'][rows].ravel() - basis @ free
        diagonal = matrix.diagonal()
        keys = {}
        for index, row in enumerate(rows):
            start = 3 * index
            width = 3 if kinds[row] == CONTACT else 1
            if min(diagonal[start:start + width]) <= 0:
                continue
            valid[row] = True
            key = (data['row_id'][row], tuple(ends[row]), kinds[row])
            keys[row] = key
            if key in cache:
                source[row], value = cache.pop(key)
                if width == 3:
                    seed[row] = data['frame'][row] @ value
                    _disk(seed[row], data['friction'][row])
                else:
                    seed[row, 0] = value
        force = seed[rows].ravel()
        for _ in range(iterations):
            for index, row in enumerate(rows):
                if not valid[row]:
                    continue
                start = index * 3
                force[start] += (rhs[start] - matrix[start] @ force) / diagonal[start]
                if kinds[row] != EQUALITY:
                    force[start] = max(0., force[start])
                if kinds[row] == CONTACT:
                    tangent = slice(start + 1, start + 3)
                    force[tangent] += (rhs[tangent] - matrix[tangent] @ force) / diagonal[tangent]
                    _disk(force[start:start + 3], data['friction'][row])
        velocity += response @ force
        impulse[rows] = force.reshape(-1, 3)
        for row, key in keys.items():
            value = impulse[row] @ data['frame'][row] if kinds[row] == CONTACT else impulse[row, 0]
            updated.setdefault(key, (row, value))
    return updated, (owners, labels, source, valid, seed, impulse, velocity.reshape(-1, 6))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('iterations', [1, 4])
def test_merge_split(dtype, count, iterations):
    caches = [{} for _ in range(count)]
    history = None
    maxima = np.zeros(3)
    for step in range(3):
        scene = _scene(dtype, count, step)
        result = pgs_island_transfer(**scene, iterations=iterations, history=history)
        history = result.history
        expected = []
        for env in range(count):
            data = {name: value[env] for name, value in scene.items()}
            caches[env], fields = _reference(data, iterations, caches[env])
            expected.append(fields)
        owners, labels, source, valid, warm, impulse, velocity = map(np.stack, zip(*expected, strict=True))
        exact(result.body_island, owners)
        exact(result.row_island, labels)
        exact(result.source, source)
        exact(history.valid, valid)
        exact(history.impulse[~valid], 0)
        exact(result.warmstart[source < 0], 0)
        exact(result.cvel[:, [0, 5, 6]], scene['cvel'][:, [0, 5, 6]])
        exact(owners[0, 1:5], [1, 1, 1, 1] if step == 1 else [1, 1, 3, 3])
        for index, (actual, reference) in enumerate(((result.warmstart, warm), (history.impulse, impulse),
                                                      (result.cvel, velocity))):
            assert actual.dtype == dtype
            ratio = abs(actual.astype(float) - reference) / (16 * np.finfo(dtype).eps * (1 + abs(reference)))
            assert np.all(ratio <= 1), ratio.max()
            maxima[index] = max(maxima[index], ratio.max())


def _simple(dtype, ids, kinds):
    size = len(ids)
    scene = _scene(dtype)
    for name in scene.keys() - {'cvel', 'inv_mass', 'inv_inertia'}:
        scene[name] = scene[name][:, :size].copy()
    scene['cvel'][:] = 0
    scene['body_id'][:] = (0, 1)
    scene['efc_J'][:] = 0
    scene['efc_J'][..., 1, 3:] = np.eye(3)
    scene['bias'][:] = 0
    scene['row_id'][0] = ids
    scene['kind'][0] = kinds
    scene['friction'][:] = 1
    return scene


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_slot_claim(dtype):
    data = _simple(dtype, [3, 4, 5], [EQUALITY, LIMIT, EQUALITY])
    data['bias'][0, :, 0] = [2, -1, -3]
    old = pgs_island_transfer(**data, iterations=1).history
    exact(old.impulse[0, :, 0], [-2, 3, 2])
    data['row_id'][0] = [4, 3, 3]
    data['kind'][0] = [LIMIT, EQUALITY, EQUALITY]
    result = pgs_island_transfer(**data, history=old, iterations=0)
    exact(result.source, [[1, 0, -1]])
    exact(result.history.impulse[0, :, 0], [3, -2, 0])
    exact(result.cvel[0, 1, 3], 1)
    exact(result.warmstart, result.history.impulse)
    exact(old.row_id, [[3, 4, 5]])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('empty', [True, False])
def test_retire_and_return(dtype, empty):
    data = _simple(dtype, [6], [CONTACT])
    data['bias'][0, 0] = [-2, 1, 0]
    first = pgs_island_transfer(**data, iterations=1)
    exact(first.history.impulse, [[[2, -1, 0]]])
    gap = _simple(dtype, [], []) if empty else _simple(dtype, [6], [CONTACT])
    gap['efc_active'][:] = False
    gap['body_id'][:] = -1
    gap['efc_J'][:] = np.nan
    middle = pgs_island_transfer(**gap, history=first.history, iterations=2)
    exact(middle.cvel, gap['cvel'])
    exact(middle.history.valid, False)
    last = pgs_island_transfer(**data, history=middle.history, iterations=0)
    exact(last.source, -1)
    exact(last.history.impulse, 0)
    exact(last.cvel, data['cvel'])


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_contact_rotation_and_release(dtype):
    data = _simple(dtype, [12], [CONTACT])
    data['bias'][0, 0] = [-4, -3, 0]
    first = pgs_island_transfer(**data, iterations=1)
    data['frame'][0, 0] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
    data['efc_J'][0, 0, :, 1, 3:] = data['frame'][0, 0]
    data['friction'][:] = .25
    data['bias'][:] = 1
    result = pgs_island_transfer(**data, history=first.history, iterations=1)
    exact(result.warmstart, [[[4, 0, -1]]])
    exact(result.history.impulse, 0)
    exact(result.cvel, 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_rotation_only_bridge(dtype):
    data = _simple(dtype, [1, 2], [EQUALITY, CONTACT])
    data['inv_mass'][0, 1] = 0
    data['inv_inertia'][0, 1] = np.eye(3)
    data['body_id'][0, 0] = [1, 2]
    data['efc_J'][0, 0, 0, 0, 2] = -1
    data['bias'][0, 0, 0] = -1.75
    data['bias'][0, 1, 0] = -2
    data['efc_J'][0, 1, :2, 1, :3] = np.eye(3)[:2]
    first = pgs_island_transfer(**data, iterations=1)
    exact(first.body_island[0, 1:3], [1, 1])
    exact(first.row_island, [[1, 1]])
    exact(first.history.valid, [[True, False]])
    exact(first.history.impulse[0, 1], 0)
    exact(first.cvel[0, 1, 2], -1)
    exact(first.cvel[0, 2, 3], .75)
    data['efc_active'][0, 0] = False
    data['efc_J'][0, 1, 2, 1, 2] = 1
    second = pgs_island_transfer(**data, history=first.history, iterations=1)
    exact(second.body_island[0, 1:3], [1, 2])
    exact(second.source, -1)
    exact(second.cvel[0, 1], [2, 0, 0, 0, 0, 0])
    exact(second.cvel[0, 2], 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('change', ['kind', 'pair', 'response', 'nonfinite'])
def test_invalid_history(dtype, change):
    data = _simple(dtype, [22], [LIMIT])
    data['bias'][..., 0] = -2
    old = pgs_island_transfer(**data, iterations=1).history
    if change == 'kind':
        data['kind'][:] = EQUALITY
    elif change == 'pair':
        data['body_id'][:] = (0, 2)
    elif change == 'response':
        data['efc_J'][:] = 0
    else:
        old.impulse[:] = np.nan
    result = pgs_island_transfer(**data, history=old, iterations=0)
    exact(result.source, -1)
    exact(result.history.valid, change != 'response')
    exact(result.history.impulse, 0)
    exact(result.cvel, 0)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_island_isolation(dtype):
    data = _scene(dtype, 129)
    old = pgs_island_transfer(**data, iterations=2).history
    result = pgs_island_transfer(**data, history=old, iterations=3)
    data['bias'][-1, 0, 0] += 10
    changed = pgs_island_transfer(**data, history=old, iterations=3)
    exact(changed.cvel[:-1], result.cvel[:-1])
    exact(changed.history.impulse[:-1], result.history.impulse[:-1])
    exact(changed.body_island[-1], [-1, 1, 1, 3, 3, -1, 6])
    exact(changed.cvel[-1, 3:], result.cvel[-1, 3:])
    exact(changed.history.impulse[-1, 2:], result.history.impulse[-1, 2:])
    assert changed.cvel[-1, 2, 3] != result.cvel[-1, 2, 3]


def _frames(case):
    if case == 'bridge':
        for step in range(3):
            yield _scene(np.float32, 7, step), 2
    elif case == 'slots':
        high = 2**30
        data = _simple(np.float32, [high, high + 1, high], [EQUALITY] * 3)
        data['bias'][0, :, 0] = [2, -1, -3]
        yield data, 1
        data['row_id'][0] = [high + 1, high, high]
        yield data, 0
    elif case in ('retire', 'empty'):
        data = _simple(np.float32, [6], [CONTACT])
        data['bias'][0, 0] = [-2, 1, 0]
        yield data, 1
        gap = _simple(np.float32, [6, 7], [CONTACT, LIMIT]) if case == 'retire' else _simple(np.float32, [], [])
        gap['efc_active'][:] = False
        gap['body_id'][:] = -1
        gap['efc_J'][:] = np.nan
        yield gap, 1
        yield data, 0
    elif case == 'invalid':
        data = _simple(np.float32, list(range(5)), [LIMIT] * 5)
        data['bias'][0, :, 0] = -np.arange(1, 6)
        yield data, 1
        data['kind'][0, 0] = EQUALITY
        data['body_id'][0, 1] = [1, 0]
        data['efc_J'][0, 2] = 0
        data['row_id'][0, 3] = -9
        yield data, 0
    elif case == 'rotation':
        data = _simple(np.float32, [12, 13], [CONTACT, EQUALITY])
        data['inv_mass'][0, 2] = 0
        data['body_id'][0, 1] = [1, 2]
        data['efc_J'][0, 1, 0, 1, 2] = 1
        data['bias'][0] = [[-4, -3, 0], [-1, 0, 0]]
        yield data, 1
        data['frame'][0, 0] = [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
        data['efc_J'][0, 0, :, 1, 3:] = data['frame'][0, 0]
        data['friction'][:] = .25
        data['bias'][:] = 1
        yield data, 1
    elif case == 'unresponsive':
        data = _simple(np.float32, [4], [LIMIT])
        data['bias'][0, 0, 0] = -2
        yield data, 1
        data = _simple(np.float32, [4, 4, 4], [LIMIT, CONTACT, LIMIT])
        data['body_id'][0, 1] = [1, 2]
        data['efc_J'][0, 0] = 0
        data['efc_J'][0, 1, 2] = 0
        yield data, 0
    else:
        data = _simple(np.float32, [1, 2], [CONTACT, LIMIT])
        data['bias'][0] = [[-2, 1, 1], [-3, 0, 0]]
        data = {name: np.repeat(value, 129, axis=0) for name, value in data.items()}
        data['bias'][:, 0, 0] -= np.arange(129) / 128
        yield data, 1
        yield data, 0


def _run(data, history, iterations, folder):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.pgs.pgs_island_transfer import kernel as device

    count, rows = data['kind'].shape
    fields = {} if history is None else dict(zip(device.HISTORY, history, strict=True))
    state = SimpleNamespace(nenv=count, **data, **fields)
    kernel = device.build(nbody=data['cvel'].shape[1], rows=rows, iterations=iterations,
                          history_rows=0 if history is None else history.valid.shape[1])
    parts = []
    for index, args in enumerate(kernel.batches(state)):
        if folder is None:
            with _testing.simulator_only():
                result = kernel.simulate_batch(*args)
        else:
            dest = folder / str(index)
            dest.mkdir(parents=True)
            result, seconds, counts = compile_program(kernel, args, dest)
            assert counts['TENSOR_REDUCE'] and counts['COPY_PREDICATED']
        parts.append(result)
    shapes = ((data['cvel'].shape[1],), (rows,), (rows,), (rows, 3), data['cvel'].shape[1:],
              (rows,), (rows,), (rows, 2), (rows,), (rows, 3, 3), (rows, 3))
    outputs = []
    batches = dict(zip(kernel.output_names, zip(*parts, strict=True), strict=True))
    for index, (name, shape) in enumerate(zip(kernel.writes, shapes, strict=True)):
        dtype = np.float32 if index in (3, 4, 9, 10) else np.int32
        if name in batches:
            array = np.concatenate(batches[name]).reshape(-1, *shape)[:count]
        else:
            assert 0 in shape
            array = np.empty((count, *shape), dtype)
        assert array.dtype == dtype
        outputs.append(array)
    return IslandTransfer(*outputs[:5], IslandHistory(*outputs[5:]))


def _check(actual, expected, data):
    for got, ref in zip((*actual[:3], *actual.history[:5]), (*expected[:3], *expected.history[:5]), strict=True):
        exact(got, ref)
    fixed = expected.body_island == -1
    exact(actual.cvel[fixed].view(np.uint32), data['cvel'][fixed].view(np.uint32))
    exact(actual.history.impulse[~expected.history.valid], 0)
    exact(actual.warmstart[expected.source == -1], 0)
    for name, got, ref in (('warm', actual.warmstart, expected.warmstart), ('cvel', actual.cvel, expected.cvel),
                           ('impulse', actual.history.impulse, expected.history.impulse)):
        if not ref.size:
            exact(got, ref)
            continue
        ratio = abs(got.astype(float) - ref) / ((1 + abs(ref.astype(float))) * 16 * np.finfo(np.float32).eps)
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, got[worst], ref[worst])


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('level', ['nki', 'trn2'])
def test_transfer(tmp_path, case, level):
    previous = reference = None
    for step, (data, iterations) in enumerate(_frames(case)):
        if step and case == 'reset':
            for history in (previous, reference):
                history.valid[-1] = False
                history.impulse[7, 0, 1] = np.nan
                history.impulse[8, 1, 2] = np.inf
        expected = pgs_island_transfer(**data, history=reference, iterations=iterations)
        actual = _run(data, previous, iterations, None if level == 'nki' else tmp_path / str(step))
        _check(actual, expected, data)
        if step and case == 'slots':
            exact(actual.source, [[1, 0, -1]])
            exact(actual.warmstart[0, :, 0], [3, -2, 0])
        if step and case == 'reset':
            exact(actual.source[[0, 7, 8, 127, 128]], [[0, 1], [-1, 1], [0, -1], [0, 1], [-1, -1]])
        previous, reference = actual.history, expected.history
