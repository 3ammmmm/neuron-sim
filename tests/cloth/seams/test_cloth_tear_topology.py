"""Reference checks of cloth cuts, then both NKI execution paths against the float32 tear transition.
"""

from itertools import combinations, count
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from numpy.testing import assert_array_equal as equal

from neuron_sim.cloth.seams.cloth_tear_topology.reference import cloth_tear_topology, initialize
from neuron_sim.cloth.seams.cloth_tear_topology.reference import cloth_tear_topology as reference
from tests.support import compiled
from tests.support.chip_probe import resources

FACES = np.array([tri for start in (0, 1, 2, 4, 5, 6, 8, 9, 10)
                  for tri in ((start, start + 1, start + 5), (start + 5, start + 4, start))])
PAIRS = {tuple(sorted(set(first) & set(second))): (left, right)
         for (left, first), (right, second) in combinations(enumerate(FACES), 2)
         if len(set(first) & set(second)) == 2}
EDGES = sorted(PAIRS)
TIP = {(5, 10)}
PATH = {(1, 5), (5, 9), (9, 13)}
BRANCH = PATH | {(4, 5), (5, 6), (6, 7)}
CORNER = {(0, 5)}
CASES = [set(), TIP, CORNER, PATH, BRANCH, {(5, 6), (5, 10), (6, 10)}, set(EDGES)]


@pytest.fixture(params=[np.float64, np.float32])
def dtype(request):
    return request.param


def mesh(dtype, envs=1, capacity=54):
    rng = np.random.default_rng(3201)
    shape = (envs, 16, 3)
    fixed = rng.random(shape[:2]) > .7
    fixed[:, 0] = True
    return initialize(rng.normal(size=shape).astype(dtype), rng.normal(size=shape).astype(dtype), FACES,
                      rng.uniform(.1, 3, (envs, len(FACES))), rng.uniform(.2, 5, shape[:2]), capacity,
                      fixed=fixed, plastic_stretch=rng.uniform(1, 2, (envs, len(FACES), 2)),
                      rest_angle=rng.uniform(-2, 2, (envs, len(EDGES))), seam_active=[True, False, True])


def mask(cuts):
    return np.array([edge in cuts for edge in EDGES])


def same(first, second):
    for before, after in zip(first, second, strict=True):
        equal(before, after, strict=True)


def check(initial, result, env, cuts):
    faces = result.faces[env]
    count = result.count[env]
    equal(np.unique(faces), np.arange(count))
    equal(result.edges, EDGES)
    equal(result.active[env], ~mask(cuts))
    equal(result.plastic_stretch[env], initial.plastic_stretch[env], strict=True)
    equal(result.rest_angle[env], np.where(mask(cuts), 0, initial.rest_angle[env]), strict=True)
    boundary = np.ones_like(FACES, bool)
    for slot, edge in enumerate(EDGES):
        if edge in cuts:
            equal(result.hinges[env, slot], 0)
            continue
        left, right = PAIRS[edge]
        opposite = [next(index for index, node in enumerate(FACES[row]) if node not in edge)
                    for row in (left, right)]
        boundary[[left, right], (np.array(opposite) + 1) % 3] = False
        ordered = np.roll(faces[left], -opposite[0] - 1)
        equal(result.hinges[env, slot], [*ordered, faces[right, opposite[1]]])
    equal(result.boundary[env], boundary)

    area = initial.reference_area[env].astype(float)
    expected = np.zeros(count)
    for node in range(16):
        rows, columns = np.where(FACES == node)
        ids = faces[rows, columns]
        reach = np.eye(len(rows), dtype=bool)
        for first, second in combinations(range(len(rows)), 2):
            common = set(FACES[rows[first]]) & set(FACES[rows[second]])
            if len(common) == 2 and tuple(sorted(common)) not in cuts:
                reach[first, second] = reach[second, first] = True
        for pivot in range(len(rows)):
            reach |= reach[:, pivot, None] & reach[None, pivot, :]
        equal(ids[:, None] == ids, reach)
        assert ids[0] == node
        for target in set(ids):
            for field in ('position', 'velocity', 'fixed'):
                equal(getattr(result, field)[env, target], getattr(initial, field)[env, node], strict=True)
            expected[target] = float(initial.mass[env, node]) * area[rows[ids == target]].sum() / area[rows].sum()
        if len(set(ids)) == 1:
            assert result.mass[env, node] == initial.mass[env, node]

    def ratio(actual, reference):
        bound = 16 * np.finfo(initial.mass.dtype).eps * (1 + abs(reference))
        return np.max(abs(actual - reference) / bound)

    assert result.mass.dtype == initial.mass.dtype
    equal(result.mass[env, count:], 0)
    actual = result.mass[env, :count].astype(float)
    old = initial.mass[env].astype(float)
    momentum = actual @ result.velocity[env, :count].astype(float)
    velocity = initial.velocity[env].astype(float)
    residual = abs(momentum - old @ velocity)
    limit = 16 * np.finfo(initial.mass.dtype).eps * (1 + old @ abs(velocity))
    worst = max(ratio(actual, expected), ratio(actual.sum(), old.sum()), np.max(residual / limit))
    assert worst <= 1
    return worst


@pytest.mark.parametrize('cuts', CASES, ids=['none', 'tips', 'corner', 'through', 'branch', 'loop', 'all'])
def test_fan(dtype, cuts):
    initial = mesh(dtype)
    result, accepted = cloth_tear_topology(initial, mask(cuts))
    equal(accepted, [True])
    check(initial, result, 0, cuts)
    equal(result.seam_active, initial.seam_active)
    again, accepted = cloth_tear_topology(result, mask(cuts))
    equal(accepted, [True])
    same(result, again)


def test_connected_tips_at_capacity(dtype):
    initial = mesh(dtype, capacity=16)
    result, accepted = cloth_tear_topology(initial, mask(TIP))
    equal(accepted, [True])
    equal(result.faces, FACES[None])
    equal(result.mass, initial.mass)
    assert result.boundary.sum() == 14
    assert not result.active[0, EDGES.index((5, 10))]


def test_seam_only(dtype):
    initial = mesh(dtype)
    result, accepted = cloth_tear_topology(initial, seam_release=[True, True, False])
    equal(accepted, [True])
    same(result, initial._replace(seam_active=np.array([[False, False, True]])))


def test_no_interior_edge(dtype):
    points = np.zeros((1, 3, 3), dtype)
    initial = initialize(points, points, [[2, 0, 1]], 1, 0, 3)
    result, accepted = cloth_tear_topology(initial, True)
    equal(accepted, [True])
    same(initial, result)
    assert result.hinges.shape == (1, 0, 4)
    assert result.boundary.all()


def test_moved_copies_and_late_overflow(dtype):
    initial = mesh(dtype, capacity=25)
    split, accepted = cloth_tear_topology(initial, mask(PATH))
    equal(accepted, [True])
    split.position[0, 16:20] += 10
    split.velocity[0, 16:20] -= 5
    split.fixed[0, 16:20] = True
    snapshot = tuple(array.copy() for array in split)
    rejected, accepted = cloth_tear_topology(split, True, True)
    equal(accepted, [False])
    same(rejected, snapshot)
    result, accepted = cloth_tear_topology(split, mask(BRANCH - PATH))
    equal(accepted, [True])
    same(split, snapshot)
    assert result.count[0] == 25
    for field in ('position', 'velocity', 'fixed'):
        equal(getattr(result, field)[0, result.faces[0]], getattr(split, field)[0, split.faces[0]], strict=True)


def test_extend_crack(dtype):
    initial = mesh(dtype)
    state = initial
    cuts = set()
    for event in (TIP, CORNER, PATH, BRANCH, set(EDGES)):
        cuts |= event
        state, accepted = cloth_tear_topology(state, mask(event))
        equal(accepted, [True])
        check(initial, state, 0, cuts)


def test_batch_atomic(dtype):
    initial = mesh(dtype, 129, capacity=20)
    snapshot = tuple(array.copy() for array in initial)
    choices = [PATH, BRANCH, TIP, CORNER, set(EDGES), set()]
    events = [choices[env % len(choices)] for env in range(129)]
    seams = np.arange(129)[:, None] % 3 == np.arange(3)
    result, accepted = cloth_tear_topology(initial, np.array(list(map(mask, events))), seams)
    same(initial, snapshot)
    worst = 0
    for env, event in enumerate(events):
        success = event not in (BRANCH, set(EDGES))
        assert accepted[env] == success
        if not success:
            same([array[env] for array in initial[2:]], [array[env] for array in result[2:]])
        else:
            equal(result.seam_active[env], initial.seam_active[env] & ~seams[env])
            if event == PATH:
                assert result.count[env] == 20
        worst = max(worst, check(initial, result, env, event if success else set()))


@pytest.mark.parametrize('faces', [[[0, 1, 2], [0, 1, 3]], [[0, 1, 2], [0, 3, 4]],
                                   [[0, 1, 2], [1, 0, 3], [0, 1, 4]], [[0, 0, 1]]])
def test_invalid_mesh(dtype, faces):
    points = np.zeros((1, 5, 3), dtype)
    with pytest.raises(ValueError):
        initialize(points, points, faces, 1, 1, 5)


KERNEL_CASES = ('tip', 'fixed', 'branch', 'repeat', 'extend', 'late_overflow', 'mixed', 'seams', 'all', 'single',
                'pair')
LIMIT = 16 * np.finfo(np.float32).eps


def _compiled(state, cuts, seams, folder):
    from nki import _config

    from neuron_sim.cloth.seams.cloth_tear_topology import kernel
    from neuron_sim.runtime import conv as _conv

    model, data = kernel.bind(state, cuts, seams)
    program = kernel.build(model)
    compile_trn2 = compiled.namespace()['compile_trn2']
    chunks = {name: [] for name in program.output_names}
    for batch, args in enumerate(program.batches(data)):
        work = folder / str(batch)
        work.mkdir(parents=True)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, outputs = compile_trn2(program.function, *args, artifacts_dir=str(work), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        assert '--target trn2' in (work / 'log-neuron-cc.txt').read_text()
        stats = resources(work)
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        assert 0 < program.sbuf_peak <= _conv.CAPACITY
        for name, raw in zip(program.output_names, outputs, strict=True):
            host = getattr(data, name)
            assert raw.dtype == (np.float32 if host.dtype == np.float32 else np.int32)
            if host.dtype == bool:
                assert np.isin(raw, [0, 1]).all()
            chunks[name].append(raw.reshape(128, *host.shape[1:]))
    fields = {name: np.concatenate(parts)[:data.nenv].astype(getattr(data, name).dtype)
              for name, parts in chunks.items()}
    accepted = fields.pop('accepted')
    return state._replace(**fields), accepted


def _check(before, actual, accepted, expected, success):
    assert_array_equal(accepted, success, strict=True)
    for name, got, want in zip(actual._fields, actual, expected, strict=True):
        if name != 'mass':
            assert_array_equal(got, want, strict=True, err_msg=name)
        if name not in ('edges', 'sides'):
            assert_array_equal(got[~success], getattr(before, name)[~success], strict=True)
    assert_array_equal(actual.hinges[~actual.active], 0)
    assert_array_equal(actual.rest_angle[~actual.active], 0)
    assert actual.mass.dtype == np.float32 and actual.mass.shape == expected.mass.shape
    mass, old = actual.mass.astype(float), before.mass.astype(float)
    target = expected.mass.astype(float)
    velocity = before.velocity.astype(float)
    momentum = (mass[..., None] * actual.velocity).sum(axis=1)
    terms = old[..., None] * velocity
    ratios = (np.max(abs(mass - target) / (1 + abs(target))),
              np.max(abs(mass.sum(axis=1) - old.sum(axis=1)) / (1 + old.sum(axis=1))),
              np.max(abs(momentum - terms.sum(axis=1)) / (1 + abs(terms).sum(axis=1))))
    assert np.all(np.asarray(ratios) <= LIMIT)


def _exercise(case, run):
    def step(state, cuts=False, seams=False):
        snapshot = tuple(value.copy() for value in state)
        expected, success = reference(state, cuts, seams)
        actual, accepted = run(state, cuts, seams)
        same(state, snapshot)
        _check(state, actual, accepted, expected, success)
        return actual, accepted

    if case == 'single':
        points = np.arange(9, dtype=np.float32).reshape(1, 3, 3)
        initial = initialize(points, -points, [[2, 0, 1]], 1, 0, 3)
        result, accepted = step(initial, True)
        assert accepted.all()
        same(result, initial)
        return
    if case == 'pair':
        points = np.arange(60, dtype=np.float32).reshape(5, 4, 3)
        initial = initialize(points, -points, [[0, 1, 2], [2, 1, 3]], [1., 3.], 1, 6)
        result, accepted = step(initial, np.array([[True], [False], [False], [True], [True]]))
        assert accepted.all()
        assert_array_equal(result.faces[0], [[0, 1, 2], [5, 4, 3]])
        assert_array_equal(result.count, [6, 4, 4, 6, 6])
        return
    if case == 'mixed':
        initial = mesh(np.float32, 129, 20)
        choices = [PATH, BRANCH, TIP, CORNER, set(EDGES), set()]
        events = np.array([mask(choices[index % len(choices)]) for index in range(129)])
        seams = np.arange(129)[:, None] % 3 == np.arange(3)
        result, accepted = step(initial, events, seams)
        assert accepted[0] and not accepted[1] and accepted[128]
        assert result.count[0] == 20 and result.count[128] == 16
        return
    initial = mesh(np.float32, 1 if case == 'tip' else 7, {'tip': 16, 'all': 54}.get(case, 25))
    if case == 'tip':
        result, accepted = step(initial, mask(TIP))
        assert accepted.all() and result.boundary.sum() == 14
        assert_array_equal(result.faces, initial.faces)
        assert_array_equal(result.mass, initial.mass)
    elif case == 'fixed':
        result, _ = step(initial, mask(CORNER))
        assert result.fixed[:, 16].all()
    elif case == 'branch':
        result, accepted = step(initial, mask(BRANCH))
        assert accepted.all() and (result.count == 25).all()
    elif case == 'seams':
        result, _ = step(initial, False, [True, True, False])
        assert not result.seam_active[:, :2].any()
        assert_array_equal(result.faces, initial.faces)
    elif case == 'all':
        result, accepted = step(initial, True, True)
        assert accepted.all() and (result.count == 54).all() and not result.active.any()
    else:
        split, accepted = step(initial, mask(PATH))
        assert accepted.all()
        split.position[:, 16:20] += 10
        split.velocity[:, 16:20] -= 5
        split.fixed[:, 16:20] = True
        if case == 'repeat':
            result, accepted = step(split, mask(PATH))
            assert accepted.all()
            same(result, split)
        elif case == 'extend':
            result, accepted = step(split, mask(BRANCH - PATH))
            assert accepted.all() and (result.count == 25).all()
        else:
            result, accepted = step(split, True, True)
            assert not accepted.any()
            same(result, split)


@pytest.mark.simulator
@pytest.mark.parametrize('case', KERNEL_CASES)
def test_nki(case):
    from neuron_sim.cloth.seams.cloth_tear_topology import kernel
    from tests.support.kernel_contract_checks import simulator_only

    def run(*args):
        with simulator_only():
            return kernel.cloth_tear_topology(*args)

    _exercise(case, run)


@pytest.mark.compiled
@pytest.mark.parametrize('case', KERNEL_CASES)
def test_trn2(case, tmp_path):
    frames = count()

    def run(*args):
        return _compiled(*args, tmp_path / str(next(frames)))

    _exercise(case, run)
