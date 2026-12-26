"""Closed-form and independent history/assembly checks for breakable seams, then the kernel against the reference.

The kernel cases compare independent device and reference histories on a shared seam graph.
"""

import subprocess
from importlib.metadata import distribution
from math import hypot
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cloth.seams.cloth_seam_damage.reference import advance
from neuron_sim.cloth.seams.cloth_seam_damage.reference import advance as reference
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources

EDGES = np.array([[[0, 1], [2, 3]], [[0, 1], [3, 4]], [[1, 5], [4, 2]]])
COORD = [[0.25, 0.5], [0.75, 0.125], [1, 0]]
equal = np.testing.assert_array_equal


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def pull(dtype, height, **kwargs):
    position = np.zeros((1, 4, 3), dtype=dtype)
    position[:, 2:, 1] = height
    return advance(position, np.zeros_like(position), EDGES[:1], COORD[:1], 1, 0, **kwargs)


@pytest.mark.parametrize('height, rate, dt, expected', [
    (0, 1, 1, 0.25), (1, 1, 1, 0.25), (2, 1, 1, 0.25),
    (4, 0, 1, 0.25), (4, 1, 0, 0.25), (-4, 0.5, 0.5, 0.5),
    (5, 1, 0.5, 1), (10, 1, 1, 1),
])
def test_piecewise(dtype, height, rate, dt, expected):
    result = pull(dtype, height, strength=2, rate=rate, dt=dt, damage=0.25)
    equal(result.damage, [[expected]])
    equal(result.failed, [[expected == 1]])
    trial = np.array([[[[0, height, 0], [0, -height, 0]]]])
    equal(result.trial_force, trial)
    equal(result.point_force, trial * (1 - expected))
    nodes = np.zeros((1, 4, 3))
    nodes[0, :, 1] = np.array([0.75, 0.25, -0.5, -0.5]) * height * (1 - expected)
    equal(result.node_force, nodes)


def test_failure_withdraws_both_sides(dtype):
    history = 0
    for height, damage, force in [(4, 0.25, 3), (1, 0.25, 0.75), (4, 0.5, 2),
                                  (7, 1, 0), (-1, 1, 0), (8, 1, 0)]:
        result = pull(dtype, height, strength=2, rate=1, dt=0.25, damage=history)
        equal(result.damage, [[damage]])
        equal(result.failed, [[damage == 1]])
        equal(result.trial_force[0, 0, :, 1], [height, -height])
        equal(result.node_force[0, :, 1], np.array([0.75, 0.25, -0.5, -0.5]) * force)
        equal(result.point_force[0, 0, :, 1], [force, -force])
        history = result.damage


def test_local_reset_and_shared_survivor(dtype):
    position = np.zeros((2, 5, 3), dtype=dtype)
    position[:, 2:, 0] = 4
    position.setflags(write=False)
    edges = EDGES[:2].copy()
    edges.setflags(write=False)
    args = position, np.zeros_like(position), edges, COORD[:2], 1, 0, [1, 2], 1, 0.25
    first = advance(*args, damage=[[0.5, 0], [0, 1]])
    equal(first.damage, [[1, 0.25], [0.75, 1]])
    equal(first.node_force[..., 0], [[0.75, 2.25, 0, -2.625, -0.375], [0.75, 0.25, -0.5, -0.5, 0]])
    first.damage.setflags(write=False)
    second = advance(*args, damage=first.damage, reset=[[True, False], [False, True]],
                     active=[[True, True], [False, False]])
    equal(second.damage, [[0.75, 0.5], [0.75, 0]])
    equal(second.failed, False)
    equal(second.node_force[0, :, 0], [1.25, 1.75, -0.5, -2.25, -0.25])
    equal(second.trial_force[1], 0)
    equal(second.node_force[1], 0)
    third = advance(*args, damage=second.damage)
    equal(third.damage, [[1, 0.75], [1, 0.25]])
    equal(third.node_force[1], first.node_force[0])


def test_damping_only(dtype):
    velocity = np.zeros((1, 4, 3), dtype=dtype)
    velocity[:, 2:] = [3, 4, 0]
    result = advance(np.zeros_like(velocity), velocity, EDGES[:1], COORD[:1], 0, 2, 5, 1, 0.5)
    equal(result.damage, [[0.5]])
    equal(result.point_force[0, 0], [[3, 4, 0], [-3, -4, 0]])


def test_empty(dtype):
    state = np.ones((7, 5, 3), dtype=dtype)
    result = advance(state, state, EDGES[:0], 0, 1, 1, 1, 1, 1)
    assert result.damage.shape == result.failed.shape == (7, 0)
    assert result.point_force.shape == result.trial_force.shape == (7, 0, 2, 3)
    equal(result.node_force, np.zeros_like(state))


@pytest.mark.parametrize('field, value', [('strength', 0), ('strength', np.inf), ('rate', -1),
                                          ('dt', np.nan), ('damage', -0.1), ('damage', 1.1)])
def test_invalid(field, value):
    params = dict(strength=1, rate=1, dt=1)
    params[field] = value
    with pytest.raises(ValueError):
        pull(np.float64, 4, **params)


@pytest.mark.parametrize('rate', [0, 1])
def test_nan_row_keeps_history(dtype, rate):
    position = np.zeros((2, 4, 3), dtype=dtype)
    position[:, 2:, 1] = 4
    position[0, 2] = np.nan
    result = advance(position, np.zeros_like(position), EDGES[:1], COORD[:1], 1, 0, strength=2, rate=rate,
                     dt=0.25, damage=0.25)
    assert np.isfinite(result.damage).all()
    equal(result.damage[0], [0.25])
    equal(result.failed, False)
    alone = advance(position[1:], np.zeros_like(position[1:]), EDGES[:1], COORD[:1], 1, 0, strength=2,
                    rate=rate, dt=0.25, damage=0.25)
    equal(result.damage[1], alone.damage[0])
    equal(result.node_force[1], alone.node_force[0])


def test_nan_row_reference_steps():
    """A diverged environment must not refuse the batch on the reference path."""
    from neuron_sim.cloth.core import cloth_step_state as state
    from tests.cloth.core.test_cloth_batch_state import binding, masks, shuffled
    from tests.cloth.core.test_cloth_step_entry import _mixed_reference

    model = state.bind(binding(np.float32))
    ids = np.arange(2)

    def initial(diverged):
        raw = shuffled(model.binding, ids, masks(ids + 1), 341)
        if diverged:
            stitched = raw.seam_edges[0][raw.seam_active[0]]
            raw.position[0, stitched[0, 0, 0]] = np.nan
        return state.pack(model, raw)

    clean, broken = initial(False), initial(True)
    assert broken.seam_active.any(axis=1).all()
    frames = {}
    for name, data in (('clean', clean), ('broken', broken)):
        frames[name] = [data]
        for _ in range(2):
            frames[name].append(_mixed_reference(model, frames[name][-1]))
    for frame in frames['broken'][1:]:
        assert np.isfinite(frame.seam_damage).all()
    for after, expected in zip(frames['broken'][1:], frames['clean'][1:], strict=True):
        for name in state.STATE + state.SCRATCH:
            equal(getattr(after, name)[1], getattr(expected, name)[1], err_msg=name)


@pytest.mark.parametrize('envs', [1, 7, 129])
def test_independent_history(dtype, envs):
    rng = np.random.default_rng(170)
    coords = np.array([[0.17, 0.61], [0.82, 0.36], [1, 0]], dtype=dtype)
    incidence = np.zeros((3, 6))
    for seam, sides in enumerate(EDGES):
        for side, (start, end) in enumerate(sides):
            fraction = float(coords[seam, side])
            sign = 1 if side == 0 else -1
            incidence[seam, start] += sign * (1 - fraction)
            incidence[seam, end] += sign * fraction
    stiffness = np.array([1.3, 0.7, 1.1], dtype=dtype)
    damping = np.array([0.24, 0.41, 0.19], dtype=dtype)
    strength = np.array([0.36, 0.82, 1.37], dtype=dtype)
    rate = np.array([0.8, 1.2, 1.6], dtype=dtype)
    offset = rng.uniform(-0.2, 0.2, (envs, 3, 3)).astype(dtype)
    history = np.zeros((envs, 3))
    actual = history.astype(dtype)
    peak = 0
    near = 0
    for step, amplitude in enumerate([1.1, 0.2, 1.7, 1.4, 0.3], 1):
        position = rng.uniform(-amplitude, amplitude, (envs, 6, 3)).astype(dtype)
        velocity = rng.uniform(-1, 1, position.shape).astype(dtype)
        active = rng.random(history.shape) > 0.15
        reset = (rng.random(history.shape) < 0.3) & (step == 4)
        result = advance(position, velocity, EDGES, coords, stiffness, damping, strength, rate,
                         0.25, actual, offset, active, reset)
        actual = result.damage
        trial = -(incidence @ position + offset) * stiffness[:, None] - (incidence @ velocity) * damping[:, None]
        trial[~active] = 0
        for env, seam in np.ndindex(history.shape):
            if reset[env, seam]:
                history[env, seam] = 0
            load = hypot(*trial[env, seam])
            limit = float(strength[seam])
            if history[env, seam] < 1 and load > limit:
                increment = float(rate[seam]) * (load - limit) / (4 * limit)
                total = history[env, seam] + increment
                near += int(abs(total - 1) < 32 * np.finfo(dtype).eps)
                history[env, seam] = 1 if total >= 1 else total
        force = trial * (1 - history[..., None])
        nodes = incidence.T @ force
        equal(result.failed, history == 1)
        assert result.failed.dtype == np.bool_
        equal(result.point_force[result.failed | ~active], 0)
        equal(result.trial_force[~active], 0)
        for observed, ref, scale in [
            (result.trial_force, np.stack([trial, -trial], axis=2), None),
            (actual, history, None),
            (result.point_force, np.stack([force, -force], axis=2), None),
            (result.node_force, nodes, abs(incidence.T) @ abs(force)),
        ]:
            assert observed.dtype == dtype and observed.shape == ref.shape
            magnitude = 1 + abs(ref) if scale is None else step * (1 + scale)
            bound = 16 * np.finfo(dtype).eps * magnitude
            ratio = np.max(abs(observed - ref) / bound)
            assert ratio <= 1
            peak = max(peak, ratio)
    assert near == 0


TOL = 16 * np.finfo(np.float32).eps


@pytest.fixture(scope='module', params=[pytest.param('level1', marks=pytest.mark.simulator),
                                        pytest.param('level2', marks=pytest.mark.compiled)])
def run(request, tmp_path_factory):
    from nki import _config

    from neuron_sim.cloth.seams.cloth_seam_damage import kernel
    from neuron_sim.runtime.conv import CAPACITY, Kernel
    from tests.support.kernel_contract_checks import simulator_only

    if request.param == 'level1':
        def simulate(**fields):
            with simulator_only():
                return kernel.advance(**fields)

        return simulate

    program = kernel.build(edges=EDGES, nnode=7)
    folder = tmp_path_factory.mktemp('seam')
    compiler = compiled_support.namespace()
    work = folder / 'sg00'
    root = distribution('neuronx-cc').locate_file('neuronxcc')
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(5)]
    command = []

    def launch(self, *args):
        assert self is program
        first = None
        if not command:
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,debug_info_writer'):
                neff, first = compiler['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                                       simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            stats = resources(folder)
            assert 0 < stats['sbuf_bytes_per_partition'] <= program.sbuf_peak <= CAPACITY
            bir, = work.glob('bir_debug.*after-debug_info_writer*.json')
            command.extend([root / 'starfish/bin/walrus_driver', '--program-dir', folder, '-i', bir.name,
                            '--pass=bir_sim', '--enable-birsim=true', '--enable-check-outputs=false',
                            '--birsim-write-outputs=true', '--enable-new-backend=true',
                            '--unified-backend-and-legacy-codegen', '--act-root-json',
                            root / 'pwp/pwp_bin_trainium/act_info.json', '--dve-root-json',
                            root / 'dve/dve_bin_gen3/dve_info.json'])
        for name, array in zip(program.reads, args, strict=True):
            np.save(work / f'{name}.npy', array)
        for path in outputs:
            path.unlink()
        subprocess.run(command, cwd=work, check=True, timeout=30)
        result = tuple(np.load(path) for path in outputs)
        if first is not None:
            for actual, initial in zip(result, first, strict=True):
                equal(actual, initial, strict=True)
        assert result[2].dtype == np.int32 and ((result[2] == 0) | (result[2] == 1)).all()
        return result

    def compiled(**fields):
        with patch.object(kernel, 'build', return_value=program) as build, patch.object(
            Kernel, 'simulate_batch', autospec=True, side_effect=launch
        ) as calls:
            actual = kernel.advance(**fields)
        build.assert_called_once_with(G=1, edges=EDGES, nnode=7)
        assert calls.call_count == (len(fields['position']) + 127) // 128
        return actual

    return compiled


def _check(actual, expected, fields, step, device):
    assert actual._fields == expected._fields
    equal(actual.failed, expected.failed, strict=True)
    active = np.broadcast_to(fields['active'], expected.failed.shape)
    equal(actual.trial_force[~active], 0)
    equal(actual.point_force[~active | expected.failed], 0)
    equal(actual.point_force[:, :, 1], -actual.point_force[:, :, 0])
    equal(actual.node_force[:, 6], 0)
    history = np.where(fields['reset'], 0, fields['damage'])
    equal(actual.damage[~active], np.where(fields['reset'], 0, device)[~active])
    norm = np.linalg.norm(expected.trial_force[:, :, 0], axis=-1)
    total = history + fields['dt'] * fields['rate'] * np.maximum(norm / fields['strength'] - 1, 0)
    near = np.count_nonzero((history < 1) & (abs(total - 1) < 2 * TOL))
    assert near <= total.size * 0.01
    fraction = np.asarray(fields['coordinate'], np.float32)
    weights = np.stack((1 - fraction, fraction), axis=-1)
    scale = np.zeros_like(expected.node_force, dtype=np.float64)
    np.add.at(scale, (slice(None), EDGES), weights[..., None] * abs(expected.point_force[..., None, :]))
    for name in ('trial_force', 'damage', 'point_force', 'node_force'):
        got, want = getattr(actual, name), getattr(expected, name)
        assert got.shape == want.shape and got.dtype == want.dtype == np.float32
        bound = TOL * (step * (1 + scale) if name == 'node_force' else 1 + abs(want.astype(np.float64)))
        error = abs(got.astype(np.float64) - want)
        ratio = error / bound
        worst = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio.max() <= 1, (name, worst, got[worst], want[worst])


@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('case', ['fracture', 'mixed', 'damping', 'frozen'])
def test_history(run, nenv, case):
    env = np.arange(nenv)[:, None]
    rng = np.random.default_rng(117 + nenv)
    position = np.zeros((nenv, 7, 3), np.float32)
    velocity = np.zeros_like(position)
    history = np.zeros((nenv, 3), np.float32)
    fields = dict(position=position, velocity=velocity, edges=EDGES, coordinate=COORD, stiffness=1., damping=0.,
                  strength=np.array([2, 10, 4], np.float32), rate=1., dt=0.25, active=True, reset=False)
    if case == 'frozen':
        history[:] = [1, 0.375, 0.625]
    device = history.copy()
    for step, height in enumerate([4, 9, -1, 3, 1] if case == 'fracture' else [1, 2], 1):
        if case == 'fracture':
            position[:, 2:5, 1] = height
            if step == 2 and nenv == 129:
                position[-1, 2:5, 1] = 8
            fields['reset'] = (env % 3 == 0) & (np.arange(3) == 0) & (step == 5)
        elif case == 'mixed':
            position[:] = rng.uniform(-1, 1, position.shape)
            velocity[:] = rng.uniform(-2, 2, velocity.shape)
            fields.update(coordinate=[[0.17, 0.61], [0.82, 0.36], [1, 0]],
                          stiffness=np.array([1.3, 0.7, 1.1], np.float32), damping=0.24,
                          strength=np.array([0.63, 0.82, 1.37], np.float32), rate=0.8,
                          rest_gap=rng.uniform(-0.2, 0.2, history.shape + (3,)).astype(np.float32),
                          active=rng.random(history.shape) > 0.15, reset=rng.random(history.shape) < 0.2)
        elif case == 'damping':
            velocity[:, 2:5] = [3, 4, 0]
            fields.update(stiffness=0., damping=2., strength=5., dt=0.5,
                          active=(env + np.arange(3) + step) % 3 != 0, reset=step == 2)
        else:
            position[:, 2:5, 0] = 12 + env / 128
            fields.update(dt=0. if step == 1 else 1., rate=0. if step == 2 else 1.,
                          active=np.array([True, False, True]), stiffness=[1, np.nan, 2],
                          reset=(np.arange(3) == 1) & (step == 2))
        device.setflags(write=False)
        actual = run(**fields, damage=device)
        expected = reference(**fields, damage=history)
        _check(actual, expected, dict(fields, damage=history), step, device)
        if case == 'fracture':
            equal(actual.damage[:, 0], [0.25, 1, 1, 1][step - 1] if step < 5 else (env[:, 0] % 3 != 0))
            equal(actual.trial_force[:, 0, 0, 1], position[:, 2, 1])
            if 2 <= step <= 4:
                equal(actual.node_force[:, 0, 1], position[:, 2, 1] * 0.25)
        device, history = actual.damage, expected.damage


def test_reenable_without_reset(run):
    position = np.zeros((129, 7, 3), np.float32)
    position[:, 2:5, 1] = 1
    history = np.zeros((129, 3), np.float32)
    history[:, 0] = 1
    device = history.copy()
    fields = dict(position=position, velocity=np.zeros_like(position), edges=EDGES, coordinate=COORD,
                  stiffness=1., damping=0., strength=2., rate=1., dt=0.25)
    reset = np.zeros_like(history, dtype=bool)
    for step in range(1, 4):
        reset[-1, 0] = step == 3
        fields.update(active=[step > 1, False, False], reset=reset)
        actual = run(**fields, damage=device)
        expected = reference(**fields, damage=history)
        _check(actual, expected, dict(fields, damage=history), step, device)
        equal(actual.failed[:, 0], ~reset[:, 0])
        equal(actual.trial_force[:, 0, 0, 1], float(step > 1))
        equal(actual.node_force[~reset[:, 0]], 0)
        if step == 3:
            assert np.any(actual.node_force[-1])
        device, history = actual.damage, expected.damage
