"""Independent two-step checks in edge coordinates and projected hinge rays, then the kernel against the reference.

Kernel part: two independent state trajectories through NKI and the lowered trn2 program.
"""

import os
import subprocess
from importlib.metadata import distribution
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.cloth.core.cloth_full_step.reference import cloth_full_step
from neuron_sim.cloth.core.cloth_full_step.reference import cloth_full_step as numpy_ref
from tests.support.chip_probe import resources

FACES = np.array([[0, 1, 2], [1, 0, 3], [2, 1, 4]])
HINGES = np.array([[0, 1, 2, 3], [2, 1, 0, 4]])
REFERENCE = [[0, 0, 0], [1, 0, 0], [0.25, 1, 0], [0.75, -1, 0], [1.5, 0.75, 0]]


def _elastic(rest, points, lam, mu):
    basis = rest[1:] - rest[0]
    metric = basis @ basis.T
    inverse = np.linalg.inv(metric)
    edges = points[1:] - points[0]
    change = (edges @ edges.T - metric) / 2
    raised = inverse @ change
    stress = (lam * np.trace(raised) * np.eye(2) + 2 * mu * raised) @ inverse
    incidence = np.array([[-1, 1, 0], [-1, 0, 1]])
    return -0.5 * np.sqrt(np.linalg.det(metric)) * incidence.T @ stress @ edges


def _bend(points, stiffness, rest):
    edge = points[1] - points[0]
    axis = edge / np.linalg.norm(edge)
    motions = np.eye(12).reshape(12, 4, 3)
    edge_motion = motions[:, 1] - motions[:, 0]

    def ray_and_rate(index):
        side = points[index] - points[0]
        fraction = (side @ edge) / (edge @ edge)
        ray = side - fraction * edge
        motion = motions[:, index] - motions[:, 0] - fraction * edge_motion
        return ray, motion @ np.cross(axis, ray) / (ray @ ray)

    left, left_rate = ray_and_rate(2)
    right, right_rate = ray_and_rate(3)
    angle = np.arctan2(axis @ np.cross(left, -right), left @ -right)
    error = np.arctan2(np.sin(angle - rest), np.cos(angle - rest))
    return -stiffness * error * (right_rate - left_rate).reshape(4, 3)


def _wind(points, speeds, wind, density, normal_coeff, tangent_coeff):
    base, side = points[1:] - points[0]
    length = np.linalg.norm(base)
    along = base / length
    across = side - (side @ along) * along
    height = np.linalg.norm(across)
    across /= height
    flow = wind - speeds.mean(axis=0)
    tangent = (flow @ along) * along + (flow @ across) * across
    normal = flow - tangent
    return density * length * height / 12 * (
        normal_coeff * np.linalg.norm(normal) * normal + tangent_coeff * np.linalg.norm(tangent) * tangent
    )


def _reference(rest, position, velocity, mass, fixed, dt, params):
    load = -params['damping'] * velocity
    scale = abs(load)
    for env, (points, speeds) in enumerate(zip(position, velocity, strict=True)):
        for index, face in enumerate(FACES):
            elastic = _elastic(rest[face], points[face], params['lame_lambda'][index], params['lame_mu'][index])
            wind = _wind(points[face], speeds[face], params['wind'][env, index], params['density'],
                         params['normal_coeff'], params['tangent_coeff'])
            load[env, face] += elastic + wind
            scale[env, face] += abs(elastic) + abs(wind)
        for index, hinge in enumerate(HINGES):
            bend = _bend(points[hinge], params['bending_stiffness'][index], params['rest_angle'][index])
            load[env, hinge] += bend
            scale[env, hinge] += abs(bend)
    reaction = np.zeros_like(load)
    reaction[fixed] = -load[fixed]
    speed = params['target_velocity'].copy()
    points = params['target_position'].copy()
    speed[~fixed] = velocity[~fixed] + dt * load[~fixed] / mass[~fixed, None]
    points[~fixed] = position[~fixed] + dt * speed[~fixed]
    return load, reaction, speed, points, scale


def reference_check(actual, expected, scale, steps=1):
    bound = 16 * np.finfo(actual.dtype).eps * steps * (scale + 1)
    ratio = np.max(abs(actual.astype(np.float64) - expected) / bound)
    assert ratio <= 1


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('count', [1, 7])
@pytest.mark.parametrize('case', ['flat', 'stretch', 'fold', 'gust', 'fixed', 'moving', 'combined'])
def test_two_steps(dtype, count, case):
    rest = np.array(REFERENCE, dtype=dtype)
    position = np.tile(rest, (count, 1, 1))
    velocity = np.zeros_like(position)
    factor = np.linspace(0.7, 1.3, count, dtype=dtype)
    if case in ('fold', 'combined', 'moving'):
        position[:, 3, 2] = 0.6 * factor
    if case in ('stretch', 'combined', 'fixed'):
        position[:, 4, 0] += 0.23 * factor
    if case in ('gust', 'combined', 'moving'):
        velocity[:, 2] = factor[:, None] * dtype([0.31, -0.17, 0.52])
        velocity[:, 0, 1] = -0.2
    fixed = np.zeros(position.shape[:2], dtype=bool)
    if case in ('fixed', 'moving', 'combined'):
        fixed[:, :2] = True
        fixed[1::2, 4] = True
    mass = np.tile(dtype([1.3, 0.7, 0.9, 1.2, 1.1]), (count, 1))
    mass[fixed] = 0
    dt = dtype(0.085)
    elastic = case not in ('fold', 'gust')
    bending = case not in ('stretch', 'gust')
    params = dict(
        lame_lambda=dtype([0.45, 0.62, 0.33]) * elastic, lame_mu=dtype([0.82, 0.54, 0.71]) * elastic,
        bending_stiffness=dtype([0.67, 0.41]) * bending, rest_angle=dtype([0.12, -0.08]) * (case == 'combined'),
        density=dtype(1.18 if case in ('gust', 'fixed', 'moving', 'combined') else 0),
        normal_coeff=dtype(1.4), tangent_coeff=dtype(0.27), damping=dtype(0.13 if case == 'combined' else 0),
        target_position=position.copy(), target_velocity=np.zeros_like(position),
    )
    expected_pos, expected_vel = position.astype(float), velocity.astype(float)
    for step, flow in enumerate(([0.4, -0.2, 1.7], [-0.8, 0.55, -1.1]), 1):
        params['wind'] = factor[:, None, None] * dtype(flow) * dtype([1, 0.85, 1.12])[:, None]
        if case == 'moving':
            params['target_position'][:, 1, 2] = 0.22 * step
            params['target_velocity'][:, 0, 0] = -0.37 * step
        expected = _reference(rest.astype(float), expected_pos, expected_vel, mass.astype(float), fixed,
                              float(dt), {name: value.astype(float) for name, value in params.items()})
        force, reaction, expected_vel, expected_pos, scale = expected
        position.setflags(write=False)
        velocity.setflags(write=False)
        result = cloth_full_step(rest, FACES, HINGES, position, velocity, mass, fixed, dt, **params)
        for field in result:
            assert field.dtype == dtype and field.shape == position.shape
        reference_check(result.total_force, force, scale, step)
        reference_check(result.reaction, reaction, scale, step)
        reference_check(result.velocity, expected_vel, abs(expected_vel))
        reference_check(result.position, expected_pos, abs(expected_pos))
        np.testing.assert_array_equal(result.reaction[~fixed], 0)
        np.testing.assert_array_equal(result.position[fixed], params['target_position'][fixed])
        np.testing.assert_array_equal(result.velocity[fixed], params['target_velocity'][fixed])
        if case == 'flat':
            np.testing.assert_array_equal(result.total_force, 0)
            np.testing.assert_array_equal(result.position, position)
            np.testing.assert_array_equal(result.velocity, velocity)
        position, velocity = result.position, result.velocity


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('degenerate', [False, True])
def test_single_face_fixed_edge(dtype, degenerate):
    rest = np.array([[0, 0, 0], [1, 0, 0], [0, 0 if degenerate else 1, 0]], dtype=dtype)
    position = np.array([[[0, 0, 1], [2, 0, 1], [0, 1, 1]]], dtype=dtype)
    result = cloth_full_step(
        rest, FACES[:1], HINGES[:0], position, np.zeros_like(position), [0, 2, 0], [True, False, True], 0.5,
        lame_lambda=2, lame_mu=1, bending_stiffness=1, wind=[0, 0, 6], density=1, normal_coeff=1, tangent_coeff=0,
    )
    expected = np.array([[[0, 0, 6], [0, 0, 6], [0, 0, 6]]], dtype=dtype)
    if not degenerate:
        expected[0] += [[6, 1.5, 0], [-6, 0, 0], [0, -1.5, 0]]
    np.testing.assert_array_equal(result.total_force, expected)
    np.testing.assert_array_equal(result.reaction[:, [0, 2]], -expected[:, [0, 2]])
    np.testing.assert_array_equal(result.reaction[:, 1], 0)
    expected[:, [0, 2]] = 0
    np.testing.assert_array_equal(result.velocity, expected / 4)
    np.testing.assert_array_equal(result.position, position + expected / 8)


@pytest.fixture(scope='module')
def compiled(tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime.conv import CAPACITY, Kernel
    from tests.support import compiled as compiled_support
    from tests.support.kernel_contract_checks import simulator_only

    root = distribution('neuronx-cc').locate_file('neuronxcc')
    cache = {}

    def launch(topology, program, *args):
        key = (topology, program.shapes, program.input_names)
        if key not in cache:
            folder = tmp_path_factory.mktemp('full_step')
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, outputs = compiled_support.compile_trn2(program.function, *args, artifacts_dir=str(folder),
                                                              simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            report = resources(folder)
            assert 0 < report['sbuf_bytes_per_partition'] <= program.sbuf_peak <= CAPACITY
            work = folder / 'sg00'
            scheduled, = work.glob('bir_debug.*after-hbm_usage*.json')
            tables = root / 'pwp/pwp_bin_trainium/act_info.json'
            command = [root / 'starfish/bin/walrus_driver', '-i', scheduled, '--pass=bir_sim', '--enable-birsim=true',
                       '--mem-mode=physical', '--enable-check-outputs=false', f'--program-dir={folder}',
                       f'--act-root-json={tables}', '--jobs=1']
            cache[key] = work, command
            return outputs
        work, command = cache[key]
        for name, port in zip(program.input_names, args, strict=True):
            np.save(work / f'{name}.npy', port)
        paths = [work / f'value_output_{index}-birsim.npy' for index in range(len(program.writes))]
        for path in paths:
            path.unlink()
        run = subprocess.run(command, cwd=work, capture_output=True, text=True, check=True, timeout=30,
                             env=dict(os.environ, OMP_NUM_THREADS='1'))
        assert 'bir_sim_0 finished' in run.stdout + run.stderr
        return tuple(np.load(path) for path in paths)

    def execute(level, case):
        if level == 'level1':
            return simulator_only()
        topology = tuple(tuple(map(tuple, case[name].tolist())) for name in ('faces', 'hinges'))
        return patch.object(Kernel, 'simulate_batch', lambda program, *args: launch(topology, program, *args))

    return execute


def _case(scene, count):
    reference = np.array(REFERENCE, np.float32)
    position = np.tile(reference, (count, 1, 1))
    velocity = np.zeros_like(position)
    factor = np.linspace(.7, 1.3, count, dtype=np.float32)
    if scene in ('fold', 'mixed', 'moving', 'paused'):
        position[:, 3, 2] = .6 * factor
    if scene in ('stretch', 'mixed', 'moving', 'paused'):
        position[:, 4, 0] += .23 * factor
    if scene in ('gust', 'mixed', 'moving', 'paused'):
        velocity[:, 2] = factor[:, None] * np.float32([.31, -.17, .52])
        velocity[:, 0, 1] = -.2
    if scene == 'translated':
        position += [2., -4., 1.]
    if scene == 'collapsed':
        position[:] = position[:, :1]
    fixed = np.zeros(position.shape[:2], bool)
    if scene in ('moving', 'mixed', 'paused', 'nonfinite'):
        fixed[:, :2] = True
        fixed[1::2, 4] = True
    mass = np.tile(np.float32([1.3, .7, .9, 1.2, 1.1]), (count, 1))
    mass[fixed] = 0
    elastic = scene not in ('fold', 'gust')
    bending = scene not in ('stretch', 'gust')
    return dict(reference=reference, faces=FACES, hinges=HINGES, position=position, velocity=velocity,
                fixed=fixed, mass=mass, dt=0. if scene == 'paused' else .085,
                lame_lambda=np.float32([.45, .62, .33]) * elastic, lame_mu=np.float32([.82, .54, .71]) * elastic,
                bending_stiffness=np.float32([.67, .41]) * bending,
                rest_angle=np.float32([.12, -.08]) * (scene == 'mixed'),
                density=0. if scene in ('translated', 'stretch', 'fold') else 1.18,
                normal_coeff=1.4, tangent_coeff=.27, damping=.13 if scene == 'mixed' else 0.,
                target_position=position.copy(), target_velocity=np.zeros_like(position))


def kernel_check(actual, expected, case, step, scene):
    fixed = np.broadcast_to(case['fixed'], actual.position.shape[:2])
    for name, got, ref in zip(expected._fields, actual, expected, strict=True):
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        for flag in (np.isnan, np.isposinf, np.isneginf):
            np.testing.assert_array_equal(flag(got), flag(ref))
        np.testing.assert_array_equal(np.isfinite(got).all((1, 2)), np.isfinite(ref).all((1, 2)))
        if name in ('velocity', 'position'):
            exact = fixed | (case['dt'] == 0)
            np.testing.assert_array_equal(got[exact].view(np.uint32), ref[exact].view(np.uint32))
        if name == 'reaction':
            np.testing.assert_array_equal(got[~fixed].view(np.uint32), 0)
            np.testing.assert_array_equal(got[fixed], -actual.total_force[fixed])
        if scene in ('translated', 'collapsed'):
            np.testing.assert_array_equal(got, ref)
            np.testing.assert_array_equal(actual.total_force, 0.)
        finite = np.isfinite(ref)
        ratio = np.zeros_like(ref, np.float64)
        target = ref[finite].astype(np.float64)
        ratio[finite] = abs(got[finite].astype(np.float64) - target) / (1. + abs(target))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        fraction = ratio[index] / (16 * np.finfo(np.float32).eps)
        summary = (f'{scene} n={len(ref)} step={step} {name} env={index[0]} node={index[1]} axis={index[2]} '
                   f'ratio={ratio[index]:.12g} fraction={fraction:.10g}')
        assert fraction <= 1., summary


@pytest.mark.parametrize('level', [pytest.param('level1', marks=pytest.mark.simulator),
                                   pytest.param('level2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('count', [1, 7, 129])
@pytest.mark.parametrize('scene', ['mixed', 'moving', 'stretch', 'fold', 'gust', 'paused', 'translated',
                                  'collapsed', 'nonfinite'])
def test_two_frames(level, count, scene, compiled):
    from neuron_sim.cloth.core.cloth_full_step import kernel as cloth

    case = _case(scene, count)
    reference = case.copy()
    factor = np.linspace(.7, 1.3, count, dtype=np.float32)
    for step, flow in enumerate(([.4, -.2, 1.7], [-.8, .55, -1.1]), 1):
        case['wind'] = factor[:, None, None] * np.float32(flow) * np.float32([1, .85, 1.12])[:, None]
        if scene == 'moving':
            case['target_position'][:, 1, 2] = .22 * step
            case['target_velocity'][:, 0, 0] = -.37 * step
        if scene == 'nonfinite' and step == 2:
            case['target_position'][-1, 0] = [np.nan, np.inf, -np.inf]
            case['wind'][-1, 1, 2] = np.nan
        reference['wind'] = case['wind']
        expected = numpy_ref(**reference)
        with compiled(level, case):
            actual = cloth.cloth_full_step(**case)
        kernel_check(actual, expected, reference, step, scene)
        case.update(position=actual.position, velocity=actual.velocity)
        reference.update(position=expected.position, velocity=expected.velocity)


@pytest.mark.parametrize('level', [pytest.param('level1', marks=pytest.mark.simulator),
                                   pytest.param('level2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize('degenerate', [False, True])
def test_single_face(level, degenerate, compiled):
    from neuron_sim.cloth.core.cloth_full_step import kernel as cloth

    rest = np.float32([[0, 0, 0], [1, 0, 0], [0, int(not degenerate), 0]])
    position = np.float32([[[0, 0, 1], [2, 0, 1], [0, 1, 1]]])
    case = dict(reference=rest, faces=FACES[:1], hinges=HINGES[:0], position=position, velocity=np.zeros_like(position),
                mass=[0, 2, 0], fixed=[True, False, True], dt=.5, lame_lambda=2, lame_mu=1, bending_stiffness=1,
                wind=[0, 0, 6], density=1, normal_coeff=1, tangent_coeff=0)
    with compiled(level, case):
        actual = cloth.cloth_full_step(**case)
    kernel_check(actual, numpy_ref(**case), case, 1, 'single')
    force = np.float32([[[0, 0, 6], [0, 0, 6], [0, 0, 6]]])
    if not degenerate:
        force[0] += [[6, 1.5, 0], [-6, 0, 0], [0, -1.5, 0]]
    np.testing.assert_array_equal(actual.total_force, force)


@pytest.mark.parametrize('level', [pytest.param('level1', marks=pytest.mark.simulator),
                                   pytest.param('level2', marks=pytest.mark.compiled)])
def test_isolated_nodes(level, compiled):
    from neuron_sim.cloth.core.cloth_full_step import kernel as cloth

    case = _case('gust', 7)
    case.update(faces=FACES[:0], hinges=HINGES[:0], lame_lambda=1., lame_mu=1., bending_stiffness=1.,
                rest_angle=0., wind=[0., 0., 4.])
    with compiled(level, case):
        actual = cloth.cloth_full_step(**case)
    kernel_check(actual, numpy_ref(**case), case, 1, 'isolated')
    np.testing.assert_array_equal(actual.total_force, 0.)
    np.testing.assert_array_equal(actual.velocity.view(np.uint32), case['velocity'].view(np.uint32))
