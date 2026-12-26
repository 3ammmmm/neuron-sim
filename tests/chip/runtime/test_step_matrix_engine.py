"""The fused step with ``dense_inertia`` and ``matrix_engine_hessian`` on trainium, against the plain fused step.

Three scenes, each with 1,024 environments from the seeded states and joint forces of
``tests/chip/runtime/test_step_speed_options.py``: the humanoid at the training point (Newton, 8 fixed
iterations) and at the validation point (Newton, 100 iterations, tolerance 1e-8), and boxstack with its own
solver options (Newton, 50 iterations, tolerance 1e-10) and islands off, which both settings need. Each scene
runs three variants: plain, ``dense_inertia`` and ``matrix_engine_hessian``.

- One step from the same state: the variant's ``qacc`` is within the ``solve_newton`` kernel tolerance of the
  plain step's (``|got - want| / (|want| + floor)``; the validation key for boxstack, whose own options
  converge).
- Ten steps: env-steps/s on the wall clock and on the chip are recorded per variant, the first step left
  out because it includes compilation. Speed is never asserted.
- From the humanoid's two points, the chip time of one Newton iteration per launch of 128 environments:
  ``(t_validation - t_training) / (iterations_validation - iterations_training)``. Without the convergence
  exit both points run their full iteration budget, so the budgets are the executed iterations.
- The compiled opcode counts of the fused step per variant.
- Two environments per partition with ``matrix_engine_hessian``, when the step fits, end in the same state
  as one.
"""

import json
from contextlib import nullcontext
from functools import cache

import numpy as np
import pytest

from neuron_sim.runtime import launcher, plan
from neuron_sim.sim import Sim
from tests.chip.runtime.test_step_speed_options import NENV, STATE, humanoid, make_scene, record, rollout
from tests.runtime.fused.test_fused_step import identical
from tests.support import fixtures as testing
from tests.support.segment_chip_measure import metrics, mjref, segments

pytestmark = pytest.mark.chip

ROWS = 128
VARIANTS = ('plain', 'dense_inertia', 'matrix_engine_hessian')
POINTS = ('training', 'validation')
SWITCHED = VARIANTS[1:]
OPTIONS = {'plain': {}, 'dense_inertia': {'dense_inertia': True},
           'matrix_engine_hessian': {'matrix_engine_hessian': True}}


def boxstack():
    """Boxstack with its own solver options (Newton, 50 iterations, tolerance 1e-10) and islands off."""
    return mjref.with_options(testing.model('boxstack'), segments.NO_ISLANDS)


# scene name -> (MuJoCo model, model short name, solve_newton tolerance key)
SCENES = {
    'humanoid@training': (lambda: humanoid('training'), 'humanoid', 'solve_newton@training'),
    'humanoid@validation': (lambda: humanoid('validation'), 'humanoid', 'solve_newton@validation'),
    'boxstack': (boxstack, 'boxstack', 'solve_newton@validation'),
}


@cache
def scene(name):
    """The seeded scene of ``name``, made once."""
    return make_scene(SCENES[name][0]())


def switched(variant):
    """The launcher setting of ``variant``; the plain step has none."""
    return nullcontext() if variant == 'plain' else getattr(launcher, variant)()


def check_route(variant, route):
    """The step ran fused on the chip and reports exactly the settings of ``variant``."""
    assert route['path'] == 'step' and route['execution'] == 'chip', route
    assert 'settings_ignored' not in route, route
    if variant == 'plain':
        assert not {'dense_inertia', 'matrix_engine_hessian'} & route.keys(), route
    else:
        assert route['dense_inertia'] is True, route
        assert route['matrix_engine_hessian'] is (variant == 'matrix_engine_hessian'), route


def first_step(source):
    """``qacc`` and route of one fused step from the scene's first state and forces, under the settings in force."""
    sim = Sim(source.model, NENV, device='trn')
    sim.write(qpos=source.qpos, qvel=source.qvel)
    sim.write(qfrc_applied=source.forces[0])
    with plan.fused():
        sim.step()
    return sim.read('qacc')['qacc'], launcher.last_run()


class Runs(dict):
    """One-step and ten-step results per ``(scene, variant)``, each run once per module."""

    def __missing__(self, key):
        name, variant = key
        with switched(variant):
            qacc, route = first_step(scene(name))
            result = rollout(scene(name))
        result.update(qacc=qacc, first_route=route)
        self[key] = result
        return result


@pytest.fixture(scope='module')
def runs():
    return Runs()


@pytest.mark.parametrize('variant', VARIANTS)
@pytest.mark.parametrize('name', SCENES)
def test_variant(runs, name, variant, record_property):
    """One step stays within the kernel tolerance of the plain step; ten-step rates are recorded."""
    result = runs[name, variant]
    check_route(variant, result['first_route'])
    check_route(variant, result['route'])
    qacc = result['qacc']
    assert np.isfinite(qacc).all()
    for field in STATE:
        assert np.isfinite(result['state'][field]).all(), field
    record(record_property, variant, result)
    record_property(f'{variant}_solver_niter_mean', float(np.mean(result['state']['solver_niter'])))
    if variant == 'plain':
        return
    want = runs[name, 'plain']['qacc'].astype(np.float64)
    _, short, key = SCENES[name]
    floor, tolerance = metrics.Tolerances.load().for_model(short).lookup(key, 'qacc', 'kernel')
    error = float(np.max(abs(qacc.astype(np.float64) - want) / (abs(want) + floor)))
    record_property(f'{variant}_qacc_error', error)
    record_property(f'{variant}_qacc_tolerance', tolerance)
    assert error <= tolerance, (name, variant, error, tolerance)


@pytest.mark.parametrize('variant', VARIANTS)
def test_iteration_time(runs, variant, record_property):
    """Chip and wall time of one Newton iteration per launch of 128 humanoids, from the two points."""
    results = {point: runs[f'humanoid@{point}', variant] for point in POINTS}
    iterations = {point: humanoid(point).opt.iterations for point in POINTS}
    assert iterations['validation'] > iterations['training']
    launches = NENV // ROWS
    for clock in ('chip', 'wall'):
        rate = 'chip_env_steps_per_s' if clock == 'chip' else 'env_steps_per_s'
        seconds = {point: NENV / results[point][rate] / launches for point in POINTS}
        iteration_us = 1e6 * (seconds['validation'] - seconds['training']) / (
            iterations['validation'] - iterations['training'])
        record_property(f'{variant}_{clock}_iteration_us', iteration_us)
        assert np.isfinite(iteration_us)
    for point in POINTS:
        record_property(f'{variant}_{point}_solver_niter_mean',
                        float(np.mean(results[point]['state']['solver_niter'])))


@pytest.mark.parametrize('name', SCENES)
def test_compiled_opcodes(runs, name, record_property):
    """Compiled opcode counts and emitted engine tallies of the fused step per variant."""
    from neuron_sim.runtime.fused import fused_step

    model = runs[name, 'plain']['model']
    for variant in VARIANTS:
        kernel = fused_step.build(model, **OPTIONS[variant])
        assert kernel.dense_inertia is (variant != 'plain')
        assert kernel.matrix_engine_hessian is (variant == 'matrix_engine_hessian')
        opcodes = kernel.compile()['compiled_opcodes']
        assert opcodes and all(count >= 0 for count in opcodes.values()), opcodes
        record_property(f'{variant}_compiled_opcodes', json.dumps(opcodes, sort_keys=True))
        record_property(f'{variant}_emitted_instructions', json.dumps(dict(kernel.instructions)))


def test_two_per_partition(runs, record_property):
    """Two humanoids per partition with ``matrix_engine_hessian`` end in the same state as one."""
    from neuron_sim.runtime.fused import fused_step

    single = runs['humanoid@training', 'matrix_engine_hessian']
    largest = fused_step.max_envs_per_partition(single['model'], matrix_engine_hessian=True)
    record_property('matrix_engine_hessian_max_envs_per_partition', largest)
    if largest < 2:
        pytest.skip(f'envs_per_partition=2 with matrix_engine_hessian does not fit SBUF for the humanoid; the '
                    f'largest that fits is {largest}')
    with launcher.matrix_engine_hessian():
        packed = rollout(scene('humanoid@training'), envs=2)
    check_route('matrix_engine_hessian', packed['route'])
    assert packed['route']['envs_per_partition'] == 2, packed['route']
    identical(single['state'], packed['state'], STATE)
    record(record_property, 'matrix_engine_hessian', single)
    record(record_property, 'matrix_engine_hessian_envs2', packed)
