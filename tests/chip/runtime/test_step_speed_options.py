"""Speed options of the fused step on trainium give the same state as the plain fused step.

A humanoid with 1,024 environments starts from seeded, distinct states and takes 10 steps; before every step
random joint forces from one seeded generator are written to ``qfrc_applied``. Packing more environments per
partition, sharding, the solver's convergence exit and engine balancing must all end in byte-equal state. Each
test records the env-steps/s of every variant it runs (wall clock around ``sim.step`` and launch time on the
chip, the first step left out because it includes compilation); speed is never asserted.
"""

from contextlib import nullcontext
from dataclasses import dataclass
from time import perf_counter

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, plan
from neuron_sim.sim import Sim
from tests.runtime.fused.test_fused_step import identical
from tests.support import fixtures as testing
from tests.support.segment_chip_measure import mjref, segments

pytestmark = pytest.mark.chip

NENV = 1024
STEPS = 10
GROUPS = (2, 4)
STATE = ('qpos', 'qvel', 'qacc')
FORCE = 20.


@dataclass(frozen=True)
class Scene:
    """A model with its seeded initial states and the joint forces written before each step."""

    model: mujoco.MjModel
    qpos: np.ndarray
    qvel: np.ndarray
    forces: np.ndarray


def humanoid(point):
    """The humanoid with the Newton solver at the named solver operating point (islands off)."""
    return mjref.with_options(testing.model('humanoid'),
                              {'solver': segments.SOLVER_NEWTON, **segments.SOLVER_POINTS[point]})


def free_dofs(model):
    """Dof indices that belong to free joints; they receive no applied joint force."""
    dofs = [range(model.jnt_dofadr[joint], model.jnt_dofadr[joint] + 6)
            for joint in range(model.njnt) if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE]
    return np.fromiter((dof for block in dofs for dof in block), dtype=np.intp)


def make_scene(model, seed=0):
    """Distinct seeded states and one seeded generator's joint forces for every step.

    Each environment's pose is the model's rest pose moved along a random velocity, with the root lowered by up
    to 4 cm so that many feet touch the floor; velocities are random too.
    """
    rng = np.random.default_rng(seed)
    qpos = np.tile(model.qpos0, (NENV, 1))
    for row in qpos:
        mujoco.mj_integratePos(model, row, rng.normal(0., .5, model.nv), .1)
    free = [model.jnt_qposadr[joint] for joint in range(model.njnt)
            if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE]
    for address in free:
        qpos[:, address + 2] -= rng.uniform(0., .04, NENV)
    qvel = rng.normal(0., .2, (NENV, model.nv))
    forces = np.random.default_rng(seed + 1).uniform(-FORCE, FORCE, (STEPS, NENV, model.nv))
    forces[:, :, free_dofs(model)] = 0.
    return Scene(model, qpos.astype(np.float32), qvel.astype(np.float32), forces.astype(np.float32))


def rollout(scene, *, envs=1, cores=None, converge=False, balance=False):
    """Run the scene on trainium as one fused step per call and return the end state, route and rates.

    ``envs`` and ``cores`` are in force when the Sim is created, which places its state on the device;
    ``converge`` and ``balance`` are in force while it steps.
    """
    placement = nullcontext() if cores is None else launcher.shards(cores)
    with placement, launcher.envs_per_partition(envs):
        sim = Sim(scene.model, NENV, device='trn')
    sim.write(qpos=scene.qpos, qvel=scene.qvel)
    wall, chip, routes = [], [], []
    with plan.fused(), launcher.convergence_exit(converge), launcher.balance_engines(balance):
        for force in scene.forces:
            sim.write(qfrc_applied=force)
            started = perf_counter()
            sim.step()
            wall.append(perf_counter() - started)
            report = sim.accounting()
            route = launcher.last_run()
            assert route['path'] == 'step' and route['execution'] == 'chip', route
            assert report['chip_fraction']['segments'] == 1
            rows = sorted(event['nenv'] for event in report['launches'])
            assert rows == [128 * envs] * (NENV // (128 * envs)), rows
            chip.append(report['totals']['seconds'])
            routes.append(route)
    timed = NENV * (STEPS - 1)
    return dict(state=sim.read(*STATE, 'solver_niter'), route=routes[-1], model=sim._model,
                env_steps_per_s=timed / sum(wall[1:]), chip_env_steps_per_s=timed / sum(chip[1:]))


def record(record_property, name, result):
    """Attach a variant's rates to the test report."""
    record_property(f'{name}_env_steps_per_s', result['env_steps_per_s'])
    record_property(f'{name}_chip_env_steps_per_s', result['chip_env_steps_per_s'])


@pytest.fixture(scope='module')
def training():
    """The humanoid at the training operating point (Newton, 8 fixed iterations, tolerance 0)."""
    return make_scene(humanoid('training'))


@pytest.fixture(scope='module')
def plain(training):
    """The plain fused step: one environment per partition, one core, no options."""
    result = rollout(training)
    for name in ('envs_per_partition', 'convergence_exit', 'balance_engines'):
        assert name not in result['route'], result['route']
    return result


@pytest.fixture(scope='module')
def largest(plain):
    """The largest environments-per-partition count up to max(GROUPS) whose humanoid step fits SBUF."""
    from neuron_sim.runtime.fused import fused_step

    return fused_step.max_envs_per_partition(plain['model'], limit=max(GROUPS))


def test_humanoid_packs_two(largest, record_property):
    """At least two humanoid environments fit in each partition."""
    record_property('max_envs_per_partition', largest)
    assert largest >= 2


@pytest.mark.parametrize('envs', GROUPS)
def test_envs_per_partition(training, plain, largest, envs, record_property):
    """Two and four environments per partition end in the same state as one."""
    if envs > largest:
        pytest.skip(f'envs_per_partition={envs} does not fit SBUF for the humanoid; the largest that fits is '
                    f'{largest}')
    packed = rollout(training, envs=envs)
    assert packed['route']['envs_per_partition'] == envs
    assert packed['route']['convergence_exit'] is False and packed['route']['balance_engines'] is False
    identical(plain['state'], packed['state'], STATE)
    record(record_property, 'plain', plain)
    record(record_property, f'envs{envs}', packed)


def test_sharded_envs_per_partition(training, plain, largest, record_property):
    """Two cores with two environments per partition end in the same state as one core with one."""
    from neuron_sim.runtime import device as _device

    visible = _device.topology()['visible']
    if visible < 2:
        pytest.skip(f'sharding needs two visible NeuronCores, {visible} visible')
    if largest < 2:
        pytest.skip(f'envs_per_partition=2 does not fit SBUF for the humanoid; the largest that fits is {largest}')
    sharded = rollout(training, envs=2, cores=2)
    assert sharded['route']['envs_per_partition'] == 2
    identical(plain['state'], sharded['state'], STATE)
    record(record_property, 'plain', plain)
    record(record_property, 'cores2_envs2', sharded)


def test_balance_engines(training, plain, record_property):
    """Moving copies and fills to the GpSimd engine leaves the state unchanged."""
    balanced = rollout(training, balance=True)
    assert balanced['route']['balance_engines'] is True and balanced['route']['envs_per_partition'] == 1
    identical(plain['state'], balanced['state'], STATE)
    record(record_property, 'plain', plain)
    record(record_property, 'balanced', balanced)


def test_convergence_exit(record_property):
    """At validation settings the solve that stops once converged ends in the same state as the fixed one."""
    validation = make_scene(humanoid('validation'))
    options = validation.model.opt
    assert options.solver == mujoco.mjtSolver.mjSOL_NEWTON
    assert options.tolerance == 1e-8 and options.iterations == 100
    assert options.disableflags & mujoco.mjtDisableBit.mjDSBL_ISLAND
    fixed = rollout(validation)
    early = rollout(validation, converge=True)
    assert 'convergence_exit' not in fixed['route']
    assert early['route']['convergence_exit'] is True
    identical(fixed['state'], early['state'], (*STATE, 'solver_niter'))
    iterations = early['state']['solver_niter']
    record_property('solver_niter_mean', float(np.mean(iterations)))
    record_property('solver_niter_max', int(np.max(iterations)))
    record(record_property, 'fixed', fixed)
    record(record_property, 'exit', early)
