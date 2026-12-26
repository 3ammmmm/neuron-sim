"""The resident sph-rigid program on trainium holds a diverged row as cpu does, and puts no load on the bodies of a
row whose load is not finite.

The hold, project and keep leaves of ``sph_rigid_resident.coupled`` run one launch each in the NKI simulator. A
batch of 128 rows holds a finite row 0, rows with a NaN or an Inf in one input, and copies of row 0 after them.
Every row is one environment, so a finite row must give the same bits whatever its neighbours hold. The plan
itself is built on the host from a trainium declaration made on a stand-in Sim (nothing is placed or launched).
"""

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.coupling.sph_rigid import sph_rigid_step as coupled
from neuron_sim.sim import Sim

pytestmark = pytest.mark.simulator

ROWS = 128
XML = '''<mujoco><option gravity="0 0 0" timestep="0.125"/>
<worldbody><body><freejoint/><inertial pos="0 0 0" mass="2" diaginertia="2 2 2"/>
</body></worldbody></mujoco>'''
# four particle slots, the last one padding (not valid)
CONFIG = coupled.Config(4, 1, nboundary=1, nwall=1, nboundary_pair=2, viscosity=.03125)
VALID = np.array([1, 1, 1, 0], np.int32)


@pytest.fixture(scope='module')
def project():
    from neuron_sim.coupling.sph_rigid import sph_rigid_resident as resident

    model = Sim(XML, 1)._model
    leaf = resident._project(model)
    assert leaf.segment == 'sph_rigid_project'
    assert 'sph_finite' in leaf.reads
    assert set(leaf.writes) == {'qfrc_constraint', 'qacc', 'sph_impulse', 'sph_angular_impulse'}
    return model, leaf


@pytest.fixture(scope='module')
def hold():
    from neuron_sim.coupling.sph_rigid import sph_rigid_resident as resident

    model = Sim(XML, 1)._model
    leaf = resident._hold(model, CONFIG)
    assert leaf.segment == 'sph_rigid_hold'
    assert leaf.reads == ('sph_pos', 'sph_vel', 'sph_valid', *coupled._BODIES)
    assert leaf.writes == ('sph_finite',)
    return model, leaf


def _dtype(dtype):
    return np.int32 if 'int' in str(dtype) else np.float32


def _run(kernel, values):
    from tests.support.kernel_contract_checks import simulator_only

    args = [np.ascontiguousarray(values[name], _dtype(dtype)).reshape(shape)
            for name, shape, dtype in zip(kernel.reads, kernel.shapes, kernel.dtypes, strict=True)]
    with simulator_only():
        outputs = kernel.simulate_batch(*args)
    outputs = outputs if isinstance(outputs, tuple) else (outputs,)
    return {name: np.asarray(value).reshape(ROWS, -1) for name, value in zip(kernel.writes, outputs, strict=True)}


def _inputs(kernel, seed):
    """Finite inputs for every kernel input: one random row repeated over the batch, a positive step and a positive
    diagonal, every environment stepping (``sph_finite`` 1) and the particle slots of ``VALID``."""
    rng = np.random.default_rng(seed)
    values = {}
    for name, shape in zip(kernel.reads, kernel.shapes, strict=True):
        width = int(np.prod(shape[1:]))
        if name == 'sph_finite':
            row = np.ones(width, np.float32)
        elif name == 'sph_valid':
            row = VALID[:width]
        else:
            low = .5 if name in ('qLDiagInv', 'sph_dt') else -1.
            row = rng.uniform(low, 1.5 if low > 0 else 1., width).astype(np.float32)
        values[name] = np.tile(row, (ROWS, 1))
    return values


def _bits(value):
    return np.asarray(value).view(np.uint32)


def test_project_puts_no_load_from_a_non_finite_row(project):
    _, leaf = project
    clean = _inputs(leaf, 0)
    poisoned = {name: value.copy() for name, value in clean.items()}
    poisoned['port_body_force'][1, 3] = np.nan
    poisoned['port_body_torque'][2, 4] = np.inf
    poisoned['port_body_force'][3, 5] = -np.inf
    # a NaN on the world body (no degree of freedom) gives a finite load, but the wrench is not finite
    poisoned['port_body_torque'][4, 0] = np.nan
    quiet = np.zeros(ROWS, bool)
    quiet[1:5] = True
    unloaded = {name: value.copy() for name, value in clean.items()}
    unloaded['port_body_force'][:] = 0.
    unloaded['port_body_torque'][:] = 0.
    baseline = _run(leaf, clean)
    free = _run(leaf, unloaded)
    actual = _run(leaf, poisoned)
    assert np.abs(baseline['qfrc_constraint'][0]).max() > 0
    for name in ('qfrc_constraint', 'sph_impulse', 'sph_angular_impulse'):
        equal(actual[name][quiet], 0., err_msg=name)
    # the bodies of a quiet row take the acceleration of qfrc_smooth alone
    equal(actual['qacc'][quiet], free['qacc'][quiet])
    for name, value in actual.items():
        assert np.isfinite(value).all(), name
        equal(_bits(value[~quiet]), _bits(baseline[name][~quiet]), err_msg=name)


def test_project_puts_no_load_from_every_non_finite_row(project):
    _, leaf = project
    values = _inputs(leaf, 1)
    values['port_body_force'][::2, 3] = np.nan
    values['port_body_torque'][1::2, 5] = -np.inf
    unloaded = {name: value.copy() for name, value in values.items()}
    unloaded['port_body_force'][:] = 0.
    unloaded['port_body_torque'][:] = 0.
    actual = _run(leaf, values)
    equal(actual['qfrc_constraint'], 0.)
    equal(actual['sph_impulse'], 0.)
    equal(actual['sph_angular_impulse'], 0.)
    equal(actual['qacc'], _run(leaf, unloaded)['qacc'])


def test_project_puts_no_load_from_a_held_row(project):
    """A held row (``sph_finite`` 0) puts no load on its bodies even when its load is finite."""
    _, leaf = project
    clean = _inputs(leaf, 2)
    held = np.zeros(ROWS, bool)
    held[[1, 7, 127]] = True
    flagged = {name: value.copy() for name, value in clean.items()}
    flagged['sph_finite'][held] = 0.
    unloaded = {name: value.copy() for name, value in clean.items()}
    unloaded['port_body_force'][:] = 0.
    unloaded['port_body_torque'][:] = 0.
    baseline, free, actual = _run(leaf, clean), _run(leaf, unloaded), _run(leaf, flagged)
    assert np.abs(baseline['qfrc_constraint'][held]).max() > 0
    for name in ('qfrc_constraint', 'sph_impulse', 'sph_angular_impulse'):
        equal(actual[name][held], 0., err_msg=name)
    equal(actual['qacc'][held], free['qacc'][held])
    for name, value in actual.items():
        equal(_bits(value[~held]), _bits(baseline[name][~held]), err_msg=name)


def _batch(values):
    """The hold leaf's inputs as a step batch with logical shapes, for the host rule (``sph_rigid_step._held``)."""
    shapes = dict(sph_pos=(4, 3), sph_vel=(4, 3), sph_valid=(4,), xipos=(2, 3), xquat=(2, 4), cvel=(2, 6),
                  subtree_com=(2, 3), cdof=(6, 6), xpos=(2, 3), xmat=(2, 3, 3))
    return SimpleNamespace(**{name: values[name].reshape(ROWS, *shapes[name]) for name in shapes})


def test_hold_flags_the_rows_cpu_holds(hold):
    _, leaf = hold
    values = _inputs(leaf, 3)
    held = np.zeros(ROWS, bool)
    # a NaN or an Inf on a valid particle slot, then in each body field
    cases = [('sph_pos', 0, np.nan), ('sph_vel', 8, np.inf), ('sph_pos', 7, -np.inf), ('xipos', 1, np.nan),
             ('xquat', 6, np.nan), ('cvel', 11, np.inf), ('subtree_com', 4, np.nan), ('cdof', 35, np.nan),
             ('xpos', 3, -np.inf), ('xmat', 17, np.nan)]
    for row, (name, column, value) in enumerate(cases, start=1):
        values[name][row, column] = value
        held[row] = True
    # a NaN on the padding slot (the fourth particle, not valid) does not hold the row
    values['sph_pos'][20, 9] = np.nan
    values['sph_vel'][21, 11] = np.inf
    actual = _run(leaf, values)['sph_finite'][:, 0]
    equal(actual, np.where(held, 0., 1.))
    # the host step holds the same rows
    equal(coupled._held(_batch(values)), held)


def test_hold_flags_every_row(hold):
    _, leaf = hold
    values = _inputs(leaf, 4)
    values['sph_vel'][:, 1] = np.nan
    equal(_run(leaf, values)['sph_finite'], 0.)


def _trainium(seed=0):
    """The model of a trainium Sim with the link declared, and the declared step: ``prepare`` takes a stand-in Sim
    whose device is trainium (a fake runtime: nothing is placed or launched)."""
    from neuron_sim.runtime import step_extension
    from tests.coupling.sph_rigid.test_sph_rigid_diverged import CONFIG as LINK, XML as SOURCE, _arrays

    host = Sim(SOURCE, 2)
    data, local, owner = _arrays(2)
    fake = SimpleNamespace(_model=host._model, _data=host._data, _device='trn')
    solve, _ = coupled.prepare(fake, LINK, data, boundary_local=local, wall_body_id=owner)
    assert solve.binding.segment.startswith('sph_rigid_step_')
    return step_extension.with_extensions(host._model, solve), solve


def test_build_resident_holds_every_committed_output():
    from neuron_sim.ops import adapters

    model, solve = _trainium()
    plan = coupled.build_resident(model)
    stages = {stage.name: stage for stage in plan.steps}
    names = list(stages)
    assert names[:5] == ['sph_rigid_hold', 'sph_rigid_motion', 'sph_resident', 'response', 'sph_rigid_project']
    keeps = names[5:]
    assert keeps and keeps == [f'sph_rigid_keep_{index}' for index in range(len(keeps))]
    assert stages['sph_rigid_project'].inputs['sph_finite'] == 'new_sph_finite'
    assert stages['sph_rigid_hold'].outputs == {'sph_finite': 'new_sph_finite'}
    # the hold reads the state at the start of the step, the body origins and orientations included
    for port, value in stages['sph_rigid_hold'].inputs.items():
        assert value == port and port in plan.inputs, port
    assert {'xpos', 'xmat'} <= set(plan.inputs) <= set(solve.binding.reads)
    fluid = solve.kernel
    sources = {}
    for name in keeps:
        stage = stages[name]
        assert stage.target.segment == 'sph_rigid_keep' and stage.inputs['keep_flag'] == 'new_sph_finite'
        for port, value in stage.outputs.items():
            index = port.removeprefix('keep_out')
            sources[value] = stage.inputs.get('keep_old' + index), stage.inputs['keep_new' + index]
    # every fluid output and wall port is kept from the start of the step; the samples are cleared
    for name in dict.fromkeys((*fluid.writes, *coupled._WALL)):
        assert plan.outputs[name] == 'keep_' + name, name
        assert sources['keep_' + name] == (name, 'new_' + name), name
    for name in ('sph_sample_velocity', 'sph_sample_reaction'):
        assert plan.outputs[name] == 'keep_' + name
        assert sources['keep_' + name][0] is None
    assert sources['keep_sph_sample_reaction'][1] == 'exchange_reaction'
    for name in ('qacc', 'qfrc_constraint', 'sph_impulse', 'sph_angular_impulse'):
        assert plan.outputs[name] == 'new_' + name
    # the plan expands on the host with every port typed
    program, owner = adapters.resident_program(model, plan, solve.binding)
    assert owner is not None and owner.binding == solve.binding
    segments = [step.kernel.segment for step in program.steps]
    assert segments[0] == 'sph_rigid_hold' and segments.count('sph_rigid_keep') == len(keeps)


def test_keep_leaf_of_the_plan_holds_a_flagged_row():
    model, _ = _trainium()
    plan = coupled.build_resident(model)
    stage = next(stage for stage in plan.steps if stage.name == 'sph_rigid_keep_0')
    leaf = stage.target
    rng = np.random.default_rng(5)
    held = np.zeros(ROWS, bool)
    held[[0, 3, 99]] = True
    values = {}
    for name, shape, dtype in zip(leaf.reads, leaf.shapes, leaf.dtypes, strict=True):
        width = int(np.prod(shape[1:]))
        if name == 'keep_flag':
            values[name] = np.where(held, 0., 1.).astype(np.float32)[:, None]
        elif _dtype(dtype) == np.int32:
            values[name] = rng.integers(-100, 100, (ROWS, width)).astype(np.int32)
        else:
            values[name] = rng.uniform(-1, 1, (ROWS, width)).astype(np.float32)
            if name.startswith('keep_new'):
                values[name][held, 0] = np.nan
    actual = _run(leaf, values)
    for port, result in actual.items():
        index = port.removeprefix('keep_out')
        new, old = values['keep_new' + index], values.get('keep_old' + index)
        equal(_bits(result[~held]), _bits(new[~held]), err_msg=port)
        if old is None:
            equal(result[held], 0, err_msg=port)
        else:
            equal(_bits(result[held]), _bits(old[held]), err_msg=port)
