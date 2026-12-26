"""The resident mpm-rigid program on trainium holds a diverged row as cpu does, and puts no load on the bodies of a
row whose load is not finite.

The hold, loads and keep leaves of ``mpm_rigid_resident.integrated`` run one launch each in the NKI simulator. A
batch of 128 rows holds a finite row 0, rows with a NaN or an Inf in one input, and copies of row 0 after them.
Every row is one environment, so a finite row must give the same bits whatever its neighbours hold. The plan
itself is also expanded on the host from a model that declares the link (nothing is placed or launched).
"""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.runtime import loader
from tests.support.cases import mpm_rigid_sequence as sequence

pytestmark = pytest.mark.simulator

ROWS = 128
SOURCE = sequence.SOURCE.replace('<worldbody><body name="carrier"/>', '''
    <option timestep="0.125" gravity="0 0 0"/>
    <worldbody>
    <body><freejoint/><inertial pos="0 0 0" mass="8" diaginertia="32 32 32"/></body>
    <body><freejoint/><inertial pos="0 0 0" mass="12" diaginertia="24 24 24"/></body>''')
LOADS = ('qfrc_coupling', 'merged_impulse', 'merged_moment')
# the outputs the loads and Euler leaves commit; the keep leaves commit every other output
LATE = (*LOADS, 'point_velocity', 'contact_version', 'qpos', 'qvel', 'time')
# three particle slots: a live one, one that is not valid and one without mass
VALID, MASS = np.array([1, 0, 1], np.int32), np.array([1., 2., 0.], np.float32)


@pytest.fixture(scope='module')
def stages():
    from neuron_sim.coupling.mpm_rigid import mpm_rigid_resident as resident
    from neuron_sim.coupling.mpm_rigid import mpm_rigid_step

    model = loader.put_model(mujoco.MjModel.from_xml_string(SOURCE))
    plan = resident.integrated(model, mpm_rigid_step.extension(model))
    stages = {stage.name: stage for stage in plan.steps}
    names = list(stages)
    keeps = names[3:-2]
    assert names[:3] == ['mpm_rigid_hold', 'mpm_rigid_motion', 'pic'] and names[-2:] == ['mpm_rigid_loads', 'euler']
    assert keeps and keeps == [f'mpm_rigid_keep_{index}' for index in range(len(keeps))]
    loads = stages['mpm_rigid_loads'].target
    assert {'body_impulse', 'angular_impulse', 'mpm_finite'} <= set(loads.reads) and set(LOADS) <= set(loads.writes)
    assert stages['mpm_rigid_loads'].inputs['mpm_finite'] == 'mpm_rigid_hold_mpm_finite'
    return model, plan, stages


@pytest.fixture(scope='module')
def loads(stages):
    model, _, found = stages
    return model, found['mpm_rigid_loads'].target


def _run(kernel, values):
    from tests.support.kernel_contract_checks import simulator_only

    args = [np.ascontiguousarray(values[name], dtype).reshape(shape)
            for name, shape, dtype in zip(kernel.reads, kernel.shapes, kernel.dtypes, strict=True)]
    with simulator_only():
        outputs = kernel.simulate_batch(*args)
    outputs = outputs if isinstance(outputs, tuple) else (outputs,)
    return {name: np.asarray(value).reshape(ROWS, -1) for name, value in zip(kernel.writes, outputs, strict=True)}


def _inputs(kernel, model, seed):
    """Finite inputs for every kernel input: one random row repeated over the batch, a positive step and a positive
    diagonal; the world body is fixed and the two free bodies are not; every environment steps (``mpm_finite``
    1); the particle slots of ``VALID`` and ``MASS``."""
    rng = np.random.default_rng(seed)
    values = {}
    for name, shape, dtype in zip(kernel.reads, kernel.shapes, kernel.dtypes, strict=True):
        width = int(np.prod(shape[1:]))
        if name == 'fixed':
            row = (np.arange(width) == 0).astype(np.int32)
        elif name == 'contact_version':
            row = np.full(width, 5, np.int32)
        elif name == 'mpm_finite':
            row = np.ones(width)
        elif name == 'particle_valid':
            row = VALID
        elif name == 'particle_mass':
            row = MASS
        elif name in ('dt', 'qLDiagInv'):
            row = rng.uniform(.5, 1.5, width)
        else:
            row = rng.uniform(-1, 1, width)
        values[name] = np.tile(np.asarray(row, dtype), (ROWS, 1))
    return values


def _bits(value):
    return np.asarray(value).view(np.uint32)


def test_loads_put_no_load_from_a_non_finite_row(loads):
    model, leaf = loads
    clean = _inputs(leaf, model, 0)
    poisoned = {name: value.copy() for name, value in clean.items()}
    poisoned['body_impulse'][1, 3] = np.nan
    poisoned['angular_impulse'][2, 7] = np.inf
    poisoned['body_impulse'][3, 8] = -np.inf
    quiet = np.zeros(ROWS, bool)
    quiet[1:4] = True
    unloaded = {name: value.copy() for name, value in clean.items()}
    unloaded['body_impulse'][:] = 0.
    unloaded['angular_impulse'][:] = 0.
    baseline = _run(leaf, clean)
    free = _run(leaf, unloaded)
    actual = _run(leaf, poisoned)
    assert np.abs(baseline['qfrc_coupling'][0]).max() > 0
    for name in LOADS:
        equal(actual[name][quiet], 0., err_msg=name)
    # the bodies of a quiet row take the acceleration without the load
    equal(actual['qacc'][quiet], free['qacc'][quiet])
    equal(actual['qfrc_smooth'][quiet], free['qfrc_smooth'][quiet])
    # a row whose only fault is its load is not held: its contact version advances, as on cpu
    equal(actual['contact_version'], 6)
    for name, value in actual.items():
        if value.dtype.kind == 'f':
            assert np.isfinite(value).all(), name
        equal(_bits(value[~quiet]), _bits(baseline[name][~quiet]), err_msg=name)


def test_loads_put_no_load_from_every_non_finite_row(loads):
    model, leaf = loads
    values = _inputs(leaf, model, 1)
    values['body_impulse'][::2, 4] = np.nan
    values['angular_impulse'][1::2, 6] = -np.inf
    unloaded = {name: value.copy() for name, value in values.items()}
    unloaded['body_impulse'][:] = 0.
    unloaded['angular_impulse'][:] = 0.
    actual = _run(leaf, values)
    for name in LOADS:
        equal(actual[name], 0., err_msg=name)
    equal(actual['qacc'], _run(leaf, unloaded)['qacc'])


def test_loads_of_a_held_row(loads):
    """A held row (``mpm_finite`` 0) puts no load on its bodies even when its load is finite, shows a zero
    ``point_velocity`` and keeps its contact version."""
    model, leaf = loads
    clean = _inputs(leaf, model, 2)
    held = np.zeros(ROWS, bool)
    held[[1, 9, 127]] = True
    flagged = {name: value.copy() for name, value in clean.items()}
    flagged['mpm_finite'][held] = 0.
    unloaded = {name: value.copy() for name, value in clean.items()}
    unloaded['body_impulse'][:] = 0.
    unloaded['angular_impulse'][:] = 0.
    baseline, free, actual = _run(leaf, clean), _run(leaf, unloaded), _run(leaf, flagged)
    assert np.abs(baseline['qfrc_coupling'][held]).max() > 0
    for name in LOADS:
        equal(actual[name][held], 0., err_msg=name)
    equal(actual['qacc'][held], free['qacc'][held])
    if 'point_velocity' in actual:
        assert np.abs(baseline['point_velocity'][held]).max() > 0
        equal(actual['point_velocity'][held], 0.)
    equal(actual['contact_version'][held], 5)
    equal(actual['contact_version'][~held], 6)
    for name, value in actual.items():
        equal(_bits(value[~held]), _bits(baseline[name][~held]), err_msg=name)


def test_hold_flags_the_rows_cpu_holds(stages):
    from neuron_sim.coupling.mpm_rigid import mpm_rigid_step

    model, _, found = stages
    leaf = found['mpm_rigid_hold'].target
    assert leaf.writes == ('mpm_finite',)
    values = _inputs(leaf, model, 3)
    held = np.zeros(ROWS, bool)
    # a NaN or an Inf on the live particle, then in each body field
    cases = [('particle_position', 1, np.nan), ('particle_velocity', 2, np.inf), ('xpos', 4, np.nan),
             ('xquat', 9, -np.inf), ('xipos', 0, np.nan), ('cvel', 13, np.nan), ('cdof', 70, np.inf),
             ('subtree_com', 8, np.nan)]
    for row, (name, column, value) in enumerate(cases, start=1):
        values[name][row, column] = value
        held[row] = True
    # a NaN on the slot that is not valid, or on the slot without mass, does not hold the row
    values['particle_position'][20, 3] = np.nan
    values['particle_velocity'][21, 8] = np.inf
    actual = _run(leaf, values)['mpm_finite'][:, 0]
    equal(actual, np.where(held, 0., 1.))
    shapes = dict(particle_position=(3, 3), particle_velocity=(3, 3), particle_valid=(3,), particle_mass=(3,))
    batch = SimpleNamespace(**{name: value.reshape(ROWS, *shapes.get(name, (-1,))) for name, value in values.items()})
    equal(mpm_rigid_step._held(batch), held)


def test_keep_leaves_hold_a_flagged_row(stages):
    _, plan, found = stages
    held = np.zeros(ROWS, bool)
    held[[0, 3, 99]] = True
    rng = np.random.default_rng(5)
    for name, stage in found.items():
        if not name.startswith('mpm_rigid_keep_'):
            continue
        leaf = stage.target
        assert stage.inputs['keep_flag'] == 'mpm_rigid_hold_mpm_finite'
        values = {}
        for port, shape, dtype in zip(leaf.reads, leaf.shapes, leaf.dtypes, strict=True):
            width = int(np.prod(shape[1:]))
            if port == 'keep_flag':
                values[port] = np.where(held, 0., 1.).astype(np.float32)[:, None]
            elif np.dtype(dtype) == np.int32:
                values[port] = rng.integers(-100, 100, (ROWS, width)).astype(np.int32)
            else:
                values[port] = rng.uniform(-1, 1, (ROWS, width)).astype(np.float32)
                if port.startswith('keep_new'):
                    values[port][held, 0] = np.nan
        actual = _run(leaf, values)
        for port, result in actual.items():
            index = port.removeprefix('keep_out')
            new, old = values['keep_new' + index], values.get('keep_old' + index)
            equal(_bits(result[~held]), _bits(new[~held]), err_msg=port)
            if old is None:
                equal(result[held], 0, err_msg=port)
            else:
                equal(_bits(result[held]), _bits(old[held]), err_msg=port)


def test_build_resident_holds_every_committed_output():
    from neuron_sim.coupling.mpm_rigid import mpm_rigid_step
    from neuron_sim.ops import adapters
    from neuron_sim.runtime import step_extension

    base = loader.put_model(mujoco.MjModel.from_xml_string(SOURCE))
    model = step_extension.with_extensions(base, mpm_rigid_step.extension(base))
    plan = mpm_rigid_step.build_resident(model)
    stages = {stage.name: stage for stage in plan.steps}
    sources = {}
    for name, stage in stages.items():
        if name.startswith('mpm_rigid_keep_'):
            assert stage.target.segment == 'mpm_rigid_keep'
            for port, value in stage.outputs.items():
                index = port.removeprefix('keep_out')
                sources[value] = stage.inputs.get('keep_old' + index), stage.inputs['keep_new' + index]
    reads = set(mpm_rigid_step.BINDING.reads)
    kept = [name for name in plan.outputs if name not in LATE]
    assert {'particle_position', 'particle_velocity', 'particle_version', 'point', 'body_impulse'} <= set(kept)
    for name in kept:
        assert plan.outputs[name] == 'keep_' + name, name
        old, new = sources['keep_' + name]
        assert new.startswith(('pic_', 'mpm_rigid_motion_')), name
        # the step reads it: the held row keeps its value; it only writes it: the held row shows zero
        assert old == (name if name in reads and name not in LOADS else None), name
    # the loads read the kept impulses and wall velocities, and commit the loads and the contact version
    loads = stages['mpm_rigid_loads']
    assert loads.inputs['body_impulse'] == 'keep_body_impulse'
    for name in (*LOADS, 'contact_version'):
        assert plan.outputs[name] == 'mpm_rigid_loads_' + name
    # the plan expands on the host with every port typed
    program, owner = adapters.resident_program(model, plan, mpm_rigid_step.BINDING)
    assert owner is not None and owner.binding == mpm_rigid_step.BINDING
    segments = [step.kernel.segment for step in program.steps]
    assert segments[0] == 'mpm_rigid_hold' and 'mpm_rigid_keep' in segments
