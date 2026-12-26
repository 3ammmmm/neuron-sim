"""The resident fem-rigid frame on trainium holds a row whose body pose is not finite, and puts no load on the bodies
of a row whose load is not finite.

The leaves of ``fem_rigid_resident.frame`` run one launch each in the NKI simulator. A batch of 128 rows holds a
finite row 0, rows with a NaN or an Inf in one input, and copies of row 0 after them. Every row is one
environment, so a finite row must give the same bits whatever its neighbours hold.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as equal

from neuron_sim.sim import Sim
from tests.coupling.fem_rigid.test_fem_rigid_resident import _scene

pytestmark = pytest.mark.simulator

ROWS = 128
XML = '''<mujoco><option timestep="0.015625" gravity="0 0 0"/>
<worldbody><body pos=".25 0 .5"><freejoint/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body></worldbody>
</mujoco>'''
HOLDS = ('hold_state', 'hold_nodes', 'hold_links')


def _plan(history):
    from neuron_sim.coupling.fem_rigid import fem_rigid_resident as resident

    model = Sim(XML, 1)._model
    mesh, links, _, _ = _scene('history' if history else 'single', 1)
    assert links.nbody == model.nbody
    return resident.frame(model, mesh, links, (1 / 128, 1 / 64), history, 1)


@pytest.fixture(scope='module', params=[False, True], ids=['elastic', 'history'])
def plan(request):
    return _plan(request.param)


def _run(kernel, values):
    from tests.support.kernel_contract_checks import simulator_only

    args = [np.ascontiguousarray(values[name], dtype).reshape(shape)
            for name, shape, dtype in zip(kernel.reads, kernel.shapes, kernel.dtypes, strict=True)]
    with simulator_only():
        outputs = kernel.simulate_batch(*args)
    outputs = outputs if isinstance(outputs, tuple) else (outputs,)
    return {name: np.asarray(value).reshape(ROWS, -1) for name, value in zip(kernel.writes, outputs, strict=True)}


def _inputs(kernel, seed):
    """Finite inputs for every port of ``kernel``: one random row repeated over the batch."""
    rng = np.random.default_rng(seed)
    values = {}
    for name, shape, dtype in zip(kernel.reads, kernel.shapes, kernel.dtypes, strict=True):
        width = int(np.prod(shape[1:]))
        row = rng.integers(0, 9, width) if np.dtype(dtype) == np.int32 else rng.uniform(-1, 1, width)
        values[name] = np.tile(row.astype(dtype), (ROWS, 1))
    return values


def _bits(value):
    return np.asarray(value).view(np.uint32)


def _stages(plan):
    return {stage.name: stage for stage in plan.steps}


def test_holds_sit_between_the_traces_and_the_settlement(plan):
    names = [stage.name for stage in plan.steps]
    assert names[-4:] == [*HOLDS, 'settle']
    stages = _stages(plan)
    assert 'body_finite' in stages['snapshot'].outputs
    for name in HOLDS:
        assert stages[name].inputs['body_finite'] == 'body_finite'
    settle = stages['settle']
    assert settle.inputs['body_impulse'] == 'held_body_impulse'
    assert settle.inputs['angular_impulse'] == 'held_angular_impulse'
    for name in ('position', 'velocity', 'substep_position', 'link_active_id', 'link_point_force',
                 'body_impulse', 'support_impulse'):
        assert plan.outputs[name] == 'held_' + name


def test_snapshot_flags_a_body_pose_that_is_not_finite(plan):
    snapshot = _stages(plan)['snapshot'].target
    assert set(snapshot.reads) == {'xipos', 'subtree_com', 'cvel', 'xquat', 'cdof'}
    clean = _inputs(snapshot, 0)
    poisoned = {name: value.copy() for name, value in clean.items()}
    poisoned['xipos'][1, 0] = np.nan
    poisoned['xquat'][2, 3] = np.inf
    poisoned['cdof'][3, -1] = -np.inf
    poisoned['cvel'][4, 5] = np.nan
    poisoned['subtree_com'][5, 2] = np.inf
    held = np.zeros(ROWS, bool)
    held[1:6] = True
    baseline = _run(snapshot, clean)
    actual = _run(snapshot, poisoned)
    equal(baseline['body_finite'][:, 0], 1.)
    equal(actual['body_finite'][:, 0], np.where(held, 0., 1.))
    for name, value in actual.items():
        equal(_bits(value[~held]), _bits(baseline[name][~held]), err_msg=name)


def _expected(kernel, values, held):
    result = {}
    for name in kernel.writes:
        base = name.removeprefix('next_')
        new = values['new_' + base]
        if 'old_' + base in values:
            fallback = values['old_' + base]
        elif base == 'substep_position':
            old = values['old_position']
            fallback = np.tile(old, (1, new.shape[1] // old.shape[1]))
        else:
            fallback = np.full_like(new, -1 if new.dtype == np.int32 else 0)
        result[name] = np.where(held[:, None], fallback, new)
    return result


@pytest.mark.parametrize('label', HOLDS)
def test_hold_keeps_or_clears_the_held_rows(plan, label):
    kernel = _stages(plan)[label].target
    values = _inputs(kernel, 1)
    values['body_finite'][:] = 1.
    held = np.zeros(ROWS, bool)
    held[[1, 3, 5]] = True
    values['body_finite'][held] = 0.
    for name, value in values.items():
        if name.startswith('new_') and value.dtype == np.float32:
            value[held] = np.nan
    actual = _run(kernel, values)
    expected = _expected(kernel, values, held)
    assert set(actual) == set(expected)
    for name, value in actual.items():
        assert value.dtype == expected[name].dtype, name
        equal(_bits(value), _bits(expected[name]), err_msg=name)
    if label == 'hold_state':
        assert {'next_position', 'next_velocity', 'next_body_impulse', 'next_angular_impulse'} <= set(actual)
    if label == 'hold_nodes':
        assert 'next_substep_position' in actual


def test_settle_puts_no_load_from_a_non_finite_row(plan):
    settle = _stages(plan)['settle'].target
    clean = _inputs(settle, 2)
    clean['fem_frame'][:] = np.arange(ROWS)[:, None]
    poisoned = {name: value.copy() for name, value in clean.items()}
    # columns 3..5 are the free body; columns 0..2 are the world body, which has no degree of freedom
    poisoned['body_impulse'][1, 3] = np.nan
    poisoned['angular_impulse'][2, 4] = np.inf
    poisoned['body_impulse'][3, -1] = -np.inf
    # row 4: a NaN in the world body's impulse reaches no degree of freedom and leaves the load unchanged
    poisoned['body_impulse'][4, 0] = np.nan
    quiet = np.zeros(ROWS, bool)
    quiet[1:4] = True
    baseline = _run(settle, clean)
    actual = _run(settle, poisoned)
    assert np.abs(baseline['qfrc_coupling'][0]).max() > 0
    equal(actual['qfrc_coupling'][quiet], 0.)
    equal(_bits(actual['qfrc_coupling'][~quiet]), _bits(baseline['qfrc_coupling'][~quiet]))
    equal(actual['fem_frame'][:, 0], np.arange(ROWS) + 1)
