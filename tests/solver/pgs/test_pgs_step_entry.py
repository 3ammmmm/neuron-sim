"""Replay the same assembled PGS frames through formal dispatch and compiled leaves.
"""

from pathlib import Path
from tempfile import mkdtemp

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.core.iterative_step_state import IterativeStepState, PGSHistory
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.solver.pgs.pgs_mixed_history.reference import pgs_mixed_history
from neuron_sim.solver.pgs.pgs_rigid_step.reference import pgs_rigid_step
from tests.support.chip_probe import resources
from tests.solver.core.test_iterative_step_state import assemble, scene

CASES = ('shared', 'reorder', 'tail', 'empty', 'withdraw', 'tie', 'no_response', 'seed')
equal = np.testing.assert_array_equal


def _compare(actual, expected):
    worst = 0.
    for name in expected._fields:
        value, target = getattr(actual, name), getattr(expected, name)
        if name == 'history':
            worst = max(worst, _compare(value, target))
            continue
        assert value.shape == target.shape, name
        if target.dtype != np.float32 or name in ('timestep', 'frame'):
            equal(value, target, err_msg=name)
        else:
            assert value.dtype == np.float32
            reference = target.astype(np.float64)
            ratio = abs(value - reference) / (16 * np.finfo(np.float32).eps * (1 + abs(reference)))
            peak = ratio.max(initial=0.)
            assert peak <= 1, (name, peak)
            worst = max(worst, peak)
    return worst


@pytest.fixture(scope='module', params=('nki', pytest.param('trn2', marks=pytest.mark.compiled)))
def execute(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.solver.pgs import pgs_step_entry

    with pytest.MonkeyPatch.context():
        if request.param == 'trn2':
            from nki import _config

            from tests.support.compiled import namespace

            compiler = namespace()['compile_trn2']
            folder = tmp_path_factory.mktemp('entry')

        def launch(leaf, *args):
            path = mkdtemp(dir=folder)
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                neff, outputs = compiler(leaf.function, *args, artifacts_dir=path, simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            report = resources(Path(path))
            assert 0 < report['sbuf_bytes_per_partition'] <= leaf.sbuf_peak <= _conv.CAPACITY
            return outputs

        def run(model, frame):
            if request.param == 'trn2':
                return pgs_step_entry.build(model).run(frame, launch)
            with _testing.simulator_only():
                result, info = _conv.run_segment(model, frame, 'pgs_step_entry')
            assert len(info['steps']) == 2 * ((frame.data.nenv + 127) // 128)
            assert info['executed'] == 'simulator' and info['instructions']['Vector'] > 0
            return result

        yield run


def _states(case):
    if case == 'empty':
        source = mujoco.MjModel.from_xml_string('<mujoco><option iterations="1"/></mujoco>')
        model = loader.put_model(source)
        data = loader.put_data(source, [mujoco.MjData(source)], model, np.float32)
        yield IterativeStepState(model, constraint_assemble.run(model, data))
        return
    if case == 'shared':
        source = mujoco.MjModel.from_xml_string('''<mujoco><option iterations="3" timestep=".125" cone="elliptic"/>
          <default><geom contype="0" conaffinity="0"/></default><worldbody>
          <geom name="floor" type="plane" size="2 2 1"/>
          <body name="root"><freejoint/><geom name="left" size=".25" pos="-.5 0 0" mass="1"/>
          <geom name="right" size=".25" pos=".5 0 0" mass="1"/>
          <body pos="0 1 0"><geom size=".125" mass="1"/></body></body></worldbody>
          <contact><pair geom1="floor" geom2="left" condim="6" friction=".5 .5 .25 .125 .0625"/>
          <pair geom1="floor" geom2="right" condim="6" friction=".5 .5 .25 .125 .0625"/></contact>
          <equality><connect body1="root" anchor=".25 0 0"/></equality></mujoco>''')
        models = source, loader.put_model(source)
        yield assemble(models, [0, 0, .21875, 0, 1, 0, 0], speeds=[[.125, .25, -1, .25, .125, .5]])
        return
    source, _ = scene('pyramidal' if case == 'tie' else 'elliptic', dim=1 if case == 'tail' else 3)
    source.opt.iterations = 0 if case == 'seed' else 2
    models = source, loader.put_model(source)
    first = [.1875, .21875, .5]
    if case == 'tail':
        heights = np.tile(first, (129, 1))
        yield assemble(models, heights)
        heights[-1] = [.8125, .5, .1875]
        yield assemble(models, heights)
    elif case == 'tie':
        heights = [.1875, .21875, .21875]
        equal(assemble(models, heights, np.float64).rigid(2)['contact_id'], [[0, 1]])
        state = assemble(models, heights)
        assert state.data.contact_cand[0, 1] in (1, 2)
        yield state
    elif case == 'withdraw':
        for heights in (first, [.5, .5, .5], first):
            yield assemble(models, heights)
    elif case == 'reorder':
        yield assemble(models, [first] * 7)
        yield assemble(models, [[.21875, .1875, .5], [.21875, .5, .1875], [.8125, .5, .5],
                                [.5, .5, .5], first, first, first])
    else:
        yield assemble(models, first)


@pytest.fixture(scope='module', params=CASES)
def replay(request, execute):
    from neuron_sim.solver.pgs import pgs_step_entry

    case = request.param
    frames = []
    actual_history = reference_history = PGSHistory()
    for index, state in enumerate(_states(case)):
        model, data = state.model, state.data
        rounds = model.opt.iterations
        mass = np.tile(np.eye(model.nv, dtype=np.float32), (data.nenv, 1, 1))
        order = None
        if case == 'no_response':
            mass.fill(0)
        if case == 'seed':
            mixed = pgs_mixed_history(**state.mixed(mass, 1)).history
            rigid = pgs_rigid_step(**state.rigid(1)).history
            actual_history = reference_history = PGSHistory(mixed._replace(timestep=mixed.timestep * 2), rigid)
        if case == 'reorder' and index:
            order = np.array([[1, 2, 0], [2, 0, 1], [2, 1, 0], [0, 1, 2], [1, 0, 2], [2, 0, 1], [0, 2, 1]])
            mask = np.arange(7) == 4
            actual_history = actual_history.reset(mask)
            reference_history = reference_history.reset(mask)
        frame = pgs_step_entry.Frame(data, mass, actual_history, order)
        expected = pgs_step_entry.Exit(pgs_mixed_history(**state.mixed(mass, rounds, reference_history, order)),
                                       pgs_rigid_step(**state.rigid(rounds, reference_history)))
        before = tuple(value.copy() for value in (data.qvel, data.cvel, data.efc_force))
        actual = execute(model, frame)
        for value, original in zip((data.qvel, data.cvel, data.efc_force), before, strict=True):
            equal(value, original)
        frames.append((actual, expected, frame))
        if case != 'tail':
            actual_history, reference_history = actual.history, expected.history
    return case, frames


def _check_tail(first, second):
    for left, right in zip(first, second, strict=True):
        if isinstance(left, tuple):
            _check_tail(left, right)
        else:
            assert left[:128].tobytes() == right[:128].tobytes()
    assert not np.array_equal(first.impulse[-1], second.impulse[-1])


@pytest.mark.simulator
def test_mixed_exit(replay):
    case, frames = replay
    for actual, expected, frame in frames:
        step = actual.mixed
        _compare(step, expected.mixed)
        equal(step.history.impulse, step.impulse)
        equal(step.impulse[~step.history.valid].view(np.uint32), 0)
        if case == 'no_response':
            assert step.qvel.tobytes() == frame.data.qvel.tobytes()
            assert not step.history.valid.any()
    if case == 'reorder':
        equal(step.source[0], [1, -1, 0])
        equal(step.source[4], -1)
        with pytest.raises(AssertionError):
            _compare(step._replace(history=frames[0][0].mixed.history), expected.mixed)
    if case == 'tie':
        with pytest.raises(AssertionError):
            _compare(step._replace(impulse=step.round_impulse[:, -2]), expected.mixed)
    if case == 'tail':
        _check_tail(frames[0][0].mixed, step)


@pytest.mark.simulator
def test_rigid_exit(replay):
    case, frames = replay
    for actual, expected, _frame in frames:
        step = actual.rigid
        _compare(step, expected.rigid)
        equal(step.history.impulse, step.impulse)
        assert step.cvel[:, 0].tobytes() == expected.rigid.cvel[:, 0].tobytes()
        equal(step.impulse[~step.history.valid], 0)
    if case == 'reorder':
        equal(step.source[:2], [[1, 0], [-1, 0]])
        equal(step.source[4], -1)
    if case == 'withdraw':
        assert not frames[1][0].rigid.history.valid.any()
        equal(step.source, -1)
    if case == 'shared':
        assert step.history.valid.all() and np.any(step.impulse[..., 3:])
        assert not np.array_equal(step.round_impulse[:, -2], step.impulse)
    if case == 'seed':
        free = frames[0][2].data.cvel
        with pytest.raises(AssertionError):
            _compare(step._replace(cvel=step.cvel + (step.cvel - free)), expected.rigid)
    if case == 'tail':
        _check_tail(frames[0][0].rigid, step)
