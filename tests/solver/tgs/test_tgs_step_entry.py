"""Exercise the assembled entry, not a standalone sweep wrapper."""

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import loader
from neuron_sim.solver.core.iterative_step_state import BINDING, IterativeStepState
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.solver.tgs.tgs_contact_joint.reference import tgs_contact_joint
from neuron_sim.solver.tgs.tgs_contact_step.reference import tgs_contact_step
from tests.solver.core.test_iterative_step_state import assemble, scene

equal = np.testing.assert_array_equal
MOTION = ('xpos', 'xquat', 'linear', 'angular')
CONTACT = ('body', 'anchor', 'frame', 'gap0', 'friction', 'valid', 'restitution', 'threshold')
JOINT = ('joint_body', 'local_anchor', 'local_axis', 'target', 'side', 'joint_valid')
BOUND = 16 * np.finfo(np.float32).eps


def check_float(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=BOUND, atol=BOUND)


def fields(result):
    return dict(entry=result.entry, end=result.end, xpos=result.xpos, xquat=result.xquat, cvel=result.cvel,
                **{f'trace.{name}': value for name, value in result.trace._asdict().items()})


def compare(actual, expected):
    got, want = fields(actual), fields(expected)
    assert got.keys() == want.keys()
    worst = 0.
    for name, reference in want.items():
        value = got[name]
        assert value.shape == reference.shape and value.dtype == reference.dtype, name
        if reference.dtype == np.bool_ or name in ('entry', 'end'):
            equal(value, reference, err_msg=name)
            continue
        assert reference.dtype == np.float32 and np.isfinite(value).all(), name
        ratio = abs(value.astype(np.float64) - reference) / (BOUND * (1. + abs(reference.astype(np.float64))))
        peak = ratio.max(initial=0.)
        assert peak <= 1., (name, peak, np.unravel_index(ratio.argmax(), ratio.shape))
        worst = max(worst, peak)


def reference(kernel, state, contact_order=None, joint_order=None, **materials):
    args = state.temporal(kernel.substeps, kernel.iterations, joints=kernel.joints, **materials)
    for names, mask, order in ((CONTACT, 'valid', contact_order), (JOINT, 'joint_valid', joint_order)):
        if order is None:
            continue
        for name in names:
            value = args[name]
            if name in ('restitution', 'threshold'):
                value = np.broadcast_to(value, args[mask].shape)
            args[name] = value[np.arange(state.data.nenv)[:, None], order]
    solver = tgs_contact_joint if kernel.joints else tgs_contact_step
    return state.temporal_exit(solver(**args))


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def runner(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.tgs import tgs_step_entry
    from tests.support import kernel_contract_checks as _testing

    with pytest.MonkeyPatch.context() as patch:
        if request.param == 'trn2':
            patch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
            patch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
            from tests.support import compiled

            from tests.support.chip_probe import resources

            compile_neff = compiled._compile_bir_to_neff

            def observe(graph, options, inputs):
                args = (*options.neuronx_cc_args, '--internal-print-after=coloring_allocator_sb')
                return compile_neff(graph, replace(options, neuronx_cc_args=args), inputs)

            patch.setattr(compiled, '_compile_bir_to_neff', observe)

        def launch(kernel, *args):
            folder = tmp_path_factory.mktemp('tgs')
            neff, outputs = compiled.compile_trn2(kernel.function, *args, artifacts_dir=str(folder),
                                                  simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            resources(folder)
            for name, value in zip(kernel.output_names, outputs, strict=True):
                if name.endswith('_active'):
                    assert value.dtype == np.int32 and np.isin(value, [0, 1]).all()
            return outputs

        def run(model, state, *, budget=None, expected=None, **options):
            kernel = tgs_step_entry.build(model, **(budget or {}))
            assert kernel is tgs_step_entry.build(model, **(budget or {}))
            assert isinstance(kernel, _conv.Kernel) and 0 < kernel.sbuf_peak <= _conv.CAPACITY
            if expected is None:
                expected = reference(kernel, state, **options)
            if request.param == 'trn2':
                result = kernel.run(state.data, launch, **options)
            else:
                with _testing.simulator_only():
                    if not budget and not options:
                        result, info = _conv.run_segment(model, state.data, 'tgs_step_entry')
                        assert info['executed'] == 'simulator' and info['kernel_module'] == ops.label(
                            'tgs_step_entry', 'kernel')
                    else:
                        result = kernel.simulate(state.data, **options)
            compare(result, expected)
            return result

        yield run


def next_frame(models, result):
    state = assemble(models, result.xpos[:, 1:, 2], speeds=result.cvel[:, 1:, 5])
    args = state.temporal(2, 1, joints=True)
    motion = (result.xpos, result.xquat, result.cvel[..., 3:], result.cvel[..., :3])
    for name, value in zip(MOTION, motion, strict=True):
        equal(args[name], value)
    return state


@pytest.fixture(scope='module')
def sequence(runner):
    from neuron_sim.solver.tgs import tgs_step_entry

    models = scene()
    model = models[1]
    heights = [[.21875, .1875, .375], [.21875, .1875, .375], [.8125, .375, .1875]]
    first = assemble(models, heights, speeds=[[-1, -2, -2], [-3, -4, -2], [-5, -3, -1]])
    order = np.array([[0, 1], [1, 0], [0, 1]])
    kernel = tgs_step_entry.build(model)
    want = reference(kernel, first, order, order)
    initial = runner(model, first, contact_order=order, joint_order=order, expected=want)
    second = next_frame(models, initial)
    independent = next_frame(models, want)
    final = runner(model, second, expected=reference(kernel, independent))
    reverse = np.array([1, 0])
    shuffled = runner(model, second, contact_order=reverse, joint_order=reverse,
                      expected=reference(kernel, independent, reverse, reverse))
    return first, initial, second, final, shuffled


def test_continuous_clock_and_commit(sequence):
    for result in (sequence[1], sequence[3]):
        equal(result.entry[:, 0], 0)
        equal(result.end[:, -1], .125)
        equal(result.entry[:, 1:], result.end[:, :-1])
        equal(result.xpos, result.trace.xpos[:, :, -1])
        equal(result.xquat, result.trace.xquat[:, :, -1])
        equal(result.cvel[..., :3], result.trace.angular[:, :, -1])
        equal(result.cvel[..., 3:], result.trace.linear[:, :, -1])
        assert not np.shares_memory(result.trace.xpos, result.xpos)


def test_joint_and_contact_share_velocity(sequence):
    trace = sequence[1].trace
    check_float(trace.joint_impulse[0, 0], [1.25, 0])
    check_float(trace.contact_impulse[0, 1, :, 0], [.25, 0])
    check_float(trace.linear[0, 1, :, 2], [.5, .5])
    equal(trace.contact_active[0, 1], [True, False])


def test_replacement_by_candidate(sequence):
    first, _, second, final, _ = sequence
    equal(first.data.contact_cand[2], [2, -1])
    equal(second.data.contact_cand[2], [1, 0])
    assert final.trace.joint_active[2, 0, 0] and final.trace.contact_active[2, :, 0].all()
    check_float(final.trace.contact_impulse[2, :, 0, 0], [7., .25])


def test_second_frame_permutation(sequence):
    final, shuffled = sequence[-2:]
    for name, value in fields(final).items():
        rows = name.startswith('trace.') and name[6:] not in MOTION
        equal(fields(shuffled)[name], value[:, ::-1] if rows else value, err_msg=name)


@pytest.mark.simulator
def test_spinning_free_body_two_frames(runner):
    from neuron_sim.solver.tgs import tgs_step_entry

    source = mujoco.MjModel.from_xml_string('''<mujoco><option cone="elliptic" timestep=".125"/>
        <default><geom contype="0" conaffinity="0"/></default>
        <worldbody><geom type="plane" name="floor" size="4 4 1"/>
          <body><freejoint/><geom name="ball" size=".25" mass="1"/></body>
          <body pos="1 0 0"><joint type="slide" axis="0 0 1" range=".25 .75"/><geom size=".125" mass="1"/></body>
        </worldbody><contact><pair geom1="floor" geom2="ball" condim="1"/></contact></mujoco>''')
    models = source, loader.put_model(source)
    kernel = tgs_step_entry.build(models[1])
    first = assemble(models, [0, 0, .21875, 1, 0, 0, 0, .1875], speeds=[[0, 0, -1, .25, 0, 0, -1]])

    def reassemble(exit_state):
        pose = np.r_[exit_state.xpos[0, 1], exit_state.xquat[0, 1], exit_state.xpos[0, 2, 2]]
        speed = np.r_[exit_state.cvel[0, 1, 3:], exit_state.cvel[0, 1, :3], exit_state.cvel[0, 2, 5]]
        state = assemble(models, pose, speeds=[speed])
        equal(state.data.xipos, exit_state.xpos)
        equal(state.data.cvel, exit_state.cvel)
        return IterativeStepState(models[1], state.data.replace(xquat=exit_state.xquat.copy()))

    initial = runner(models[1], first)
    assert np.any(initial.trace.arm[:, :, 0] != initial.trace.arm[:, :, 1])
    want = reference(kernel, reassemble(reference(kernel, first)))
    final = runner(models[1], reassemble(initial), expected=want)
    assert final.xquat[0, 1, 1] > initial.xquat[0, 1, 1] > 0
    equal(final.cvel[0, 1, 0], .25)


def identical_lanes(result):
    for name, value in fields(result).items():
        assert value[0].tobytes() == value[1].tobytes(), name


def test_distinct_histories_no_seed(sequence):
    _, initial, second, final, _ = sequence
    assert not np.array_equal(initial.trace.contact_impulse[0], initial.trace.contact_impulse[1, ::-1])
    assert not np.array_equal(initial.trace.joint_impulse[0], initial.trace.joint_impulse[1, ::-1])
    for value in (initial.xpos, initial.xquat, initial.cvel):
        assert value[0].tobytes() == value[1].tobytes()
    for name in BINDING.reads:
        value = getattr(second.data, name)
        assert value[0].tobytes() == value[1].tobytes(), name
    identical_lanes(final)


def test_detect_leaked_impulse(sequence, runner):
    initial, second = sequence[1:3]
    velocity = second.data.cvel.copy()
    velocity[:2, 2, 5] += initial.trace.contact_impulse[[0, 1], [0, 1], 0, 0]
    contaminated = IterativeStepState(second.model, second.data.replace(cvel=velocity))
    result = runner(second.model, contaminated)
    with pytest.raises(AssertionError, match='xpos'):
        identical_lanes(result)


@pytest.mark.simulator
@pytest.mark.parametrize('mutation', ['first', 'twice'])
def test_detect_wrong_commit(sequence, mutation):
    from neuron_sim.solver.tgs import tgs_step_entry

    first, initial = sequence[:2]
    order = np.array([[0, 1], [1, 0], [0, 1]])
    want = reference(tgs_step_entry.build(first.model), first, order, order)
    wrong = initial.trace.xpos[:, :, 0] if mutation == 'first' else initial.xpos + .125 * initial.cvel[..., 3:]
    with pytest.raises(AssertionError, match='xpos'):
        compare(replace(initial, xpos=wrong), want)


@pytest.fixture(scope='module')
def rotating(runner):
    from neuron_sim.solver.tgs import tgs_step_entry

    models = scene()
    state = assemble(models, [[.21875, .5, .1875]] * 7)
    velocity = state.data.cvel.copy()
    velocity[:, 3, 0] = np.linspace(.125, .5, 7, dtype=np.float32)
    velocity[:, 3, 3] = .125
    state = IterativeStepState(models[1], state.data.replace(cvel=velocity))
    budget = dict(substeps=3, iterations=2, joints=False)
    options = dict(restitution=.75, threshold=.5)
    return runner(models[1], state, budget=budget, **options), reference(tgs_step_entry.build(models[1], **budget),
                                                                       state, **options)


def test_contact_rotation_and_slip(rotating):
    trace = rotating[0].trace
    assert np.any(trace.arm[:, :, 0] != trace.arm[:, :, -1])
    assert np.any(trace.impulse[..., 1:]) and np.any(trace.angular[..., 0])
    assert np.any(trace.xquat[:, :, 0] != trace.xquat[:, :, -1])


def test_bounce_once(rotating):
    trace = rotating[0].trace
    assert (trace.bounce[:, :, 0] > 0).all()
    equal(trace.bounce[:, :, 1:], 0)
    assert np.any(trace.gap[:, :, -1] > 0)


def test_detect_frozen_anchors(rotating):
    result, want = rotating
    frozen = np.repeat(result.trace.arm[:, :, :1], 3, axis=2)
    with pytest.raises(AssertionError, match='trace.arm'):
        compare(replace(result, trace=result.trace._replace(arm=frozen)), want)


@pytest.fixture(scope='module')
def tail(runner):
    models = scene()
    heights = [[.1875, .21875, .21875]] + [[.5, .5, .5]] * 127 + [[.5, .5, .5]]
    state = assemble(models, heights)
    return state, runner(models[1], state)


def test_tail_isolation(tail):
    state, actual = tail
    assert state.data.nenv == 129 and actual.trace.contact_active[0].any()
    for name, value in fields(actual).items():
        assert value.shape[0] == 129 and value[127].tobytes() == value[128].tobytes(), name


def test_fixed_and_disabled(tail):
    trace = tail[1].trace
    equal(trace.linear[:, 0], 0)
    equal(trace.angular[:, 0], 0)
    equal(trace.contact_impulse[1:], 0)
    equal(trace.joint_impulse[1:], 0)
    equal(trace.linear[-1, 1:, -1, 2], [-1, -2, -3])


def test_capacity_tie_and_double_c(tail):
    state, actual = tail
    ids = state.data.contact_cand[0]
    assert ids[0] == 0 and ids[1] in (1, 2)
    check_float(actual.trace.contact_impulse[0, 1, 0, 0], ids[1] + 1.5)
    double = assemble(scene(), [.1875, .21875, .21875], np.float64)
    equal(double.data.contact_cand[0], [0, 1])


@pytest.mark.parametrize('joints', [True, False])
def test_empty_tables(runner, joints):
    source = mujoco.MjModel.from_xml_string('<mujoco/>')
    model = loader.put_model(source)
    data = loader.put_data(source, [mujoco.MjData(source)], model, np.float32)
    state = IterativeStepState(model, constraint_assemble.run(model, data))
    result = runner(model, state, budget=dict(joints=joints, substeps=1))
    assert result.trace.gap.shape == (1, 0, 1)
    if joints:
        assert result.trace.joint_impulse.shape == (1, 0, 1)
    equal(result.cvel, 0)
    equal(result.xquat, state.data.xquat)
