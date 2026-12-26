"""Compare fresh assembly and archived continuation at the real TGS port."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.render.lighting import step_lighting
from neuron_sim.render.texture import step_texture
from neuron_sim.runtime import layout, layout_contact, plan
from neuron_sim.runtime.launcher import bind_batch
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.runtime.render_chain import UV
from neuron_sim.runtime.step_extension import StepExtension, with_extensions
from neuron_sim.solver.tgs import tgs_restart
from neuron_sim.solver.core.iterative_step_state import IterativeStepState
from neuron_sim.constraint.core.constraint_assemble import reference as constraint_assemble
from neuron_sim.solver.tgs.tgs_contact_step.reference import tgs_contact_step
from neuron_sim.types import Binding
from tests.solver.tgs.test_tgs_step_entry import compare, fields, reference
from tests.solver.core.test_iterative_step_state import assemble, scene

pytestmark = pytest.mark.simulator

equal = np.testing.assert_array_equal
MOTION = {'xpos', 'xquat', 'cvel'}


@pytest.fixture(scope='module')
def frame():
    from neuron_sim.solver.tgs import tgs_step_entry
    from tests.support import kernel_contract_checks as _testing

    with pytest.MonkeyPatch.context():
        models = scene()
        initial = assemble(models, [[.21875, .1875, .484375], [.375, .375, .4375],
                                    [.5, .5, .5], [.8125, .375, .1875]],
                           speeds=[[-1, -2, -2], [-1.5, -2, 0], [0, 0, 0], [-5, -3, -1]])
        kernel = tgs_step_entry.build(models[1], substeps=2, iterations=1, joints=True)
        with _testing.simulator_only():
            result = kernel.simulate(initial.data, restitution=.5)
        compare(result, reference(kernel, initial, restitution=.5))

        def rebuild(xpos, xquat, cvel):
            equal(xquat, result.xquat)
            return assemble(models, xpos[:, 1:, 2], speeds=cvel[:, 1:, 5]).data

        direct = assemble(models, result.trace.xpos[:, 1:, -1, 2], speeds=result.trace.linear[:, 1:, -1, 2])
        yield models[1], initial.data, result, rebuild, direct


@pytest.mark.parametrize(('substeps', 'iterations', 'joints'), [(1, 1, True), (2, 2, True), (3, 1, False)])
def test_continue(frame, substeps, iterations, joints):
    from neuron_sim.solver.tgs import tgs_step_entry
    from tests.support import kernel_contract_checks as _testing

    model, data, result, rebuild, direct = frame
    archive = tgs_restart.save(model, data, result, substeps=2)
    assert archive.keys() == MOTION
    restored = tgs_restart.restore(model, archive, rebuild)
    equal(data.contact_cand, [[1, 0], [-1, -1], [-1, -1], [2, -1]])
    equal(restored.contact_cand, [[2, -1], [1, 0], [-1, -1], [1, 0]])
    equal(data.efc_active[:, 1:3], [[1, 0], [0, 0], [0, 0], [0, 1]])
    equal(restored.efc_active[:, 1:3], [[0, 0], [1, 0], [0, 0], [1, 0]])
    order = np.array([[0, 1], [1, 0], [1, 0], [0, 1]])
    options = dict(contact_order=order, restitution=.75, joint_order=order if joints else None)
    kernel = tgs_step_entry.build(model, substeps=substeps, iterations=iterations, joints=joints)
    with _testing.simulator_only():
        continuous = kernel.simulate(direct.data, **options)
        resumed = kernel.simulate(restored, **options)
    compare(resumed, reference(kernel, direct, **options))
    expected = fields(continuous)
    for name, value in fields(resumed).items():
        equal(value, expected[name], strict=True, err_msg=name)
    equal(resumed.entry[:, 0], 0)
    equal(resumed.xpos[2], result.xpos[2])
    equal(result.trace.contact_impulse[0, 0, :, 0], [3, 0])
    impulse = resumed.trace.contact_impulse if joints else resumed.trace.impulse
    equal(impulse[0, 0, 0, 0], 3.5)
    equal(impulse[0, 1], 0)
    equal(resumed.cvel[0, 3, 5], 1.5)
    if not joints:
        equal(resumed.trace.bounce[0, 0], [1.5, 0, 0])
    next_archive = tgs_restart.save(model, restored, resumed, substeps=substeps)
    equal(next_archive['xpos'], resumed.trace.xpos[:, :, -1])


def test_reordered_candidates_and_poisoned_workspaces(frame):
    from neuron_sim.solver.tgs import tgs_step_entry
    from tests.support import kernel_contract_checks as _testing

    model, data, result, rebuild, direct = frame
    trace = result.trace
    dirty = trace._replace(contact_impulse=np.full_like(trace.contact_impulse, 100),
                           joint_impulse=np.full_like(trace.joint_impulse, -100),
                           contact_active=np.ones_like(trace.contact_active))
    archive = tgs_restart.save(model, data, replace(result, trace=dirty), substeps=2)
    assert archive.keys() == MOTION

    def swap(*motion):
        rows = rebuild(*motion)
        contacts = {spec.name: getattr(rows, spec.name).copy() for spec in layout_contact.FIELDS
                    if spec.name.startswith('contact_')}
        for value in contacts.values():
            value[1] = value[1, ::-1].copy()
        return constraint_assemble.run(model, rows.replace(**contacts))

    restored = tgs_restart.restore(model, archive, swap)
    equal(restored.contact_cand[1], [0, 1])
    order = np.array([[0, 1], [1, 0], [0, 1], [0, 1]])
    kernel = tgs_step_entry.build(model, joints=False, substeps=2)
    with _testing.simulator_only():
        resumed = kernel.simulate(restored, restitution=.75)
    compare(resumed, reference(kernel, direct, contact_order=order, restitution=.75))
    equal(resumed.trace.bounce[1, :, 0], [1.125, 1.5])
    equal(resumed.trace.impulse[1, :, 0, 0], [2.625, 4])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_rotating_exit_and_detached_motion(frame, dtype):
    models = scene()
    model = models[1]
    data = assemble(models, [.5, .5, .5], dtype, speeds=[[0, 0, 1]]).data
    data.cvel[0, 3, :3] = [1, 2, 3]
    state = IterativeStepState(model, data)
    trace = tgs_contact_step(**state.temporal(3, 1))
    result = state.temporal_exit(trace)
    archive = tgs_restart.save(model, data, result, substeps=3)
    quat = np.array([1., 0., 0., 0.])
    mujoco.mju_quatIntegrate(quat, np.array([1., 2., 3.]), .125)
    bound = 16 * np.finfo(dtype).eps
    ratio = abs(archive['xquat'][0, 3] - quat) / (bound * (1 + abs(quat)))
    assert ratio.max() <= 1
    equal(archive['cvel'][0, 3], [1, 2, 3, 0, 0, 1])
    equal(archive['xpos'][0, 3], [2, 0, .625])

    def rebuild(xpos, xquat, cvel):
        rows = assemble(models, xpos[:, 1:, 2], dtype, speeds=cvel[:, 1:, 5]).data
        matrix = np.empty(9)
        mujoco.mju_quat2Mat(matrix, xquat[0, 3].astype(float))
        rows.xmat[0, 3] = rows.ximat[0, 3] = matrix.reshape(3, 3)
        return rows.replace(xquat=xquat, cvel=cvel)

    restored = tgs_restart.restore(model, archive, rebuild)
    for name in MOTION:
        value = getattr(restored, 'xipos' if name == 'xpos' else name)
        equal(value, getattr(result, name), strict=True)
        assert not np.shares_memory(value, archive[name])


def test_declared_state_and_branch_isolation(frame):
    model, data, result, rebuild, _ = frame
    specs = (FieldSpec('load', ('nv',), 'real', 'advance', 'load'),
             FieldSpec('ticks', (), 'int', 'advance', 'ticks'),
             FieldSpec('enabled', (), 'bool', 'advance', 'enabled'),
             FieldSpec('draws', (), 'uint64', 'advance', 'draws'),
             FieldSpec('episode', (), 'uint32', 'advance', 'episode'))
    state = dict(load=np.arange(12, dtype=np.float32).reshape(4, 3), ticks=np.arange(4, dtype=np.int32),
                 enabled=np.array([True, False, False, True]),
                 draws=np.array([0, 1, 2 ** 40, 2 ** 64 - 1], dtype=np.uint64),
                 episode=np.array([7, 0, 2 ** 32 - 1, 3], dtype=np.uint32))
    extension = StepExtension(Binding('advance_load', (), tuple(state)), 'advance', specs)
    extended = with_extensions(model, extension)
    source = bind_batch(extended, data, **state)
    archive = tgs_restart.save(extended, source, result, substeps=2)
    assert archive.keys() == MOTION | state.keys()
    for name in MOTION:
        assert not np.shares_memory(archive[name], getattr(result, name))
    for name in state:
        getattr(source, name).fill(0)
    left = tgs_restart.restore(extended, archive, rebuild)
    right = tgs_restart.restore(extended, archive, rebuild)
    for name, value in state.items():
        getattr(left, name).fill(0)
        equal(getattr(right, name), value, strict=True)
        equal(archive[name], value, strict=True)
    with pytest.raises(ValueError, match='declared'):
        tgs_restart.restore(model, archive, rebuild)
    with pytest.raises(ValueError, match='ticks'):
        tgs_restart.restore(extended, dict(archive, ticks=state['ticks'].astype(np.float32)), rebuild)
    with pytest.raises(ValueError, match='draws'):
        tgs_restart.restore(extended, dict(archive, draws=state['draws'].astype(np.int64)), rebuild)


def _with_chain(model, chain):
    stat = dict(model.stat)
    stat[plan.EXTENSION_KEY] = (*plan.declarations(model), chain)
    return replace(model, stat=stat)


@pytest.mark.parametrize('chain', [step_texture.CHAIN, step_lighting.LIGHTING])
def test_render_chain_has_no_archived_state(frame, chain):
    model, data, result, _, _ = frame
    archive = tgs_restart.save(_with_chain(model, chain), data, result, substeps=2)
    plain = tgs_restart.save(model, data, result, substeps=2)
    assert archive.keys() == plain.keys() == MOTION
    for name in MOTION:
        equal(archive[name], plain[name], strict=True)


def test_restore_beside_lighting(frame):
    model, data, result, rebuild, _ = frame
    lit = _with_chain(model, step_lighting.LIGHTING)
    archive = tgs_restart.save(lit, data, result, substeps=2)
    restored = tgs_restart.restore(lit, archive, rebuild)
    expected = tgs_restart.restore(model, archive, rebuild)
    for name in ('xpos', 'xquat', 'cvel', 'qpos', 'qvel'):
        equal(getattr(restored, name), getattr(expected, name), strict=True, err_msg=name)


def test_restore_beside_texture(frame):
    model, data, result, rebuild, _ = frame
    textured = _with_chain(model, step_texture.CHAIN)
    archive = tgs_restart.save(textured, data, result, substeps=2)
    assert archive.keys() == MOTION
    dtype = archive['xpos'].dtype
    uv = np.full((data.nenv, *layout.field_shapes(UV, textured)[0]), .25, dtype)
    restored = tgs_restart.restore(textured, archive, rebuild, inputs={UV.name: uv})
    expected = tgs_restart.restore(model, archive, rebuild)
    for name in ('xpos', 'xquat', 'cvel', 'qpos', 'qvel'):
        equal(getattr(restored, name), getattr(expected, name), strict=True, err_msg=name)
    equal(restored.raster_uv, uv, strict=True)
    assert not np.shares_memory(restored.raster_uv, uv)

    def untouched(*motion):
        raise AssertionError('reassembled before the inputs were checked')

    with pytest.raises(ValueError, match='raster_uv'):
        tgs_restart.restore(textured, archive, untouched)
    with pytest.raises(ValueError, match='raster_uv'):
        tgs_restart.restore(textured, archive, untouched, inputs={UV.name: uv[..., :1]})
    with pytest.raises(ValueError, match='raster_uv'):
        tgs_restart.restore(textured, archive, untouched, inputs={UV.name: uv.astype(np.float64)})
    with pytest.raises(ValueError, match='raster_uv'):
        tgs_restart.restore(model, archive, untouched, inputs={UV.name: uv})


@pytest.mark.parametrize('name', ['contact_impulse', 'joint_impulse', 'bounce', 'contact_active', 'contact_cand',
                                  'efc_force', 'history', 'trace', 'entry'])
def test_forbidden_archive_port(frame, name):
    model, data, result, rebuild, _ = frame
    archive = tgs_restart.save(model, data, result, substeps=2)
    archive[name] = np.ones((data.nenv, 2), np.float32)
    with pytest.raises(ValueError, match='declared'):
        tgs_restart.restore(model, archive, rebuild)


@pytest.mark.parametrize('name', ['entry', 'end', 'xpos', 'xquat', 'angular', 'linear', 'joint_impulse', 'prefix'])
def test_reject_partial_commit(frame, name):
    model, data, result, _, _ = frame
    trace = result.trace
    if name == 'prefix':
        short = type(trace)(*(value[:, :, :1] for value in trace))
        result = replace(result, entry=result.entry[:, :1], end=result.end[:, :1], trace=short,
                         xpos=short.xpos[:, :, 0], xquat=short.xquat[:, :, 0],
                         cvel=np.concatenate((short.angular[:, :, 0], short.linear[:, :, 0]), axis=-1))
    elif name == 'joint_impulse':
        result = replace(result, trace=trace._replace(joint_impulse=trace.joint_impulse[:, :, :1]))
    elif name in ('entry', 'end'):
        clock = getattr(result, name).copy()
        clock[-1, -1] = 0
        result = replace(result, **{name: clock})
    elif name == 'xpos':
        result = replace(result, xpos=trace.xpos[:, :, 0])
    elif name == 'xquat':
        quat = result.xquat.copy()
        quat[-1, -1] = [0, 1, 0, 0]
        result = replace(result, xquat=quat)
    else:
        velocity = result.cvel.copy()
        velocity[-1, -1, 0 if name == 'angular' else 3] += 1
        result = replace(result, cvel=velocity)
    with pytest.raises(ValueError, match='clock|trace|final integrated'):
        tgs_restart.save(model, data, result, substeps=2)


def test_a_diverged_row_stays_in_its_row(frame):
    """A NaN in one row's commit and last substep is that row's commit: save keeps it and the other rows."""
    model, data, result, _, _ = frame
    trace = result.trace
    xpos, path = result.xpos.copy(), trace.xpos.copy()
    xpos[1], path[1] = np.nan, np.nan
    archive = tgs_restart.save(model, data, replace(result, xpos=xpos, trace=trace._replace(xpos=path)), substeps=2)
    assert np.isnan(archive['xpos'][1]).all()
    equal(np.delete(archive['xpos'], 1, axis=0), np.delete(result.xpos, 1, axis=0))


def test_an_incomplete_clock_names_its_rows(frame):
    model, data, result, _, _ = frame
    clock = result.entry.copy()
    clock[2] = 0
    clock[2, 0] = 1
    with pytest.raises(ValueError, match=r'incomplete TGS clock in environments \[2\]'):
        tgs_restart.save(model, data, replace(result, entry=clock), substeps=2)


def test_no_stale_assembly(frame):
    model, data, result, _, _ = frame
    archive = tgs_restart.save(model, data, result, substeps=2)
    with pytest.raises(ValueError, match='xpos'):
        tgs_restart.restore(model, archive, lambda *motion: data)


def test_reassembly_check_allows_rounding_only(frame):
    """Restore accepts the last-bit rounding of a reassembly and a negated quaternion, not a changed motion."""
    model, data, result, rebuild, _ = frame
    archive = tgs_restart.save(model, data, result, substeps=2)
    eps = np.finfo(archive['xpos'].dtype).eps

    def nudged(**change):
        def build(*motion):
            rows = rebuild(*motion)
            return rows.replace(**{name: edit(getattr(rows, name).copy()) for name, edit in change.items()})
        return build

    tgs_restart.restore(model, archive, nudged(xipos=lambda value: value * (1 + 4 * eps)))
    tgs_restart.restore(model, archive, nudged(cvel=lambda value: value + 4 * eps))
    tgs_restart.restore(model, archive, nudged(xquat=lambda value: -value))
    with pytest.raises(ValueError, match='reassembly changed xpos'):
        tgs_restart.restore(model, archive, nudged(xipos=lambda value: value + 1e-3))
    with pytest.raises(ValueError, match='reassembly changed cvel'):
        tgs_restart.restore(model, archive, nudged(cvel=lambda value: value * 1.001 + 1e-3))

    def poisoned(value):
        value[1] = np.nan
        return value

    # A NaN that the archive does not hold is a changed motion, not rounding.
    with pytest.raises(ValueError, match='reassembly changed xpos'):
        tgs_restart.restore(model, archive, nudged(xipos=poisoned))
