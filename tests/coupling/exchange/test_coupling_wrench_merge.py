"""Independent world-origin budgets and handoffs from all six exchange probes, then the kernel against the reference.

The kernel cases exercise the same physical batches in NKI and trn2 instruction simulation.
"""

import inspect
from itertools import count
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.coupling.exchange.coupling_wrench_merge import static as ports
from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import reference as cable_rigid_exchange
from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange import reference as cloth_rigid_exchange
from neuron_sim.coupling.exchange.coupling_wrench_merge import reference as coupling_wrench_merge
from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import reference as fem_rigid_exchange
from neuron_sim.coupling.mpm_rigid.mpm_rigid_exchange import reference as mpm_rigid_exchange
from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange import reference as pbd_rigid_exchange
from neuron_sim.coupling.sph_rigid.sph_rigid_exchange import reference as sph_rigid_exchange
from neuron_sim.coupling.exchange.coupling_wrench_merge.reference import from_exchange, run
from neuron_sim.coupling.exchange.coupling_wrench_merge.static import BINDING, Source
from neuron_sim.coupling.exchange.coupling_wrench_merge import reference as numpy_ref
from tests.support import compiled as compiled_support
from tests.support.chip_probe import resources
from tests.coupling.cable_rigid import test_cable_rigid_exchange as cable_rigid_exchange_test
from tests.coupling.cloth_rigid import test_cloth_rigid_exchange as cloth_rigid_exchange_test
from tests.coupling.fem_rigid import test_fem_rigid_exchange as fem_rigid_exchange_test
from tests.coupling.mpm_rigid import test_mpm_rigid_exchange as mpm_rigid_exchange_test
from tests.coupling.pbd_rigid import test_pbd_rigid_exchange as pbd_rigid_exchange_test
from tests.coupling.sph_rigid import test_sph_rigid_exchange as sph_rigid_exchange_test

dtypes = pytest.mark.parametrize('dtype', [np.float32, np.float64])


def _reference_check(actual, reference, dtype):
    assert actual.dtype == dtype and actual.shape == reference.shape
    ratio = abs(actual.astype(float) - reference) / (16 * np.finfo(dtype).eps * (1 + abs(reference)))
    assert np.all(ratio <= 1)


def _block(dtype, count, family):
    rng = np.random.default_rng(85)
    env, slot = np.indices((count, 5))

    def vectors():
        return rng.integers(-16, 17, (*env.shape, 3)).astype(dtype) / 8

    start = (8 + slot).astype(dtype) / 8
    return Source(family, slot + 17, (env + slot) % 3, (env + slot) % 7 != 0,
                  start, start + (slot % 3 + 1).astype(dtype) / 8, vectors(), vectors(), vectors())


def _budget(center, fixed, end, sources):
    result = run(center, fixed, 1, end, sources)
    linear = np.zeros(center.shape, float)
    origin = np.zeros_like(linear)
    for block in sources:
        for row, slot in np.ndindex(block.active.shape):
            if not block.active[row, slot]:
                continue
            body = block.body_id[row, slot]
            duration = float(block.end[row, slot]) - float(block.start[row, slot])
            weight = {'mpm': 1., 'pbd': 1. / duration}.get(block.family, duration)
            impulse = block.reaction[row, slot].astype(float) * weight
            linear[row, body] += impulse
            origin[row, body] += np.cross(block.point[row, slot].astype(float), impulse)
            origin[row, body] += block.moment[row, slot].astype(float) * weight
    angular = origin - np.cross(center.astype(float), linear)
    duration = end.astype(float)[:, None, None] - 1
    for actual, expected in zip(result[:-1], (
        linear, angular, np.where(fixed[..., None], -linear, 0), np.where(fixed[..., None], -angular, 0),
        linear / duration, angular / duration, np.concatenate((linear, angular), axis=2) / duration,
    ), strict=True):
        _reference_check(actual, expected, center.dtype.type)
    assert_array_equal(result.source_valid, np.hstack([block.active for block in sources]), strict=True)
    return result


@dtypes
@pytest.mark.parametrize('count', [4, 129])
def test_mixed_tail_reorder_and_release(dtype, count):
    center = np.arange(count * 9).reshape(count, 3, 3).astype(dtype) % 13 / 8
    fixed = np.indices(center.shape[:2]).sum(axis=0) % 3 == 1
    end = 2 + np.arange(count, dtype=dtype) % 4 / 8
    sources = [_block(dtype, count, name) for name in ('sph', 'mpm', 'cloth', 'cable', 'fem')]
    sources[-1].active[:] = True
    first = _budget(center, fixed, end, sources)
    reordered = [Source(block.family, *(field[:, ::-1] for field in block[1:])) for block in sources[::-1]]
    second = _budget(center, fixed, end, reordered)
    assert_array_equal(second.xfrc_applied, first.xfrc_applied)
    sources[-1].active[-1, 2] = False
    sources[-1].reaction[-1, 2] = np.nan
    sources[-1].body_id[-1, 2] = -1
    sources[-1].start[-1, 2] = np.nan
    third = _budget(center, fixed, end, sources)
    assert_array_equal(third.xfrc_applied[:-1], first.xfrc_applied[:-1])
    assert np.any(third.xfrc_applied[-1] != first.xfrc_applied[-1])


@dtypes
@pytest.mark.parametrize('offset', [0, 2])
def test_cancellation_and_couple(dtype, offset):
    center = np.array([[[3, 4, 5]]], dtype)
    fluid = Source('sph', np.array([[5]]), np.array([[0]]), np.array([[True]]), 3, 3.25,
                   center.copy(), np.array([[[8, 0, 0]]], dtype))
    grid = fluid._replace(family='mpm', point=center + np.array([0, offset, 0], dtype),
                          reaction=np.array([[[-2, 0, 0]]], dtype), start=3.125, end=3.5)
    result = run(center, np.array([[False]]), 3, 3.5, [fluid, grid])
    assert_array_equal(result.body_impulse, 0)
    assert_array_equal(result.angular_impulse, [[[0, 0, 2 * offset]]])
    assert_array_equal(result.xfrc_applied, [[[0, 0, 0, 0, 0, 4 * offset]]])


@dtypes
def test_binding_empty_and_adjacent_substeps(dtype):
    assert coupling_wrench_merge.BINDING is ports.BINDING
    assert tuple(inspect.signature(run).parameters) == ports.BINDING.reads
    assert ports.STAGES == () and ports.BINDING.writes == ports.Merge._fields
    center = np.zeros((4, 3, 3), dtype)
    fixed = np.zeros((4, 3), bool)
    empty = run(center, fixed, 1, 3, [])
    assert empty.source_valid.shape == (4, 0)
    assert_array_equal(empty.xfrc_applied, 0)
    first = _block(dtype, 4, 'cloth')
    second = first._replace(start=first.end, end=first.end + dtype(.25), reaction=-first.reaction)
    _budget(center, fixed, np.full(4, 3, dtype), [second, first])


@dtypes
@pytest.mark.parametrize('fault', ['duplicate', 'overlap', 'outside', 'zero', 'target', 'identity', 'nan', 'step'])
def test_reject_invalid_settlement(dtype, fault):
    block = _block(dtype, 4, 'cable')
    other = block._replace(active=np.zeros_like(block.active), body_id=(block.body_id + 1) % 3)
    if fault in ('duplicate', 'overlap'):
        other.active[0, 1] = True
        if fault == 'overlap':
            other = other._replace(start=block.start + dtype(.125))
    elif fault == 'outside':
        block.end[0, 1] = 3
    elif fault == 'zero':
        block.end[0, 1] = block.start[0, 1]
    elif fault == 'target':
        block.body_id[0, 1] = -1
    elif fault == 'identity':
        block.source_id[0, 1] = -1
    elif fault == 'nan':
        block.point[0, 1] = np.nan
    with pytest.raises(ValueError):
        run(np.zeros((4, 3, 3), dtype), np.zeros((4, 3), bool), 1, 1 if fault == 'step' else 2, [block, other])


@dtypes
def test_particle_probes(dtype):
    fluid = sph_rigid_exchange_test.scene(dtype, 4)
    wall = sph_rigid_exchange.run(**fluid)
    owners = np.take_along_axis(fluid['wall_body_id'], fluid['wall_id'], axis=1)
    samples = np.broadcast_to(np.arange(owners.shape[1]), owners.shape)
    sph = from_exchange('sph', wall, samples, owners, fluid['boundary_valid'], 0, fluid['dt'])
    model, data = mpm_rigid_exchange_test._scene(dtype, 4)
    grid = mpm_rigid_exchange.run(model, mpm_rigid_exchange.rebuild(model, data))
    target = (data.boundary_body_id[..., None] == data.rigid_id[:, None]).argmax(axis=-1)
    mpm = from_exchange('mpm', grid, data.boundary_id, target, data.enabled, 0, data.dt)
    center = fluid['xpos']
    result = run(center, data.fixed, 0, .25, [sph, mpm])
    dt = fluid['dt'].astype(float)[:, None, None]
    total = wall.body_force.astype(float) * dt + grid.body_impulse
    shift = np.cross(data.rigid_xpos.astype(float) - center, grid.body_impulse)
    angular = wall.body_torque.astype(float) * dt + grid.angular_impulse + shift
    _reference_check(result.body_impulse, total, dtype)
    _reference_check(result.angular_impulse, angular, dtype)
    assert_array_equal(result.source_valid, np.hstack((fluid['boundary_valid'], data.enabled)))


@dtypes
def test_attachment_probes(dtype):
    mesh, model, data = fem_rigid_exchange_test.scene(dtype, 4)
    solid = fem_rigid_exchange.run(model, data)
    fem = from_exchange('fem', solid, np.broadcast_to(mesh['link_id'], data.active.shape),
                        np.broadcast_to(mesh['body_id'], data.active.shape), data.active, 0, .125)
    fabric = cloth_rigid_exchange_test._scene(dtype, 4)
    fabric['seam_active'][1::2] = False
    sheet = cloth_rigid_exchange.run(**fabric)
    cloth = from_exchange('cloth', sheet, fabric['attachment_id'], fabric['body'], fabric['active'], 0, .125)
    line = cable_rigid_exchange_test._case(dtype, 4)
    rope = cable_rigid_exchange.run(**line)
    cable = from_exchange('cable', rope, line['connection_id'], line['body_id'],
                          line['connection_id'] >= 0, 0, line['dt'])
    result = run(data.xpos, data.body_fixed, 0, .125, [cloth, cable, fem])
    total = np.zeros_like(data.xpos, dtype=float)
    torque = np.zeros_like(total)
    for probe, center in ((solid, data.xpos), (sheet, fabric['xpos']), (rope, line['xpos'])):
        total += probe.body_force
        torque += probe.body_torque + np.cross(center.astype(float) - data.xpos, probe.body_force)
    _reference_check(result.body_force, total, dtype)
    _reference_check(result.body_torque, torque, dtype)
    assert_array_equal(result.source_valid, np.hstack((sheet.active_id >= 0, rope.active, solid.active_id >= 0)))


@dtypes
@pytest.mark.parametrize('rounds', [0, 1, 3])
def test_projection_probes(dtype, rounds):
    args = pbd_rigid_exchange_test._scene(dtype, 4, rounds)
    args['constraint_valid'][2, 0] = False
    probe = pbd_rigid_exchange.run(**args)
    anchors = np.zeros_like(probe.delta_multiplier)
    center = args['predicted_xpos'][:, 0].copy()
    angular = np.zeros_like(center, dtype=float)
    for sweep in range(rounds):
        for index in range(2):
            anchors[:, sweep, index] = center + args['local_anchor'][:, index]
            arm = anchors[:, sweep, index].astype(float) - args['xpos'][:, 0]
            angular -= np.cross(arm, probe.delta_multiplier[:, sweep, index]) / args['timestep']
            center += probe.translation[:, sweep, index]
    active = args['constraint_valid']
    source = from_exchange('pbd', probe, np.broadcast_to(args['link_id'], active.shape),
                           np.broadcast_to(args['body_id'], active.shape), active, 0, args['timestep'], point=anchors)
    result = run(args['xpos'], ~args['body_valid'], 0, 1, [source])
    _reference_check(result.body_impulse[:, 0], -probe.multiplier.astype(float).sum(axis=1) / args['timestep'], dtype)
    _reference_check(result.angular_impulse[:, 0], angular, dtype)
    assert_array_equal(result.source_valid, probe.history.valid)


def _scales(center, fixed, begin, end, sources, expected):
    scales = [np.zeros_like(field, dtype=float) for field in expected[:-1]]
    for source in sources:
        for slot in range(source.active.shape[1]):
            active = np.zeros_like(source.active)
            active[:, slot] = source.active[:, slot]
            term = numpy_ref.run(center, fixed, begin, end, [source._replace(active=active)])
            for scale, field in zip(scales, term[:-1], strict=True):
                scale += abs(field.astype(float))
    return scales


def _kernel_check(actual, expected, scales):
    assert actual._fields == BINDING.writes
    worst = (0., '', 0)
    absolute = 0.
    assert_array_equal(actual.source_valid, expected.source_valid, strict=True)
    for name, value, reference, scale in zip(BINDING.writes[:-1], actual[:-1], expected[:-1], scales, strict=True):
        assert value.shape == reference.shape and value.dtype == reference.dtype, name
        error = abs(value.astype(float) - reference)
        ratio = error / (16 * float(np.finfo(np.float32).eps) * (1 + scale))
        index = np.unravel_index(ratio.argmax(), ratio.shape)
        assert ratio[index] <= 1, (name, index, value[index], reference[index], ratio[index])
        worst = max(worst, (float(ratio[index]), name, int(index[0])))
        absolute = max(absolute, float(error.max()))
    assert_array_equal(actual.xfrc_applied, np.concatenate((actual.body_force, actual.body_torque), axis=-1))


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path):
    from nki import _config

    from neuron_sim.coupling.exchange.coupling_wrench_merge import kernel as device
    from tests.support import kernel_contract_checks as _testing

    def launch(center, fixed, begin, end, sources, reference=None, group=1):
        assert device.BINDING is BINDING is numpy_ref.BINDING
        reference = sources if reference is None else reference
        expected = numpy_ref.run(center, fixed, begin, end, reference)
        scales = _scales(center, fixed, begin, end, reference, expected)
        model, data = device.bind(center, fixed, begin, end, sources)
        kernel = device.build(model, G=group)
        assert kernel.reads == BINDING.reads and kernel.writes == BINDING.writes
        assert kernel.sbuf_peak <= 212984
        with patch.object(numpy_ref, 'run', side_effect=AssertionError('host fallback')):
            if request.param == 'nki':
                with _testing.simulator_only():
                    result = kernel.simulate(data)
            else:
                compile_trn2 = compiled_support.namespace()['compile_trn2']
                batches = count()

                def compiled(*inputs):
                    folder = tmp_path / str(next(batches))
                    folder.mkdir()
                    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
                        neff, outputs = compile_trn2(kernel.function, *inputs, artifacts_dir=str(folder),
                                                    simulate_compiled=True)
                    assert Path(neff).stat().st_size > 0
                    log = (folder / 'log-neuron-cc.txt').read_text()
                    assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
                    stats = resources(folder)
                    assert 0 < stats['sbuf_bytes_per_partition'] <= 212984
                    for index, value in enumerate(outputs):
                        assert_array_equal(value, np.load(folder / 'sg00' / f'output_{index}-birsim.npy'), strict=True)
                    return outputs

                with patch.object(kernel, 'simulate_batch', side_effect=compiled) as witness:
                    result = kernel.simulate(data)
                    assert witness.call_count == (len(center) + 128 * group - 1) // (128 * group)
        actual = device.unpack(result, model)
        _kernel_check(actual, expected, scales)
        assert_array_equal(actual.support_impulse, np.where(fixed[..., None], -actual.body_impulse, 0))
        assert_array_equal(actual.support_angular_impulse, np.where(fixed[..., None], -actual.angular_impulse, 0))
        return actual

    return launch


def _source(family, batch, seed):
    env, slot = np.indices((batch, 3))
    rng = np.random.default_rng(seed)

    def vector():
        return rng.integers(-32, 33, (*slot.shape, 3)).astype(np.float32) / 16

    start = 1 + slot.astype(np.float32) / 8
    end = start + (1 + (env + slot) % 3).astype(np.float32) / 8
    return Source(family, slot + 2**40, (slot + env) % 2, (slot + env + seed) % 5 != 0,
                  start, end, vector(), vector(), vector())


@pytest.mark.simulator
@pytest.mark.parametrize(('case', 'batch'), [
    ('single', 1), ('shared', 4), ('full', 128), ('tail', 129), ('group', 129), ('masked', 4),
    ('fixed', 4), ('no_response', 4), ('moment', 4), ('adjacent', 4), ('empty', 4), ('variable', 7),
])
def test_settlement(execute, case, batch):
    center = np.random.default_rng(185).uniform(-1, 1, (batch, 2, 3)).astype(np.float32)
    fixed = np.indices(center.shape[:2]).sum(axis=0) % 2 == 0
    end = np.full(batch, 2., np.float32)
    families = ('sph', 'mpm', 'pbd', 'fem', 'cloth', 'cable')
    sources = [_source(family, batch, seed) for seed, family in enumerate(families)]
    if case == 'shared':
        for source in sources:
            source.body_id.fill(0)
        center[:, 1] = np.nan
    elif case == 'full':
        for source in sources:
            source.active.fill(True)
    elif case == 'tail':
        sources[1].reaction[-1, 0] = [11, 12, 13]
    elif case == 'masked':
        for source in sources:
            for field in (source.point, source.reaction, source.moment, source.start, source.end):
                field[~source.active] = np.nan
            source.body_id[~source.active] = -1
    elif case == 'fixed':
        fixed.fill(True)
    elif case == 'no_response':
        for source in sources:
            source.reaction.fill(0)
            source.moment.fill(0)
    elif case == 'moment':
        for source in sources:
            source.reaction.fill(0)
    elif case == 'adjacent':
        first = sources[0]
        sources = [first._replace(start=first.end, end=first.end + .125, body_id=1 - first.body_id), first]
    elif case == 'empty':
        sources = []
    elif case == 'variable':
        end += np.arange(batch, dtype=np.float32) / 10
    result = execute(center, fixed, 1, end, sources, group=2 if case == 'group' else 1)
    if case in ('empty', 'no_response'):
        assert_array_equal(result.xfrc_applied, 0)
    if case == 'shared':
        assert_array_equal(result.xfrc_applied[:, 1], 0)
    if case == 'moment':
        assert_array_equal(result.body_impulse, 0)
        assert result.angular_impulse.any()


@pytest.mark.simulator
def test_couple(execute):
    center = np.zeros((4, 2, 3), np.float32)
    fixed = np.zeros((4, 2), bool)
    ids = np.zeros((4, 1), int)
    force = np.zeros_like(center[:, :1])
    force[:, 0, 0] = 8
    fluid = Source('sph', ids, ids, ids == 0, 0, .25, center[:, :1], force)
    grid = fluid._replace(family='mpm', point=fluid.point.copy(), reaction=-fluid.reaction / 4)
    grid.point[:, 0, 1] = 2
    result = execute(center, fixed, 0, .5, [fluid, grid])
    assert_array_equal(result.body_impulse, 0)
    assert_array_equal(result.angular_impulse[:, 0, 2], 4)
    assert (abs(result.body_torque[:, 0, 2] - 8) <= 16 * np.finfo(np.float32).eps * 9).all()


@pytest.mark.simulator
@pytest.mark.parametrize('case', ['particles', 'attachments', 'grid_solid', 'project', 'unsolved', 'zero_rounds'])
def test_exchange_outputs(execute, case):
    from neuron_sim.coupling.cable_rigid.cable_rigid_exchange import kernel as cable_rigid_exchange
    from neuron_sim.coupling.cloth_rigid.cloth_rigid_exchange import kernel as cloth_rigid_exchange
    from neuron_sim.coupling.fem_rigid.fem_rigid_exchange import kernel as fem_rigid_exchange
    from neuron_sim.coupling.mpm_rigid.mpm_rigid_exchange import kernel as mpm_rigid_exchange
    from neuron_sim.coupling.pbd_rigid.pbd_rigid_exchange import kernel as pbd_rigid_exchange
    from neuron_sim.coupling.sph_rigid.sph_rigid_exchange import kernel as sph_rigid_exchange
    from neuron_sim.coupling.exchange.coupling_wrench_merge import kernel as device

    sources, reference = [], []

    def add(*args, **kwargs):
        sources.append(device.from_exchange(*args, **kwargs))
        reference.append(numpy_ref.from_exchange(*args, **kwargs))

    if case == 'particles':
        fluid = sph_rigid_exchange_test.scene(np.float32, 4)
        wall = sph_rigid_exchange.run(**fluid)
        owners = np.take_along_axis(fluid['wall_body_id'], fluid['wall_id'], axis=1)
        add('sph', wall, np.indices(owners.shape)[1], owners, fluid['boundary_valid'], 0, fluid['dt'])
        center = fluid['xpos']
    elif case == 'attachments':
        fabric = cloth_rigid_exchange_test._scene(np.float32, 4)
        fabric['seam_active'][1::2] = False
        sheet = cloth_rigid_exchange.run(**fabric)
        add('cloth', sheet, fabric['attachment_id'], fabric['body'], fabric['active'], 0, .125)
        line = cable_rigid_exchange_test._case(np.float32, 4)
        rope = cable_rigid_exchange.run(**line)
        add('cable', rope, line['connection_id'], line['body_id'], line['connection_id'] >= 0, 0, line['dt'])
        center = line['xpos']
    elif case == 'grid_solid':
        model, data = mpm_rigid_exchange_test._scene(np.float32, 4)
        snapshot = mpm_rigid_exchange_test.exchange.rebuild(model, data)
        grid = mpm_rigid_exchange.build(model).simulate(snapshot)
        target = (data.boundary_body_id[..., None] == data.rigid_id[:, None]).argmax(axis=-1)
        add('mpm', grid, data.boundary_id, target, np.ones_like(data.enabled), 0, data.dt)
        mesh, model, data = fem_rigid_exchange_test.scene(np.float32, 4)
        solid = fem_rigid_exchange.build(model).simulate(data)
        add('fem', solid, np.broadcast_to(mesh['link_id'], data.active.shape),
            np.broadcast_to(mesh['body_id'], data.active.shape), data.active, 0, .125)
        center = data.xpos
    else:
        rounds = 0 if case == 'zero_rounds' else 2
        args = pbd_rigid_exchange_test._scene(np.float32, 4, rounds)
        if case == 'unsolved':
            args['inv_mass'][::2] = 0
            args['body_inv_mass'][::2] = 0
            args['compliance'][::2] = 0
        probe = pbd_rigid_exchange.run(**args)
        anchors = np.empty_like(probe.delta_multiplier)
        position = args['predicted_xpos'][:, 0].copy()
        for sweep in range(rounds):
            for slot in range(2):
                anchors[:, sweep, slot] = position + args['local_anchor'][:, slot]
                position += probe.translation[:, sweep, slot]
        active = args['constraint_valid']
        add('pbd', probe, np.broadcast_to(args['link_id'], active.shape),
            np.broadcast_to(args['body_id'], active.shape), active, 0, args['timestep'], point=anchors)
        center = args['xpos']
    result = execute(center, np.zeros(center.shape[:2], bool), 0, .5, sources, reference)
    if case in ('unsolved', 'zero_rounds'):
        assert not result.source_valid[::2].any()
        assert_array_equal(result.xfrc_applied[::2], 0)


@pytest.mark.simulator
def test_nki_transaction():
    from neuron_sim.coupling.exchange.coupling_wrench_merge import kernel as device
    from tests.support import kernel_contract_checks as _testing

    source = _source('fem', 4, 3)
    args = np.zeros((4, 2, 3), np.float32), np.zeros((4, 2), bool), 1, 2
    reference_result = numpy_ref.run(*args, [source])
    scales = _scales(*args, [source], reference_result)
    with _testing.simulator_only():
        _kernel_check(device.run(*args, [source]), reference_result, scales)
    with pytest.raises(ValueError, match='overlapping'):
        device.run(*args, [source, source._replace(body_id=1 - source.body_id)])


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['target', 'double_time', 'missing_moment'])
def test_nki_detects_fault(monkeypatch, fault):
    from neuron_sim.coupling.exchange.coupling_wrench_merge import kernel as device
    from tests.support import kernel_contract_checks as _testing

    block = device._block

    def broken(cx, family, raw, count, rounds, slot, offset, points, impulses, moments, valid):
        block(cx, family, raw, count, rounds, slot, offset, points, impulses, moments, valid)
        if fault == 'target':
            target = cx.fields['body_id']
            cx.issue('fill', target, target, 0)
        elif fault == 'double_time':
            duration = cx.binary('sub', cx.fields['end'], cx.fields['start'])
            cx.issue('mul', impulses, impulses, device._mask3(cx, duration))
        else:
            cx.issue('fill', moments, moments, 0.)

    monkeypatch.setattr(device, '_block', broken)
    args = np.zeros((4, 2, 3), np.float32), np.zeros((4, 2), bool), 1, 2, [_source('cloth', 4, 1)]
    expected = numpy_ref.run(*args)
    with _testing.simulator_only():
        actual = device.run(*args)
    scales = _scales(*args, expected)
    with pytest.raises(AssertionError, match='angular_impulse' if fault == 'missing_moment' else 'body_impulse'):
        _kernel_check(actual, expected, scales)
