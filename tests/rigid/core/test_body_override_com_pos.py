"""Reload effective inertial parameters into a separate C model per row, then the kernel against the reference.

The kernel part replays effective inertia records through the production segment dispatcher.
"""

import copy
from dataclasses import replace
from functools import cache
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.io.randomization.randomize_step.reference import randomize_step
from neuron_sim.rigid.core.body_override_com_pos import reference as segment
from neuron_sim.rigid.core.body_override_com_pos import reference as numpy_ref
from neuron_sim.rigid.core.body_override_com_pos.static import BINDING, OVERRIDES
from neuron_sim.rigid.core.com_pos import reference as com_pos
from neuron_sim.runtime import launcher, layout, loader
from tests.io.randomization.test_randomize_step import _compiled
from tests.support import fixtures as testing
from tests.support.mujoco_reference import kernel_compare

TREE = """
<mujoco><compiler fusestatic="false"/><worldbody>
  <body pos="0 0 1" euler="15 25 30"><freejoint/>
    <inertial mass="3" pos=".2 -.1 .3" euler="25 30 45" diaginertia=".3 .4 .5"/>
    <body pos=".6 .3 -.1"><joint axis="1 2 3" pos=".2 .1 .3"/>
      <inertial mass="2" pos="0 0 0" diaginertia=".2 .3 .4"/>
      <body pos=".2 .5 .1"/>
    </body>
    <body pos="-.3 .4 .2"><joint type="ball"/>
      <inertial mass="1" pos=".3 .2 .1" diaginertia=".12 .15 .17"/>
    </body>
  </body>
  <body pos="2 1 0"><joint type="slide" axis="1 0 1"/>
    <geom type="box" size=".2 .3 .4" mass="2"/>
  </body>
</worldbody></mujoco>
"""


def _batch(dtype, size, xml=TREE):
    base = mujoco.MjModel.from_xml_string(xml)
    model = loader.put_model(base).cast(dtype)
    rng = np.random.default_rng(915)
    sources = [mujoco.MjData(base) for _ in range(size)]
    for source in sources:
        mujoco.mj_integratePos(base, source.qpos, rng.normal(size=base.nv), .4)
        mujoco.mj_kinematics(base, source)
    return base, model, loader.put_data(base, sources, model, dtype=dtype)


def _draw(base, dtype, ids, selected, current=None, apply=None, draw=randomize_step):
    rotation = np.empty((base.nbody, 3, 3))
    for matrix, quat in zip(rotation, base.body_iquat, strict=True):
        mujoco.mju_quat2Mat(matrix.ravel(), quat)
    central = (rotation * base.body_inertia[:, None, :]) @ rotation.swapaxes(-1, -2)
    inertia = dict(body_mass=base.body_mass.astype(dtype), body_ipos=base.body_ipos.astype(dtype),
                   body_inertia=central.astype(dtype), reference=np.ones((base.nbody, 3), dtype))
    material = dict(group=np.zeros(base.ngeom, np.int32), geom_friction=base.geom_friction.astype(dtype),
                    geom_solref=base.geom_solref.astype(dtype), geom_solimp=base.geom_solimp.astype(dtype))
    ranges = dict(material_offset=np.zeros((1, 10, 2), dtype),
                  mass_scale=np.tile(np.array([.5, 2], dtype), (base.nbody, 1)),
                  shape_scale=np.tile(np.array([.7, 1.3], dtype), (base.nbody, 3, 1)),
                  com_offset=np.tile(np.array([-.4, .4], dtype), (base.nbody, 3, 1)))
    counts = np.zeros(len(ids), np.uint64) if current is None else current['counts']
    return draw(material=material, inertia=inertia, ranges=ranges, seed=915, channel=3,
                env_ids=ids, episodes=ids % 3, counts=counts, selected=selected, apply=apply, current=current)


def _reference(base, qpos, record, row):
    model = copy.copy(base)
    if record is not None:
        model.body_mass[:] = record['body_mass'][row]
        model.body_ipos[:] = record['body_ipos'][row]
        model.body_sameframe[1:] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
        moments, axes = np.linalg.eigh(record['body_inertia'][row].astype(np.float64))
        model.body_inertia[:] = moments
        axes[np.linalg.det(axes) < 0, :, 0] *= -1
        for quat, matrix in zip(model.body_iquat, axes, strict=True):
            mujoco.mju_mat2Quat(quat, matrix.ravel())
    source = mujoco.MjData(model)
    mujoco.mj_setConst(model, source)
    source.qpos[:] = qpos
    mujoco.mj_kinematics(model, source)
    mujoco.mj_comPos(model, source)
    return source


# The tolerance table segment of each output: xipos is a kinematics field.
SEGMENTS = {'xipos': 'kinematics'}


def _check(base, model, data, record):
    before = {name: getattr(model, name).copy() for name in (*OVERRIDES, 'body_iquat', 'body_subtreemass')}
    # Without records the pass is com_pos, which leaves the kinematics xipos as it is.
    filled = tuple(name for name in BINDING.writes if record is not None or name != 'xipos')
    for name in filled:
        getattr(data, name).fill(np.nan)
    if record is not None:
        for name in OVERRIDES:
            record[name].flags.writeable = False
        data.xipos.fill(np.nan)
        data.ximat.fill(np.nan)
    result = segment.run(model, data, record)
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(model, name), value)
    expected = [_reference(base, qpos, record, row) for row, qpos in enumerate(data.qpos)]
    for name in BINDING.writes:
        if name in filled:
            assert np.isnan(getattr(data, name)).all()
        actual = getattr(result, name)
        assert actual.shape == getattr(data, name).shape and actual.dtype == data.dtype
        if expected:
            reference = np.stack([getattr(source, name) for source in expected])
            testing.assert_fields({name: actual}, {name: reference}, SEGMENTS.get(name, 'com_pos'),
                                  dtype=data.dtype)
    np.testing.assert_array_equal(result.cinert[:, 0], 0)
    return result


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_reference_disabled(dtype):
    base, model, data = _batch(dtype, 7)
    assert segment.BINDING is BINDING and BINDING.writes == (*com_pos.BINDING.writes, 'xipos')
    assert BINDING.reads == (*com_pos.BINDING.reads, 'body_mass', 'body_ipos', 'body_inertia')
    original = com_pos.run(model, data)
    result = _check(base, model, data, None)
    for name in BINDING.writes:
        np.testing.assert_array_equal(getattr(result, name), getattr(original, name))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('size', [0, 1, 7, 129])
def test_current_frame(dtype, size):
    base, model, data = _batch(dtype, size)
    ids = np.arange(size, dtype=np.uint32)
    record = _draw(base, dtype, ids, ids % 3 != 1)
    _check(base, model, data, record)


@pytest.mark.simulator
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_reorder_and_continue(dtype):
    from neuron_sim.io.randomization.randomize_step.kernel import randomize_step as simulate

    draw = simulate if dtype == np.float32 else randomize_step
    base, model, data = _batch(dtype, 7)
    ids = np.arange(7, dtype=np.uint32)
    first = _draw(base, dtype, ids, ids % 2 == 0, draw=draw)
    np.testing.assert_array_equal(first['applied'], ids % 2 == 0)
    _check(base, model, data, first)
    order = [6, 3, 2, 5, 0, 1, 4]
    previous = {name: value[order] for name, value in first.items()}
    ids = ids[order]
    apply = (ids != 2) & (ids != 4)
    second = _draw(base, dtype, ids, ids != 2, previous, apply, draw=draw)
    np.testing.assert_array_equal(second['applied'], apply)
    for name in OVERRIDES:
        np.testing.assert_array_equal(second[name][~second['applied']], previous[name][~second['applied']])
    reordered = data.replace(**{name: getattr(data, name)[order] for name in ('qpos', *com_pos.BINDING.reads)})
    _check(base, model, reordered, second)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_record_centre_of_mass_is_published(dtype):
    """xipos becomes xpos + xmat @ body_ipos of each environment's record; ximat is left as it is."""
    base, model, data = _batch(dtype, 5)
    ids = np.arange(5, dtype=np.uint32)
    record = _draw(base, dtype, ids, np.ones(5, bool))
    ximat = data.ximat.copy()
    result = segment.run(model, data, record)
    xmat = data.xmat.reshape(data.nenv, model.nbody, 3, 3)
    expected = data.xpos + np.einsum('ebij,ebj->ebi', xmat, record['body_ipos'])
    tolerance = 1e-12 if dtype == np.float64 else 1e-5
    np.testing.assert_allclose(result.xipos, expected, rtol=tolerance, atol=tolerance)
    np.testing.assert_array_equal(result.ximat, ximat)
    assert np.any(np.abs(result.xipos - data.xipos) > 10 * tolerance)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('field', OVERRIDES)
def test_independent_bodies(dtype, field):
    base, model, data = _batch(dtype, 3)
    ids = np.arange(3, dtype=np.uint32)
    baseline = _draw(base, dtype, ids, np.zeros(3, bool))
    changed = _draw(base, dtype, ids, np.ones(3, bool))
    bodies = [1, 2, 4]
    baseline[field][ids, bodies] = changed[field][ids, bodies]
    _check(base, model, data, baseline)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_world_only(dtype):
    base, model, data = _batch(dtype, 1, '<mujoco/>')
    _check(base, model, data, _draw(base, dtype, np.array([1], np.uint32), np.array([True])))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('field', OVERRIDES)
def test_reject_shared_or_broadcast_input(dtype, field):
    base, model, data = _batch(dtype, 7)
    ids = np.arange(7, dtype=np.uint32)
    record = _draw(base, dtype, ids, np.ones(7, bool))
    record[field] = record[field][:1]
    with pytest.raises(ValueError, match=field):
        segment.run(model, data, record)


TOLS = kernel_compare.metrics.Tolerances.load().for_model('*')


@cache
def _tree():
    return _batch(np.float32, 129)


def _rows(size):
    base, model, data = _tree()
    return base, model, layout.unpad(data, size)


def _compare(actual, expected, level):
    for name in BINDING.writes:
        value = getattr(actual, name)
        want = expected[name].astype(np.float64)
        floor, tolerance = TOLS.lookup(SEGMENTS.get(name, 'com_pos'), name, level)
        field = kernel_compare.metrics.check_array(name, value, want, floor, tolerance, np.float32)
        assert field.ok, field.line()


@pytest.fixture(scope='module', params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def check(request, tmp_path_factory):
    from neuron_sim.rigid.core.body_override_com_pos import kernel as device
    from neuron_sim.rigid.core.com_pos import kernel as com_pos
    from neuron_sim.runtime import conv as _conv

    launches = {}

    def run(base, model, data, record):
        program = com_pos.build(model) if record is None else device.build(model)
        assert device.BINDING is BINDING
        assert 0 < program.sbuf_peak <= _conv.CAPACITY
        if record is not None:
            data = data.replace(xipos=np.full_like(data.xipos, np.nan), ximat=np.full_like(data.ximat, np.nan))
            for name in OVERRIDES:
                record[name].flags.writeable = False
        expected = numpy_ref.run(model, data, record)
        sources = [_reference(base, qpos, record, row) for row, qpos in enumerate(data.qpos)]
        calls = []
        with pytest.MonkeyPatch.context() as patch:
            if request.param == 'trn2':
                key = program.function
                if key not in launches:
                    physical = program
                    if record is not None:
                        names = tuple(f'arg{index}' for index in range(len(program.shapes)))
                        physical = replace(program, input_names=names)
                    launches[key] = _compiled(physical, tmp_path_factory.mktemp(program.segment))

                def launch(leaf, *args):
                    assert leaf is program
                    calls.append(leaf.segment)
                    return launches[key](*args)

                patch.setattr(_conv.Kernel, 'simulate_batch', launch)
            with kernel_compare.SimWatch(Path(__file__).resolve().parents[3]) as watch:
                actual = device.run_segment(model, data, record)
        assert not watch.reference_hits
        assert launcher.last_run()['segment'] == program.segment
        batches = (data.nenv + 127) // 128
        if request.param == 'nki':
            assert watch.sim_calls == batches
            assert all(item.ok for item in watch.verdict())
        else:
            assert watch.sim_calls == 0 and len(calls) == batches
        _compare(actual, {name: getattr(expected, name) for name in BINDING.writes}, 'kernel')
        _compare(actual, {name: np.stack([getattr(row, name) for row in sources])
                          for name in BINDING.writes}, 'float32')
        np.testing.assert_array_equal(actual.cinert[:, 0], 0)
        return actual

    return run


@pytest.mark.simulator
def test_kernel_disabled(check):
    base, model, data = _rows(7)
    check(base, model, data, None)


@pytest.mark.simulator
@pytest.mark.parametrize('size', [1, 7, 128, 129])
def test_committed_rows(check, size):
    base, model, data = _rows(size)
    ids = np.arange(size, dtype=np.uint32)
    record = _draw(base, np.float32, ids, ids % 3 != 1)
    result = check(base, model, data, record)
    np.testing.assert_array_equal(result.cinert[:, 1:, 9], record['body_mass'][:, 1:])


@pytest.mark.simulator
@pytest.mark.parametrize('field', OVERRIDES)
def test_change_and_restore(check, field):
    from neuron_sim.rigid.core.body_override_com_pos import kernel as device

    base, model, data = _rows(7)
    ids = np.arange(data.nenv, dtype=np.uint32)
    first = _draw(base, np.float32, ids, ids % 2 == 0)
    second = _draw(base, np.float32, ids, ids % 2 != 0, first)
    program = device.build(model)
    original = check(base, model, data, first)
    changed = check(base, model, data, {**first, field: second[field]})
    restored = check(base, model, data, first)
    assert device.build(model) is program
    assert np.any(original.cinert[1::2] != changed.cinert[1::2])
    for name in BINDING.writes:
        before = getattr(original, name)
        np.testing.assert_array_equal(before[::2], getattr(changed, name)[::2])
        np.testing.assert_array_equal(before, getattr(restored, name))


@pytest.mark.simulator
def test_swap_across_tail(check):
    base, model, data = _rows(129)
    ids = np.arange(data.nenv, dtype=np.uint32)
    record = _draw(base, np.float32, ids, ids % 2 == 0)
    original = check(base, model, data, record)
    ids[[0, 128]] = ids[[128, 0]]
    swapped = check(base, model, data, {name: record[name][ids] for name in OVERRIDES})
    np.testing.assert_array_equal(swapped.cinert[:, :, 9], original.cinert[ids, :, 9])
    assert np.any(swapped.cinert[128] != original.cinert[128])


@pytest.mark.simulator
def test_retained_parameters_new_pose(check):
    from neuron_sim.rigid.core.com_pos import kernel as com_pos

    base, model, data = _rows(7)
    ids = np.arange(data.nenv, dtype=np.uint32)
    first = _draw(base, np.float32, ids, ids % 2 == 0)
    next_record = _draw(base, np.float32, ids, ids % 2 != 0, first)
    previous = check(base, model, data, first)
    posed = data.replace(**{name: np.roll(getattr(data, name), 1, axis=0)
                            for name in ('qpos', *com_pos.BINDING.reads)})
    current = check(base, model, posed, next_record)
    np.testing.assert_array_equal(previous.cinert[::2, :, 9], current.cinert[::2, :, 9])
    assert np.any(previous.subtree_com[::2] != current.subtree_com[::2])


@pytest.mark.simulator
@pytest.mark.parametrize('xml', ['<mujoco/>', TREE.replace('<body pos=".2 .5 .1"/>',
                                                         '<body pos=".2 .5 .1"><body pos=".4 0 0"/></body>')])
def test_massless(check, xml):
    base, model, data = _batch(np.float32, 1, xml)
    check(base, model, data, _draw(base, np.float32, np.array([0], np.uint32), np.ones(1, bool)))


@pytest.mark.simulator
@pytest.mark.parametrize('field', OVERRIDES)
def test_no_broadcast(check, field):
    from neuron_sim.rigid.core.body_override_com_pos import kernel as device

    base, model, data = _rows(3)
    record = _draw(base, np.float32, np.arange(3, dtype=np.uint32), np.ones(3, bool))
    check(base, model, data, record)
    with pytest.raises(ValueError, match=field):
        device.run_segment(model, data, {**record, field: record[field][:1]})
