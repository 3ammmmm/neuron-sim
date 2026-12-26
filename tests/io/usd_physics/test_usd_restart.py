"""USDA identity and same-model reference archive continuity."""

from dataclasses import replace
from math import isfinite, pi

import numpy as np
import pytest

from neuron_sim.io.usd_physics.usd_dof_limits import usd_dof_limits
from neuron_sim.io.usd_physics.usda_joint_scene import parse_usda_joint_scene
from neuron_sim.sim import Sim
from neuron_sim.io.checkpoint.state_archive import restore_state, save_state
from tests.support.cases import usd_restart_reference as ref

CM, METRES = ref.CENTIMETRES, ref.METRES
DEFAULT = CM.replace('(metersPerUnit = 0.01)', '')
SCENES = pytest.mark.parametrize('text', [CM, METRES], ids=['cm', 'm'])
PRECISIONS = pytest.mark.parametrize('dtype', [np.float32, np.float64])
FIELDS = ('time', 'qpos', 'qvel', 'qfrc_applied', 'qacc_warmstart')


def _read(text, dtype):
    scene = parse_usda_joint_scene(text)
    return scene, usd_dof_limits(scene, dtype=dtype)


def _check_limits(scene, tables, unit, dtype):
    assert scene.meters_per_unit == unit
    assert [joint.path for joint in tables] == [joint.path for joint in scene.joints]
    actual = {}
    for joint, table in zip(scene.joints, tables, strict=True):
        assert tuple(row.axis for row in table.axes) == ref.AXES
        assert table.free_axes == tuple(axis for axis in ref.AXES if (joint.path, axis) not in ref.LIMITS)
        sources = {source.axis: source for source in joint.limits}
        assert len(sources) == len(joint.limits)
        assert set(sources) == set(ref.AXES) - set(table.free_axes)
        for row in table.axes:
            key = table.path, row.axis
            assert key not in actual
            actual[key] = row
            assert row.source == sources.get(row.axis)
    assert actual.keys() == set(ref.KEYS)
    for key, row in actual.items():
        state, low, high = ref.LIMITS.get(key, ref.FREE)
        assert (row.state, row.low_valid, row.high_valid) == (state, isfinite(low), isfinite(high)), key
        np.testing.assert_array_equal(np.array([row.low, row.high]), np.array([low, high], dtype), strict=True,
                                      err_msg=str(key))
        if row.source is not None:
            scale = (unit or 0.01) if row.axis.startswith('trans') else pi / 180
            assert row.source.low == (low / scale if isfinite(low) else None)
            assert row.source.high == (high / scale if isfinite(high) else None)


@PRECISIONS
@pytest.mark.parametrize('text,unit', [(CM, 0.01), (METRES, 1), (DEFAULT, None)], ids=['cm', 'm', 'default'])
def test_scene_identity(text, unit, dtype):
    scene, tables = _read(text, dtype)
    paths = [ref.LEFT, ref.LOOSE, ref.RIGHT]
    assert [joint.path for joint in scene.joints] == (paths[::-1] if unit == 1 else paths)
    assert [item.axis for item in scene.joints[0].limits] == ['rotZ', 'transX']
    assert [item.axis for item in scene.joints[-1].limits] == ['transX', 'rotZ']
    _check_limits(scene, tables, unit, dtype)


def _build(text, dtype, count=3):
    """Test-only projection: one independent scalar body per USD axis in reader order."""
    _, tables = _read(text, dtype)
    bodies = []
    for table in tables:
        for row in table.axes:
            kind = 'slide' if row.axis.startswith('trans') else 'hinge'
            direction = {'X': '1 0 0', 'Y': '0 1 0', 'Z': '0 0 1'}[row.axis[-1]]
            bounds = '' if row.state == 'free' else f'range="{row.low} {row.high}"'
            bodies.append(f'''<body>
                <joint name="{table.path}:{row.axis}" type="{kind}" axis="{direction}" {bounds}/>
                <inertial mass="1" diaginertia="1 1 1" pos="0 0 0"/>
            </body>''')
    xml = f'''<mujoco><compiler angle="radian"/>
        <option timestep="0.0625" gravity="0 0 0"><flag constraint="disable"/></option>
        <worldbody>{''.join(bodies)}</worldbody></mujoco>'''
    return Sim(xml, count, dtype=dtype), tables


def _canonical(sim):
    model = sim._model
    names = model.names.tobytes()
    keys = [tuple(names[start:].split(b'\0', 1)[0].decode().rsplit(':', 1)) for start in model.name_jntadr]
    assert len(keys) == len(set(keys)) == len(ref.KEYS)
    indices = [keys.index(key) for key in ref.KEYS]
    state = sim.read(*FIELDS)
    for field in FIELDS[1:]:
        addresses = model.jnt_qposadr if field == 'qpos' else model.jnt_dofadr
        state[field] = state[field][:, addresses[indices]]
    return state


def _start(text, dtype):
    sim, tables = _build(text, dtype)
    rows = [(table.path, row) for table in tables for row in table.axes]
    tags = np.array([ref.KEYS.index((path, row.axis)) + 1 for path, row in rows])
    env = np.arange(1, 4)[:, None]
    anchors = [row.high if row.high_valid else row.low if row.low_valid else 0 for _, row in rows]
    sim.write(time=(env[:, 0] / 4).astype(dtype),
              qpos=((20 * env + tags + 0.5) / 1024 + np.array(anchors) / 8).astype(dtype),
              qvel=(-(tags + 3 * env) / 128).astype(dtype), qfrc_applied=((tags + env) / 32).astype(dtype))
    sim.step()
    return sim


def _check_state(state, dtype, steps):
    expected = ref.trajectory(steps)
    expected['qacc_warmstart'] = expected['qfrc_applied']
    for field, value in expected.items():
        actual = state[field]
        assert actual.dtype == dtype and actual.shape == value.shape
        if field == 'qpos' and dtype == np.float32:
            error = np.abs(actual - value) / (np.abs(value) + 1)
            assert np.max(error) <= 16 * np.finfo(np.float32).eps
        else:
            np.testing.assert_array_equal(actual, value, err_msg=field)


@PRECISIONS
@SCENES
def test_restart_and_next_step(tmp_path, text, dtype):
    live = _start(text, dtype)
    saved = _canonical(live)
    _check_state(saved, dtype, 1)
    assert all(np.all(value != 0) for value in saved.values())
    archive = tmp_path / 'state'
    save_state(live, archive)
    live.step()
    resumed, _ = _build(text, dtype)
    restore_state(resumed, archive)
    restored = _canonical(resumed)
    _check_state(restored, dtype, 1)
    for field in FIELDS:
        assert restored[field].tobytes() == saved[field].tobytes()
    resumed.step()
    continued = _canonical(resumed)
    _check_state(continued, dtype, 2)
    uninterrupted = _canonical(live)
    for field in FIELDS:
        np.testing.assert_array_equal(continued[field], uninterrupted[field], strict=True)


@PRECISIONS
def test_equivalent_units_distinct_layouts(tmp_path, dtype):
    left = _start(CM, dtype)
    right = _start(METRES, dtype)
    assert not np.array_equal(left.read('qpos')['qpos'], right.read('qpos')['qpos'])
    canonical_right = _canonical(right)
    for field, value in _canonical(left).items():
        np.testing.assert_array_equal(value, canonical_right[field], strict=True)
    archive = tmp_path / 'state'
    save_state(left, archive)
    _reject_unchanged(right, archive)


@PRECISIONS
def test_same_compiled_model_default_units(tmp_path, dtype):
    archive = tmp_path / 'state'
    save_state(_start(CM, dtype), archive)
    target, _ = _build(DEFAULT, dtype)
    restore_state(target, archive)
    _check_state(_canonical(target), dtype, 1)


def _reject_unchanged(target, archive):
    before = target.read(*FIELDS)
    with pytest.raises(ValueError, match='incompatible state archive header'):
        restore_state(target, archive)
    for field, value in target.read(*FIELDS).items():
        np.testing.assert_array_equal(value, before[field], strict=True)


@pytest.mark.parametrize('text,dtype,count', [
    (CM.replace('"Left"', '"West"'), np.float64, 3),
    (CM.replace('high = 75', 'high = 50'), np.float64, 3),
    (CM.replace('0.01', '0.1'), np.float64, 3),
    (CM, np.float32, 3), (CM, np.float64, 2),
], ids=['path-only', 'limit', 'unit', 'precision', 'batch'])
def test_incompatible_archive_is_atomic(tmp_path, text, dtype, count):
    archive = tmp_path / 'state'
    save_state(_start(CM, np.float64), archive)
    target, _ = _build(text, dtype, count)
    target.write(time=np.full(count, 9, dtype=dtype))
    _reject_unchanged(target, archive)


@pytest.mark.parametrize('fault', ['swap-paths', 'swap-axes', 'rescale-velocity', 'reset-time'])
def test_restored_state_witness_rejects_fault(tmp_path, fault):
    archive = tmp_path / 'state'
    save_state(_start(CM, np.float32), archive)
    target, _ = _build(CM, np.float32)
    restore_state(target, archive)
    _check_state(_canonical(target), np.float32, 1)
    state = target.read('qpos', 'qvel', 'time')
    if fault == 'reset-time':
        state['time'][1] = 0
    elif fault == 'rescale-velocity':
        state['qvel'][1, 0] *= 0.01
    else:
        other = (ref.RIGHT, 'transX') if fault == 'swap-paths' else (ref.LEFT, 'rotZ')
        columns = [ref.KEYS.index((ref.LEFT, 'transX')), ref.KEYS.index(other)]
        state['qpos'][1, columns] = state['qpos'][1, columns[::-1]]
    target.write(**state)
    with pytest.raises(AssertionError):
        _check_state(_canonical(target), np.float32, 1)


@pytest.mark.parametrize('old,new,error', [
    ('0.01', '0.01; metersPerUnit = 1', 'duplicate metersPerUnit'),
    ('"PhysicsLimitAPI:rotZ"', '"PhysicsLimitAPI:transX"', 'duplicate PhysicsLimitAPI'),
    ('high = 75', 'high = 75; float limit:transX:physics:high = 50', 'duplicate limit'),
    ('"Loose" {}', '"Loose" {} def PhysicsJoint "Loose" {}', 'duplicate prim'),
])
def test_conflicting_declarations(old, new, error):
    with pytest.raises(ValueError, match=error):
        parse_usda_joint_scene(CM.replace(old, new, 1))


@pytest.mark.parametrize('fault', ['same-leaf', 'length-twice', 'angle-as-length'])
def test_limit_witness_rejects_fault(fault):
    scene, tables = _read(CM, np.float64)
    left, loose, right = tables
    if fault == 'same-leaf':
        left, right = replace(left, axes=right.axes), replace(right, axes=left.axes)
    else:
        axes = list(left.axes)
        index = 0 if fault == 'length-twice' else -1
        axes[index] = replace(axes[index], high=axes[index].high * scene.meters_per_unit)
        left = replace(left, axes=tuple(axes))
    with pytest.raises(AssertionError):
        _check_limits(scene, (left, loose, right), 0.01, np.float64)
