"""Base MPM checkpoint contract and continuation through the MPM step reference.
"""

from dataclasses import replace

import mujoco
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import loader
from neuron_sim.mpm.core import mpm_base_restart as restart
from neuron_sim.mpm.core import mpm_step_state as step
from tests.mpm.core.test_mpm_step_entry import ORIGIN, _reference, _scene


def _fields(plan, data):
    return {name: getattr(data, name) for name in plan.shapes}


def _permute(plan, fields, slots):
    result = {}
    for name, array in fields.items():
        rows = array[::-1]
        result[name] = rows[:, slots].copy() if plan.axes[name][1:2] == ('particle',) else rows.copy()
    return result


def _dirty(plan, fields):
    for name in plan.history:
        fields[name][fields['particle_valid']] = -13
    for name in step.CLEAR:
        fields[name].fill(1)
    fields['grid_position'].fill(-1)
    fields['external_force'].fill(15)


@pytest.mark.simulator
def test_binding_and_isolation():
    from neuron_sim.mpm.core.mpm_step_entry import kernel as entry

    _, plan, data = _scene(7)
    fields = _fields(plan, data)
    saved = restart.project(plan, fields, plan.axes, env_ids=[106, 100])
    assert tuple(saved.fields) == entry.BINDING.reads
    assert set(restart.CLEAR) == set(entry.BINDING.writes) - set(entry.BINDING.reads)
    assert saved.fields['env_id'].shape == (2,)
    assert saved.fields['env_id'][0].shape == ()
    for name, array in saved.fields.items():
        assert_array_equal(array, fields[name][[6, 0]], strict=True)
        assert not np.shares_memory(array, fields[name])
        assert not array.flags.writeable
    fields['plastic_ratio'].fill(22)
    result = restart.restore(plan, fields, plan.axes, saved)
    for name, array in result.items():
        assert not np.shares_memory(array, fields[name])
    result['plastic_ratio'][0, 0] = -5
    assert saved.fields['plastic_ratio'][1, 0] == .75
    assert fields['plastic_ratio'][0, 0] == 22


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_sparse_reordered_continuation(nenv):
    from neuron_sim.mpm.core.mpm_step_entry import kernel as entry

    model, plan, data = _scene(nenv)
    data.bulk_modulus[:] = [8, 4, 0]
    data.viscosity[:] = [.25, .5, 0]
    data.plastic_ratio[:, 1] += np.arange(nenv) / 256
    first = _reference(model, plan, data)
    source = _permute(plan, _fields(plan, first), [0, 2, 1])
    saved = restart.project(plan, source, plan.axes)
    target = _permute(plan, source, [2, 1, 0])
    _dirty(plan, target)
    result = restart.restore(plan, target, plan.axes, saved)
    restart.validate_restored(plan, result, plan.axes, saved)
    expected = _permute(plan, source, [2, 1, 0])
    for name in entry.BINDING.reads:
        assert_array_equal(result[name], expected[name], strict=True, err_msg=name)
    for name in step.CLEAR:
        assert not result[name].any(), name
    resumed = data.replace(**result)
    continuous = first
    for _ in range(2):
        resumed = _reference(model, plan, resumed)
        continuous = _reference(model, plan, continuous)
        for name in entry.BINDING.writes:
            reference = getattr(continuous, name)
            if plan.axes[name][1] == 'particle':
                reference = reference[:, [1, 2, 0]]
            assert_array_equal(getattr(resumed, name), reference, strict=True, err_msg=name)


@pytest.mark.simulator
@pytest.mark.parametrize('selection', [[], [228], [100, 227, 228]])
def test_local_restore(selection):
    from neuron_sim.mpm.core.mpm_step_entry import kernel as entry

    model, plan, data = _scene(129)
    fields = _fields(plan, data)
    saved = restart.project(plan, fields, plan.axes)
    target = _permute(plan, fields, [1, 2, 0])
    expected = {name: array.copy() for name, array in target.items()}
    _dirty(plan, target)
    before = {name: array.copy() for name, array in target.items()}
    restored = restart.restore(plan, target, plan.axes, saved, env_ids=selection)
    restart.validate_restored(plan, restored, plan.axes, saved, env_ids=selection)
    mask = np.isin(target['env_id'], selection)
    for name, array in restored.items():
        assert_array_equal(target[name], before[name])
        assert_array_equal(array[~mask], before[name][~mask])
        if name in entry.BINDING.reads:
            assert_array_equal(array[mask], expected[name][mask])
        else:
            assert not array[mask].any()
    if selection:
        resumed = _reference(model, plan, data.replace(**restored))
        continuous = _reference(model, plan, data.replace(**expected))
        for name in entry.BINDING.writes:
            assert_array_equal(getattr(resumed, name)[mask], getattr(continuous, name)[mask], strict=True)


def test_full_capacity_and_empty_projection():
    _, plan, data = _scene(1)
    data.particle_id[0, 2] = 0
    data.particle_valid.fill(True)
    fields = _fields(plan, data)
    empty = restart.project(plan, fields, plan.axes, env_ids=[])
    assert empty.fields['env_id'].shape == (0,)
    saved = restart.project(plan, fields, plan.axes)
    target = _permute(plan, fields, [2, 0, 1])
    _dirty(plan, target)
    unchanged = restart.restore(plan, target, plan.axes, empty)
    for name in plan.shapes:
        assert_array_equal(unchanged[name], target[name])
    restored = restart.restore(plan, target, plan.axes, saved)
    for name in plan.history:
        assert_array_equal(restored[name], fields[name][:, [2, 0, 1]])


def test_outside_then_reenter():
    model, plan, data = _scene(1)
    data.particle_valid[:] = [False, True, False]
    data.particle_position[0, 1] = [2, .25, .25]
    first = _reference(model, plan, data)
    assert not first.grid_mass.any()
    assert not first.neighbor_valid.any()
    fields = _fields(plan, first)
    saved = restart.project(plan, fields, plan.axes)
    _dirty(plan, fields)
    result = restart.restore(plan, fields, plan.axes, saved)
    assert_array_equal(result['particle_position'][0, 1], [2, .25, .25])
    offset = np.array([2, 0, 0], 'f')
    result['grid_position'] += offset
    entered = _reference(model, plan, data.replace(**result), origin=ORIGIN + offset)
    assert entered.neighbor_valid[0, 1].all()
    assert entered.grid_mass.sum() == .75
    assert_array_equal(entered.grid_momentum.sum(axis=1), [[.5625, .09375, -.09375]])


def test_empty_active_set():
    model, plan, data = _scene(1)
    data.particle_valid.fill(False)
    data.particle_id.fill(-1)
    data.particle_mass.fill(np.nan)
    fields = _fields(plan, data)
    saved = restart.project(plan, fields, plan.axes)
    _dirty(plan, fields)
    fields['affine'].fill(41)
    result = restart.restore(plan, fields, plan.axes, saved)
    assert (result['affine'] == 41).all()
    assert not _reference(model, plan, data.replace(**result)).grid_mass.any()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_zero_capacity_with_boundary(dtype):
    xml = '''<mujoco><custom><numeric name="mpm_nparticle" data="0"/>
             <numeric name="mpm_nneighbor" data="8"/><numeric name="mpm_grid_shape" data="2 3 4"/>
             <numeric name="mpm_nplane" data="2"/></custom></mujoco>'''
    plan = step.build(loader.put_model(mujoco.MjModel.from_xml_string(xml)), 1, dtype)
    fields = {name: np.full(shape, 1, plan.dtypes[name]) for name, shape in plan.shapes.items()}
    saved = restart.project(plan, fields, plan.axes)
    for name in plan.read_only:
        if name != 'env_id':
            fields[name].fill(0)
    result = restart.restore(plan, fields, plan.axes, saved)
    for name in plan.read_only:
        assert (result[name] == 1).all(), name
    assert not result['reaction'].any()


@pytest.mark.parametrize('name', ['particle_mass', 'reference_volume', 'lame_lambda', 'shear_modulus',
                                  'bulk_modulus', 'viscosity'])
def test_material_identity(name):
    _, plan, data = _scene(7)
    fields = _fields(plan, data)
    saved = restart.project(plan, fields, plan.axes)
    target = _permute(plan, fields, [1, 2, 0])
    target[name][-1, 2] += 1
    target['grid_mass'].fill(9)
    with pytest.raises(ValueError, match=name):
        restart.restore(plan, target, plan.axes, saved)
    assert (target['grid_mass'] == 9).all()


@pytest.mark.parametrize('name', ['grid_mass', 'grid_momentum', 'grid_force', 'grid_velocity', 'free_velocity',
                                  'impulse', 'weight_gradient', 'neighbor_valid', 'pressure', 'affine',
                                  'grid_position', 'plastic_ratio'])
def test_detect_pollution(name):
    _, plan, data = _scene(1)
    fields = _fields(plan, data)
    saved = restart.project(plan, fields, plan.axes)
    restored = restart.restore(plan, fields, plan.axes, saved)
    restored[name].flat[0] = 7
    with pytest.raises(ValueError, match=name):
        restart.validate_restored(plan, restored, plan.axes, saved)


@pytest.mark.parametrize('error', ['axes', 'scalar', 'dtype', 'duplicate', 'env', 'missing', 'fiber'])
def test_reject_layout(error):
    _, plan, data = _scene(7, fiber=error == 'fiber')
    fields = _fields(plan, data)
    axes = dict(plan.axes)
    if error == 'axes':
        axes['affine'] = ('env', 'particle', 'column', 'row')
    elif error == 'scalar':
        fields['env_id'] = np.array(100, np.int32)
    elif error == 'dtype':
        fields['particle_id'] = data.particle_id.astype(np.int64)
    elif error == 'duplicate':
        data.particle_id[0, 1] = 40
    elif error == 'env':
        data.env_id[-1] = 100
    elif error == 'missing':
        del fields['affine']
    with pytest.raises((ValueError, TypeError)):
        restart.project(plan, fields, axes)


@pytest.mark.parametrize('nneighbor', [27, 216])
def test_wide_stencil(nneighbor):
    # The checkpoint holds no neighbor-axis field, so the 27- and 216-wide transfers have it too.
    xml = f'''<mujoco><custom><numeric name="mpm_nparticle" data="3"/>
             <numeric name="mpm_nneighbor" data="{nneighbor}"/><numeric name="mpm_grid_shape" data="6 6 6"/>
             </custom></mujoco>'''
    plan = step.build(loader.put_model(mujoco.MjModel.from_xml_string(xml)), 2, np.float32)
    assert plan.dimensions.nneighbor == nneighbor
    fields = {name: np.zeros(shape, plan.dtypes[name]) for name, shape in plan.shapes.items()}
    fields['env_id'][:] = (4, 9)
    fields['particle_id'][:] = np.arange(3)
    fields['particle_valid'][:] = True
    for name in plan.history:
        fields[name][:] = .5
    saved = restart.project(plan, fields, plan.axes)
    moved = {name: array.copy() for name, array in fields.items()}
    for name in plan.history:
        moved[name][:] = 2
    for name in step.CLEAR:
        moved[name].fill(1)
    moved['node_index'].fill(0)
    result = restart.restore(plan, moved, plan.axes, saved)
    for name in plan.history:
        assert_array_equal(result[name], fields[name], err_msg=name)
    for name in step.CLEAR:
        assert not result[name].any(), name
    restart.validate_restored(plan, result, plan.axes, saved)


@pytest.mark.parametrize('error', ['grid', 'particle', 'active', 'extra', 'unknown', 'repeated'])
def test_incompatible_restore(error):
    _, plan, data = _scene(1)
    fields = _fields(plan, data)
    saved = restart.project(plan, fields, plan.axes)
    selection = None
    if error == 'grid':
        saved = replace(saved, dimensions=replace(saved.dimensions, grid_shape=(2, 3, 2)))
    elif error == 'particle':
        data.particle_id[0, 1] = 77
    elif error == 'active':
        data.particle_valid[0, 1] = False
    elif error == 'extra':
        saved = replace(saved, fields=dict(saved.fields, grid_mass=data.grid_mass))
    else:
        selection = [777] if error == 'unknown' else [100, 100]
    with pytest.raises(ValueError):
        restart.restore(plan, fields, plan.axes, saved, env_ids=selection)


def test_rebucketed_binding_has_the_base_checkpoint():
    # The binding of a wide step that keeps its bucket order reads the base fields and only writes more, so its
    # frame has the base checkpoint; the fiber binding is still refused.
    xml = '''<mujoco><custom><numeric name="mpm_nparticle" data="3"/>
             <numeric name="mpm_nneighbor" data="8"/><numeric name="mpm_grid_shape" data="3 2 2"/>
             </custom></mujoco>'''
    base = step.build(loader.put_model(mujoco.MjModel.from_xml_string(xml)), 2, np.float32)
    plan = replace(base, binding=step.REBUCKETED)
    assert plan.binding.reads == step.BINDING.reads and plan.binding != step.BINDING
    fields = {name: np.zeros(shape, plan.dtypes[name]) for name, shape in plan.shapes.items()}
    fields['env_id'][:] = (4, 9)
    fields['particle_id'][:] = np.arange(3)
    fields['particle_valid'][:] = True
    for name in plan.history:
        fields[name][:] = .5
    saved = restart.project(plan, fields, plan.axes)
    moved = {name: array.copy() for name, array in fields.items()}
    for name in plan.history:
        moved[name][:] = 2
    result = restart.restore(plan, moved, plan.axes, saved)
    for name in plan.history:
        assert_array_equal(result[name], fields[name], err_msg=name)
    assert_array_equal(result['particle_id'], fields['particle_id'])
    restart.validate_restored(plan, result, plan.axes, saved)
    with pytest.raises(ValueError, match='expected base MPM binding'):
        restart.project(replace(base, binding=step.WITH_FIBERS), fields, plan.axes)
