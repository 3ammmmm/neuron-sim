from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout, loader
from neuron_sim.runtime.launcher import bind_batch
from neuron_sim.solver.noslip.noslip_restore import restore_noslip
from neuron_sim.runtime.step_extension import StepExtension, with_extensions
from neuron_sim.solver.noslip.noslip_step.static import BINDING
from neuron_sim.solver.noslip.noslip_step import reference as noslip_step
from neuron_sim.types import Binding
from tests.support import fixtures as testing
from tests.support.mujoco_reference import mjref

pytestmark = pytest.mark.parametrize('dtype', [np.float32, np.float64])


def _models(dtype, cone='elliptic', cap=2):
    bodies = ''.join(f'''<body pos="{offset} 0 .099"><freejoint/>
        <geom type="sphere" mass="1" size=".1" contype="2" conaffinity="1"/></body>'''
                     for offset in (-.5, .5))
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>
        <option cone="{cone}" jacobian="dense"><flag island="disable"/></option>
        <custom><numeric name="max_contact_points" data="{cap}"/></custom>
        <worldbody><geom type="plane" size="2 2 .1"/>{bodies}</worldbody></mujoco>''')
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    return mjm, replace(loader.put_model(mjm), dtype=dtype)


def _frame(mjm, model, rows, iterations=0, dtype=None):
    sources = []
    for speed, left, right in rows:
        source = mujoco.MjData(mjm)
        source.qvel[::6] = speed, -speed
        source.qpos[[2, 9]] = left, right
        if model.dtype == np.float32:
            mjref.round_data_f32(source)
        sources.append(source)
    mjm.opt.noslip_iterations = iterations
    solved = testing.staged(mjm, sources, 'mj_forward')
    mjm.opt.noslip_iterations = 0
    return loader.put_data(mjm, solved, model, dtype or model.dtype)


@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
def test_reversal_uses_fresh_solve(dtype, cone):
    mjm, model = _models(dtype, cone)
    saved = _frame(mjm, model, [(.035, .099, .099)] * 3, 3)
    rows = [(-.035, .099, .099), (0, .3, .3), (.015, .099, .3)]
    current = _frame(mjm, model, rows)
    expected = _frame(mjm, model, rows, 3, np.float64)
    before = {name: getattr(current, name).copy() for name in BINDING.reads}
    saved = saved.replace(**{name: np.full_like(getattr(saved, name), 77) for name in BINDING.writes})
    restored = restore_noslip(model, saved, current, [True] * 3)
    assert set(restored.discarded) == {'efc_force', 'solver_niter', 'qacc', 'qfrc_constraint'}
    np.testing.assert_array_equal(restored.source_slot, [[0, 1], [-1, -1], [0, -1]])
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(restored.data, name), value)
    np.testing.assert_array_equal(restored.data.qacc_warmstart, current.qacc_warmstart)
    enabled = replace(model, opt=replace(model.opt, noslip_iterations=3))
    actual = noslip_step.run(enabled, restored.data)
    names = ('efc_force', 'qfrc_constraint', 'qacc')
    testing.assert_fields({name: getattr(actual, name) for name in names},
                          {name: getattr(expected, name) for name in names}, 'solve_newton@validation', dtype=dtype)
    assert actual.qfrc_constraint[0, 0] > 0
    assert np.any(actual.efc_force != current.efc_force)
    if dtype == np.float32:
        for name in names:
            reference = getattr(expected, name)
            error = abs(getattr(actual, name) - reference)
            assert np.all(error <= 16 * np.finfo(dtype).eps * 3 * (1 + abs(reference)))


def _declare(model, width):
    tag = layout.FieldSpec('tag', (width, 2), 'int', 'advance', 'tag', zero=-7)
    return with_extensions(model, StepExtension(Binding('record_tag', (), ('tag',)), 'advance', state=(tag,)))


@pytest.mark.parametrize('count', [1, 7, 129])
def test_reorder_partial_and_isolated(dtype, count):
    mjm, model = _models(dtype)
    current = _frame(mjm, model, [(0, .099, .099)] * count)
    model = _declare(model, 2)
    tags = np.arange(count * 4, dtype=np.int32).reshape(count, 2, 2)
    live = np.full_like(tags, 999)
    current = bind_batch(model, current, tag=live)
    fields = ('contact_geom', 'contact_cand', 'contact_pos', 'contact_frame')
    saved = current.replace(tag=tags, **{name: getattr(current, name)[:, ::-1] for name in fields})
    mask = np.arange(count) % 3 != 1
    restored = restore_noslip(model, saved, current, mask, contact_state=('tag',))
    expected = live.copy()
    expected[mask] = tags[mask, ::-1]
    np.testing.assert_array_equal(restored.data.tag, expected)
    np.testing.assert_array_equal(restored.source_slot, np.where(mask[:, None], [1, 0], [-2, -2]))
    restored.data.tag[:] = 0
    np.testing.assert_array_equal(current.tag, live)
    np.testing.assert_array_equal(saved.tag, np.arange(count * 4).reshape(count, 2, 2))


def test_same_slot_replaced_lost_and_tied(dtype):
    mjm, model = _models(dtype, cap=1)
    saved = _frame(mjm, model, [(0, .099, .3)] * 4)
    current = _frame(mjm, model, [(0, .3, .099), (0, .3, .3), (0, .099, .0990000001), (0, .099, .3)])
    assert current.contact_geom[0, 0, 1] == 2
    assert current.contact_geom[2, 0, 1] in ((1, 2) if dtype == np.float32 else (1,))
    model = _declare(model, 1)
    saved = bind_batch(model, saved, tag=np.arange(8, dtype=np.int32).reshape(4, 1, 2))
    current = bind_batch(model, current, tag=np.full((4, 1, 2), 88, np.int32))
    restored = restore_noslip(model, saved, current, [True] * 4, contact_state=('tag',))
    tied = [4, 5] if current.contact_geom[2, 0, 1] == 1 else [-7, -7]
    np.testing.assert_array_equal(restored.data.tag[:, 0], [[-7, -7], [-7, -7], tied, [6, 7]])


@pytest.mark.parametrize('name', ['contact_geom', 'contact_cand', 'contact_dim', 'contact_frame',
                                  'contact_pos', 'efc_active'])
def test_changed_identity_or_incomplete_rows(dtype, name):
    mjm, model = _models(dtype)
    current = _frame(mjm, model, [(0, .099, .099)])
    changed = getattr(current, name).copy()
    changed[0, 0] = False if name == 'efc_active' else -1
    saved = current.replace(**{name: changed})
    np.testing.assert_array_equal(restore_noslip(model, saved, current, [True]).source_slot, [[-1, 1]])


def test_invalid_requests_and_empty_selection(dtype):
    mjm, model = _models(dtype)
    data = _frame(mjm, model, [(0, .099, .099)])
    for mask in ([1], [True, False], True):
        with pytest.raises(ValueError, match='mask'):
            restore_noslip(model, data, data, mask)
    for name in (*BINDING.writes, 'qacc_warmstart', 'unknown'):
        with pytest.raises(ValueError, match='declared'):
            restore_noslip(model, data, data, [True], contact_state=(name,))
    with pytest.raises(ValueError, match='efc_force'):
        restore_noslip(model, data, data.replace(efc_force=data.efc_force[:, :-1]), [True])
    assert restore_noslip(model, data, data, [False]).data is data


def test_extension_owner_and_axis(dtype):
    mjm, model = _models(dtype)
    data = _frame(mjm, model, [(0, .099, .099)])
    owner = _declare(model, 2)
    other = _declare(model, 2)
    with pytest.raises(ValueError, match='another model'):
        restore_noslip(owner, bind_batch(other, data), bind_batch(owner, data), [True], contact_state=('tag',))
    wrong = _declare(model, 3)
    batch = bind_batch(wrong, data)
    with pytest.raises(ValueError, match='contact axis'):
        restore_noslip(wrong, batch, batch, [True], contact_state=('tag',))


def test_empty_contact_layout_with_limit_and_dry_friction(dtype):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
        <joint type="slide" range="-.1 .1" frictionloss=".01"/>
        <geom size=".1" mass="1"/></body></worldbody></mujoco>''')
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = replace(loader.put_model(mjm), dtype=dtype)
    source = mujoco.MjData(mjm)
    source.qpos[0] = dtype(.12)
    mujoco.mj_forward(mjm, source)
    current = loader.put_data(mjm, [source], model, dtype)
    assert current.efc_active.sum() == 2
    saved = current.replace(efc_force=np.full_like(current.efc_force, 31))
    restored = restore_noslip(model, saved, current, [True])
    assert restored.source_slot.shape == (1, 0)
    np.testing.assert_array_equal(restored.data.efc_force, current.efc_force)
