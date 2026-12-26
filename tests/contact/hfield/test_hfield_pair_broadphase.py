"""Mixed-width masks from live poses, checked against world bounds and C contacts.
"""

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.core.broadphase import reference as broadphase
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.runtime import loader
from tests.contact.hfield.test_hfield_mixed_width_broadphase_margin import _bounds, _poses, _scene


@pytest.fixture(params=[False, True], ids=['small-first', 'large-first'])
def scene(request, monkeypatch):
    mjm, model, _, layout, slots = _scene(np.float32, request.param, monkeypatch)
    return mjm, model, layout, slots


def _frame(model, layout, gaps, previous=None):
    xpos, xmat = _poses(model, layout, np.eye(3), np.vstack((gaps, np.zeros(3))))
    if previous is None:
        previous = loader.make_data(model, len(gaps), np.float32)
    return previous.replace(geom_xpos=xpos[:-1], geom_xmat=xmat[:-1])


def _check(scene, data, folder=None):
    from neuron_sim.contact.hfield import hfield_pair_broadphase as kernel
    from tests.support import kernel_contract_checks as _testing
    from tests.support.mujoco_reference import metrics

    mjm, model, layout, _ = scene
    program = kernel.build(model)
    assert program.reads == ('geom_xpos', 'geom_xmat') and program.writes == ('pair_hit',)
    limits = (mjm.pair_margin + mjm.pair_gap)[layout.pair_id].astype(np.float32)
    expected = _bounds(model, layout.pair_geom, data.geom_xpos, data.geom_xmat, limits)
    np.testing.assert_array_equal(broadphase.run(model, data).pair_hit, expected)
    state = mujoco.MjData(mjm)
    mujoco.mj_kinematics(mjm, state)
    contacts = []
    for centers, matrices in zip(data.geom_xpos, data.geom_xmat, strict=True):
        state.geom_xpos[:] = centers
        state.geom_xmat[:] = matrices.reshape(-1, 9)
        mujoco.mj_collision(mjm, state)
        contacts.append(state.contact.geom.copy())
    assert any(len(rows) for rows in contacts)

    def verify(mask):
        np.testing.assert_array_equal(mask, expected)
        kept = np.where(mask[..., None], layout.pair_geom, -1)
        result, = metrics.check_broadphase(mjm, contacts, {'broadphase_geom': kept})
        assert result.ok, result.line()

    with _testing.simulator_only():
        actual = program.simulate(data)
    assert actual.pair_hit.dtype == np.bool_
    verify(actual.pair_hit)
    if folder is not None:
        from tests.support.compiled import compile_trn2

        batches = []
        for index, args in enumerate(program.batches(data)):
            path = folder / str(index)
            path.mkdir(parents=True)
            neff, mask = compile_trn2(program.function, *args, artifacts_dir=str(path), simulate_compiled=True)
            assert neff and mask.dtype == np.int32
            batches.append(mask.reshape(-1, layout.npair))
        verify(np.concatenate(batches)[:data.nenv])
    return actual


@pytest.mark.simulator
@pytest.mark.compiled
def test_first_slot(scene, tmp_path):
    mjm, model, layout, slots = scene
    starts = [block.start for block in slots]
    params = make_contact_params(model)
    limits = params.includemargin + params.gap
    np.testing.assert_array_equal(params.includemargin[starts], mjm.pair_margin[layout.pair_id])
    np.testing.assert_array_equal(params.gap[starts], mjm.pair_gap[layout.pair_id])
    data = _frame(model, layout, [[-.05, .09375, .09375], [4., -.05, 4.], [4., 4., -.05]])
    result = _check(scene, data, tmp_path)
    assert result.pair_hit[0, 1] != result.pair_hit[0, 2]
    uniform = slots[1].start + (len(slots[1]) + len(slots[2])) // 2
    assert uniform != starts[2]
    wrong = uniform if len(slots[1]) > len(slots[2]) else 2
    assert wrong in slots[1]
    bad = _bounds(model, layout.pair_geom, data.geom_xpos, data.geom_xmat, limits[[0, 1, wrong]])
    assert bad[0, 2] != result.pair_hit[0, 2]


@pytest.mark.simulator
def test_inclusive_limit(scene):
    mjm, model, layout, _ = scene
    limits = (mjm.pair_margin + mjm.pair_gap)[layout.pair_id[1:]]
    data = _frame(model, layout, [[-.05, *limits], [-.05, *(limits + 1 / 1024)]])
    np.testing.assert_array_equal(_check(scene, data).pair_hit[:, 1:], [[True, True], [False, False]])


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, pytest.param(129, marks=pytest.mark.compiled)])
def test_swap(scene, nenv, tmp_path):
    _, model, layout, _ = scene
    choose = np.arange(nenv) % 3 != 2
    gaps = np.where(choose[:, None], [-.05, -.05, 4.], [4., 4., -.05])
    first = _check(scene, _frame(model, layout, gaps), tmp_path / 'first' if nenv == 129 else None)
    second = _check(scene, _frame(model, layout, 4. - gaps, first), tmp_path / 'second' if nenv == 129 else None)
    np.testing.assert_array_equal(second.pair_hit, ~first.pair_hit)
    if nenv == 129:
        assert np.all(first.pair_hit[128] != first.pair_hit[0])


@pytest.mark.simulator
@pytest.mark.compiled
def test_last_gap_only(scene, tmp_path):
    mjm, model, layout, slots = scene
    data = _frame(model, layout, [[-.05, .09375, .15625], [4., -.05, -.05], [4., 4., 4.]])
    before = _check(scene, data)
    mjm.pair_gap[layout.pair_id[2]] += .125
    changed = loader.put_model(mjm).cast(np.float32)
    after = _check((mjm, changed, layout, slots), data, tmp_path)
    np.testing.assert_array_equal(np.argwhere(before.pair_hit != after.pair_hit), [[0, 2]])


@pytest.mark.simulator
def test_rotation_only(scene):
    _, model, layout, slots = scene
    data = _frame(model, layout, [[-.05, -.05, -.05]] * 2)
    terrain = layout.pair_geom[np.argmax([len(block) for block in slots]), 0]
    data.geom_xmat[1, terrain] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    mask = _check(scene, data).pair_hit
    assert mask[0].all() and mask[1].sum() == 2


@pytest.mark.simulator
def test_resident_mask(scene):
    import nki.language as nl

    from neuron_sim.contact.hfield import hfield_pair_broadphase as kernel
    from neuron_sim.runtime import conv as _conv

    _, model, layout, _ = scene
    cx = _conv.Context(4)
    cx.fields['broadphase_geom'] = cx.temp(layout.npair, 2, nl.int32)
    cx.fields['geom_xpos'] = cx.temp(model.ngeom, 3)
    cx.fields['geom_xmat'] = cx.temp(model.ngeom, 9)
    cx.fields['pair_hit'] = cx.temp(layout.npair, 1, nl.int32)
    constants = tuple(cx.temp(*array.shape) for array in kernel.coefficients(model))
    fields, live = cx.fields.copy(), cx.live
    kernel.emit(cx, model, constants)
    assert cx.fields == fields and cx.live == live and not cx.instructions['DMA']
    assert any(dst[0] == fields['pair_hit'].slot for _, dst, *_ in cx.ops)
    assert all(dst[0] != fields['broadphase_geom'].slot for _, dst, *_ in cx.ops)
