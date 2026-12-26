from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.slots.uncapped_contact_slots import slot_of_candidate
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from tests.contact.slots.test_uncapped_contact_friction_owner import expected_slots, friction_inputs
from tests.contact.slots.test_uncapped_pair_margin_exchange import batch as batch
from tests.support.compiled import namespace


def _wrapper(layout, params, group, queries):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.slots import fixed_slot_margin as _fixed_slot_margin

    cx = _conv.Context(group)
    indices, flags = (cx.temp(queries, 1, nl.int32) for _ in range(2))
    result = _fixed_slot_margin.emit(cx, layout, params, indices, flags)
    assert cx.live == 3 * group * queries * 4 and cx.peak <= _conv.CAPACITY
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    target = result.slot

    @nki.jit
    def kernel(slot, valid):
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=tiles[0], src=slot)
        nisa.dma_copy(dst=tiles[1], src=valid)
        _fixed_slot_margin.execute_ops(tiles, ops)
        output = nl.ndarray(shapes[target], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=tiles[target])
        return output

    return kernel


def _run(kernel, args, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    if compiled:
        compile_trn2 = namespace()['compile_trn2']
        neff, result = compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return result
    with _testing.simulator_only():
        return nki.simulate(kernel)(*args)


def _references(batch):
    mjm, layout, sources, numpy_ref = batch
    margins = np.empty_like(numpy_ref.contact_includemargin)
    left, right = (mjm.geom(name).id for name in ('left', 'right'))
    active_slots = []
    for env, source in enumerate(sources):
        active = []
        records = {tuple(record.geom): record for record in source.contact}
        for both in sources[2].contact:
            first, second = both.geom
            record = records.get((first, second), both)
            slot = slot_of_candidate(layout, record.dim, (left, right).index(second))
            margins[env, slot] = record.includemargin
            if (first, second) in records and record.efc_address >= 0:
                active.append(slot)
        active_slots.append(active)
    assert active_slots == [[1], [0], [0, 1]]
    assert np.all(margins[:, 0] != margins[:, 1])
    return margins, active_slots


@pytest.mark.parametrize('batch', [np.float64], indirect=True)
def test_float64_fixed_slots(batch):
    margins, _ = _references(batch)
    testing.assert_fields({'contact_includemargin': batch[3].contact_includemargin},
                          {'contact_includemargin': margins}, 'contact_assemble', dtype=np.float64)


@pytest.mark.simulator
@pytest.mark.parametrize('batch', [np.float32], indirect=True)
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_fixed_slot_reads(batch, nenv, compiled, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    mjm, layout, _, numpy_ref = batch
    margins, active_slots = _references(batch)
    group = (nenv + 127) // 128
    shape = (128 * group, layout.ncon_max)
    indices = np.full(shape, -1, np.int32)
    valid = np.zeros(shape, np.int32)
    expected, reference = (np.zeros(shape, np.float32) for _ in range(2))
    for env in range(nenv):
        scene = env % len(active_slots)
        active = active_slots[scene]
        order = active + [slot for slot in range(layout.ncon_max) if slot not in active]
        indices[env], valid[env] = order, 1
        expected[env] = margins[scene, order]
        reference[env] = numpy_ref.contact_includemargin[scene, order]
    args = tuple(field.reshape(128, group, layout.ncon_max, 1) for field in (indices, valid))
    kernel = _wrapper(layout, make_contact_params(loader.put_model(mjm)), group, layout.ncon_max)
    result = _run(kernel, args, compiled, tmp_path)
    got = {'contact_includemargin': result.reshape(shape)}
    for want in (expected, reference):
        _testing.assert_kernel_fields('contact_assemble', '*', got, {'contact_includemargin': want})


@pytest.mark.simulator
@pytest.mark.parametrize('batch', [np.float32], indirect=True)
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_middle_hole_after_preceding_group(batch, compiled, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    mjm, _, sources = friction_inputs(np.float32)
    left, right = batch[0].pair_margin
    mjm.pair_margin[:] = [left, right, left, right]
    model = loader.put_model(mjm)
    slots = expected_slots(mjm, model)
    shape = (128, 1, 2, 1)
    indices = np.full(shape, -1, np.int32)
    valid = np.zeros(shape, np.int32)
    margins = np.zeros(shape, np.float32)
    for env, source in enumerate(sources):
        mujoco.mj_forward(mjm, source)
        records = [record for record in source.contact if record.dim == 3 and record.efc_address >= 0]
        indices[env, 0, :, 0] = [slots[tuple(record.geom)][1] for record in records]
        margins[env, 0, :, 0] = [record.includemargin for record in records]
        valid[env] = 1
    np.testing.assert_array_equal(indices[:2, 0, :, 0], [[2, 3], [1, 3]])
    assert margins[1, 0, 0, 0] != margins[1, 0, 1, 0]
    kernel = _wrapper(make_contact_layout(model), make_contact_params(model), 1, 2)
    result = _run(kernel, (indices, valid), compiled, tmp_path)
    _testing.assert_kernel_fields('contact_assemble', '*', {'contact_includemargin': result},
                                  {'contact_includemargin': margins})
