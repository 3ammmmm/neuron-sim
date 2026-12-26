from pathlib import Path

import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support import compiled as compiled_support
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from tests.contact.core.test_contact_slot_solref import build_solref_witness

SEGMENT = 'narrowphase_plane_sphere'


def _probe(model, group, queries):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.slots import fixed_slot_solref as _fixed_slot_solref

    cx = _conv.Context(group)
    slot, valid = (cx.temp(queries, 1, nl.int32) for _ in range(2))
    result = _fixed_slot_solref.emit(cx, make_contact_layout(model), make_contact_params(model), slot, valid)
    assert cx.live == 4 * group * queries * 4
    assert cx.peak <= _conv.CAPACITY and cx.instructions['DMA'] == 0
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    target = result.slot

    @nki.jit
    def kernel(indices, mask):
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=tiles[0], src=indices)
        nisa.dma_copy(dst=tiles[1], src=mask)
        _fixed_slot_solref.execute_ops(tiles, ops)
        out = nl.ndarray(shapes[target], dtypes[target], buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=tiles[target])
        return out

    return kernel, cx


def test_float64_pairs():
    _, model, _, batch, want = build_solref_witness(np.float64)
    result = contact_assemble.run(model, batch)
    np.testing.assert_array_equal(result.contact_cand, want['contact_cand'])
    active = result.contact_cand >= 0
    testing.assert_fields({'contact_solref': result.contact_solref[active]},
                          {'contact_solref': want['contact_solref'][active]}, SEGMENT, dtype=np.float64)


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_fixed_slots(nenv, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    _, model, _, batch, want = build_solref_witness(np.float32)
    numpy_ref = contact_assemble.run(model, batch)
    owners = want['contact_cand']
    np.testing.assert_array_equal(owners, [[-1, 1, 2], [0, -1, 2]])
    group = (nenv + 127) // 128
    count = owners.shape[1]
    shape = (128 * group, count + 1, 1)
    indices = np.full(shape, -1, np.int32)
    mask = np.zeros(shape, np.int32)
    reference = np.zeros((*shape[:2], 2), np.float32)
    from_reference = np.zeros_like(reference)
    for env in range(nenv):
        scene = (env + env // 128) % len(owners)
        order = np.roll(np.arange(count)[::-1], env % count)
        active = owners[scene, order] >= 0
        indices[env, :count, 0] = order
        mask[env, :count, 0] = active
        reference[env, :count][active] = want['contact_solref'][scene, order[active]]
        from_reference[env, :count][active] = numpy_ref.contact_solref[scene, order[active]]
    args = tuple(field.reshape(128, group, count + 1, 1) for field in (indices, mask))
    kernel, _ = _probe(model, group, count + 1)
    if compiled:
        compile_trn2 = compiled_support.namespace()['compile_trn2']
        neff, result = compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            result = nki.simulate(kernel)(*args)
    got = {'contact_solref': result.reshape(reference.shape)}
    for expected in (reference, from_reference):
        _testing.assert_kernel_fields(SEGMENT, '*', got, {'contact_solref': expected})
