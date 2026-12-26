import copy
from pathlib import Path

import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.contact.slots.uncapped_contact_slots import slot_of_candidate
from tests.support import compiled as compiled_support
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from tests.contact.slots.test_contact_slot_solimp import witness as witness


def _probe(group, queries, count):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.slots import fixed_slot_solimp as _fixed_slot_solimp

    cx = _conv.Context(group)
    slot, valid = (cx.temp(queries, 1, nl.int32) for _ in range(2))
    records = cx.temp(count, 5)
    before = cx.live
    result = _fixed_slot_solimp.emit(cx, slot, valid, records)
    assert cx.live == before + group * queries * 5 * 4
    assert cx.instructions['DMA'] == 0 and cx.peak <= _conv.CAPACITY
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    target = result.slot

    @nki.jit
    def kernel(indices, mask, solimp):
        tiles = [nl.ndarray(shape, dtypes[num], buffer=nl.sbuf) for num, shape in enumerate(shapes)]
        for num, field in enumerate((indices, mask, solimp)):
            nisa.dma_copy(dst=tiles[num], src=field)
        _fixed_slot_solimp.execute_ops(tiles, ops)
        out = nl.ndarray(shapes[target], dtypes[target], buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=tiles[target])
        return out

    return kernel, cx


@pytest.fixture
def scenes(witness):
    dtype, mjm, layout, baseline, contacts = witness
    modified = copy.copy(mjm)
    right = mjm.geom('right').id
    pair, = np.flatnonzero(mjm.pair_geom2 == right)
    modified.pair_solimp[pair, 3] = dtype(.375)
    model = loader.put_model(modified)
    data = loader.make_data(model, len(contacts), dtype).replace(
        geom_xpos=np.stack([state.geom_xpos for state in contacts]).astype(dtype),
        geom_xmat=np.stack([state.geom_xmat.reshape(-1, 3, 3) for state in contacts]).astype(dtype))
    changed = contact_assemble.run(model, data)
    records, indices, expected = [], [], []
    for assembled, states in ((baseline, contacts), (changed, testing.staged(modified, contacts, 'mj_collision'))):
        for env, state in enumerate(states):
            by_geom = {tuple(contact.geom): contact.solimp.copy() for contact in state.contact}
            balls = ('left', 'middle', 'right')
            order = ([1, 2], [2, 0])[env]
            slots = [slot_of_candidate(layout, 3, pos) for pos in order]
            np.testing.assert_array_equal(assembled.contact_cand[env, slots], order)
            assert assembled.contact_cand[env, slot_of_candidate(layout, 3, env)] == -1
            records.append(assembled.contact_solimp[env])
            indices.append([*slots, -1])
            expected.append([*(by_geom[mjm.geom('floor').id, mjm.geom(balls[pos]).id] for pos in order), np.zeros(5)])
    expected = np.array(expected)
    np.testing.assert_array_equal(np.argwhere(expected[:2] != expected[2:]), [[0, 1, 3], [1, 0, 3]])
    return np.stack(records), np.array(indices, np.int32)[..., None], expected


@pytest.mark.parametrize('witness', [np.float64], indirect=True)
def test_float64_against_c(scenes):
    records, indices, expected = scenes
    actual = np.take_along_axis(records, indices[:, :2], axis=1)
    testing.assert_fields({'contact_solimp': actual}, {'contact_solimp': expected[:, :2]}, 'contact_assemble')


@pytest.mark.parametrize('witness', [np.float32], indirect=True)
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_given_slots(scenes, nenv, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    records, indices, expected = scenes
    group = (nenv + 127) // 128
    lanes = np.zeros(128 * group, np.int32)
    env = np.arange(nenv)
    lanes[:nenv] = (env + env // 128) % len(records)
    args = tuple(field[lanes].reshape(128, group, *field.shape[1:])
                 for field in (indices, (indices >= 0).astype(np.int32), records))
    kernel, _ = _probe(group, indices.shape[1], records.shape[1])
    if compiled:
        compile_trn2 = compiled_support.namespace()['compile_trn2']
        neff, output = compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            output = nki.simulate(kernel)(*args)
    got = {'contact_solimp': output.reshape(-1, indices.shape[1], 5)[:nenv]}
    numpy_ref = np.where(indices >= 0, np.take_along_axis(records, indices, axis=1), 0)
    _testing.assert_kernel_fields('narrowphase_plane_sphere', '*', got, {'contact_solimp': numpy_ref[lanes[:nenv]]})
    testing.assert_fields(got, {'contact_solimp': expected[lanes[:nenv]]}, 'contact_assemble', dtype=np.float32)
