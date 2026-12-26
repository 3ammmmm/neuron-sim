from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from tests.contact.slots.test_uncapped_contact_friction_owner import expected_slots, friction_inputs
from tests.support.compiled import namespace


def _probe(model, queries, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.slots import fixed_slot_friction as _fixed_slot_friction

    cx = _conv.Context(group)
    slot, valid = (cx.temp(queries, 1, nl.int32) for _ in range(2))
    outputs = _fixed_slot_friction.emit(cx, make_contact_layout(model), make_contact_params(model), slot, valid)
    assert cx.live == 4 * group * queries * (2 + 1 + 1 + 5)
    assert cx.peak <= _conv.CAPACITY and cx.instructions['DMA'] == 0
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    targets = tuple(tile.slot for tile in outputs)

    @nki.jit
    def kernel(indices, mask):
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=tiles[0], src=indices)
        nisa.dma_copy(dst=tiles[1], src=mask)
        _fixed_slot_friction.execute_ops(tiles, ops)
        results = []
        for target in targets:
            out = nl.ndarray(shapes[target], dtypes[target], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[target])
            results.append(out)
        return tuple(results)

    return kernel, cx.peak


def _scene(dtype, tied):
    mjm, model, states = friction_inputs(dtype)
    if tied:
        for state in states:
            contacts = [contact.geom[1] for contact in state.contact if contact.dim == 3]
            for geom in contacts:
                state.qpos[geom - 1] = dtype(mjm.geom_size[geom, 0] - .0625)
            mujoco.mj_forward(mjm, state)
            assert [contact.dist for contact in state.contact if contact.dim == 3] == [-.0625, -.0625]
    return model.cast(dtype), states, expected_slots(mjm, model)


@pytest.mark.parametrize('tied', [False, True])
def test_float64_owners(tied):
    model, states, slots = _scene(np.float64, tied)
    data = loader.make_data(model, len(states), np.float64).replace(
        geom_xpos=np.stack([state.geom_xpos for state in states]),
        geom_xmat=np.stack([state.geom_xmat.reshape(-1, 3, 3) for state in states]))
    result = contact_assemble.run(model, data)
    for env, state in enumerate(states):
        owners = np.full(len(slots), -1, np.int32)
        for contact in state.contact:
            candidate, slot = slots[tuple(sorted(contact.geom))]
            owners[slot] = candidate
            np.testing.assert_array_equal(result.contact_friction[env, slot], contact.friction)
        np.testing.assert_array_equal(result.contact_cand[env], owners)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv,tied', [(1, False), (7, True), (129, False)])
def test_given_slots(nenv, tied, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    model, states, slots = _scene(np.float32, tied)
    group = (nenv + 127) // 128
    queries = len(slots) + 1
    shape = (128 * group, queries, 1)
    indices = np.full(shape, -1, np.int32)
    valid = np.zeros(shape, np.int32)
    owners = np.full(shape, -1, np.int32)
    friction = np.zeros((*shape[:2], 5), np.float64)
    for env in range(nenv):
        state = states[(env + env // 128) % len(states)]
        records = {}
        for contact in state.contact:
            candidate, slot = slots[tuple(sorted(contact.geom))]
            records[slot] = candidate, contact.friction.copy()
        order = np.roll(np.arange(len(slots))[::-1], env % len(slots))
        for query, slot in enumerate(order):
            indices[env, query] = slot
            if slot in records:
                valid[env, query] = 1
                owners[env, query, 0], friction[env, query] = records[slot]
    args = tuple(field.reshape(128, group, queries, 1) for field in (indices, valid))
    kernel, _ = _probe(model, queries, group)
    if compiled:
        compile_trn2 = namespace()['compile_trn2']
        neff, outputs = compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            outputs = nki.simulate(kernel)(*args)
    want = dict(contact_cand=owners, valid=valid, contact_friction=friction.astype(np.float32))
    got = {name: field.reshape(want[name].shape) for name, field in zip(want, outputs, strict=True)}
    _testing.assert_kernel_fields('narrowphase_plane_sphere', '*', got, want)
