from pathlib import Path

import numpy as np
import pytest

from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.runtime.test_contact_slot_retirement import build_frames
from tests.support.compiled import namespace


def _probe(group, ncand, nslots, start, candidates, initial=(-1, 0)):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.slots import refresh_fixed_slots

    cx = _conv.Context(group)
    bits = cx.temp(ncand, 1, nl.int32)
    source, valid = (cx.temp(nslots, 1, nl.int32) for _ in range(2))
    count = cx.temp(1, 1, nl.int32)
    resident = cx.live
    refresh_fixed_slots.emit(cx, start, candidates, bits, source, valid, count)
    assert cx.live == resident and cx.peak <= _conv.CAPACITY
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)
    fields = (valid.slot, source.slot, count.slot)

    @nki.jit
    def kernel(first, second):
        tiles = [nl.ndarray(shape, nl.int32, buffer=nl.sbuf) for shape in shapes]
        nisa.memset(dst=tiles[valid.slot], value=initial[1])
        nisa.memset(dst=tiles[source.slot], value=initial[0])
        snapshots = []
        for frame in (first, second):
            nisa.dma_copy(dst=tiles[bits.slot], src=frame)
            _conv.execute_ops(tiles, ops)
            for index in fields:
                out = nl.ndarray(shapes[index], nl.int32, buffer=nl.shared_hbm)
                nisa.dma_copy(dst=out, src=tiles[index])
                snapshots.append(out)
        return tuple(snapshots)

    return kernel


def _run(kernel, args, compiled, directory):
    import nki

    from tests.support import kernel_contract_checks as _testing

    if compiled:
        compile_trn2 = namespace()['compile_trn2']
        neff, outputs = compile_trn2(kernel, *args, artifacts_dir=str(directory), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        return outputs
    with _testing.simulator_only():
        return nki.simulate(kernel)(*args)


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_two_frames(nenv, compiled, dtype, tmp_path, monkeypatch):
    from tests.support.mujoco_reference.kernel_compare import metrics

    mjm, model, frames = build_frames(dtype)
    layout = make_contact_layout(model)
    pairs = sorted((start, pair) for entries in layout.candidates.values() for pair, start, width in entries)
    assert len(pairs) == layout.ncand == layout.ncon_max
    candidates = tuple(start for start, _ in pairs)
    balls = [int(max(layout.pair_geom[pair])) for _, pair in pairs]
    masks, owners = [], []
    for frame in frames:
        state = frame.source
        masks.append((state.geom_xpos[balls, 2] - mjm.geom_size[balls, 0]) < 0)
        owner = np.full(layout.ncon_max, -1, np.int32)
        for contact, slot in zip(state.contact, frame.slots, strict=True):
            owner[slot] = candidates[balls.index(max(contact.geom))]
        owners.append(owner)

    group = (nenv + 127) // 128
    env = np.arange(128 * group)
    lane = np.where(env < nenv, env, 0)
    transitions = np.array([(0, 1), (0, 0), (1, 0), (1, 1)])[(lane + lane // 128) % 4]
    args = tuple(np.asarray(masks, np.int32)[ids].reshape(128, group, -1, 1) for ids in transitions.T)
    outputs = _run(_probe(group, layout.ncand, layout.ncon_max, 0, candidates), args, compiled, tmp_path)

    for step, ids in enumerate(transitions.T):
        bits, source, count = outputs[3 * step:3 * step + 3]
        got = dict(valid=bits.reshape(len(lane), -1), contact_cand=source.reshape(len(lane), -1), ncon=count.ravel())
        want = dict(valid=np.stack([frame.valid for frame in frames])[ids], contact_cand=np.stack(owners)[ids],
                    ncon=np.array([frame.source.ncon for frame in frames])[ids])
        for field, reference in want.items():
            result = metrics.check_array(field, got[field], reference, 0, 0, dtype, exact_int=True)
            assert result.ok, result.line()


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_offset_group_full_to_empty(compiled, tmp_path):
    from tests.support import kernel_contract_checks as _testing

    first = np.tile(np.array([0, 1, 0, 1], np.int32), (128, 1)).reshape(128, 1, 4, 1)
    kernel = _probe(1, 4, 4, 2, (1, 3), initial=(0, 1))
    outputs = _run(kernel, (first, 1 - first), compiled, tmp_path)
    for step, (owners, bits, ncon) in enumerate([([0, 0, 1, 3], [1, 1, 1, 1], 2), ([0, 0, -1, -1], [1, 1, 0, 0], 0)]):
        valid, source, count = outputs[3 * step:3 * step + 3]
        got = dict(valid=valid.reshape(128, 4), contact_cand=source.reshape(128, 4), ncon=count.ravel())
        want = dict(valid=np.tile(bits, (128, 1)), contact_cand=np.tile(owners, (128, 1)), ncon=np.full(128, ncon))
        _testing.assert_kernel_fields('contact_assemble', '*', got, want)
