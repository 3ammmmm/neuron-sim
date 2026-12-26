from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.contact.slots.uncapped_contact_slots import slot_of_candidate
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support.compiled import namespace


def _layout(dims):
    bodies = ''.join(f'<body><freejoint/><geom name="s{i}" size=".1"/></body>' for i in range(len(dims)))
    pairs = ''.join(f'<pair geom1="floor" geom2="s{i}" condim="{dim}"/>' for i, dim in enumerate(dims))
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><default><geom contype="0" conaffinity="0"/></default>
        <worldbody><geom name="floor" type="plane" size="5 5 .1"/>{bodies}</worldbody>
        <contact>{pairs}</contact></mujoco>''')
    return make_contact_layout(loader.put_model(model))


def _probe(group, dims):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.slots.uncapped_contact_slot_indices import emit

    cx = _conv.Context(group)
    marks, masks, slots = (cx.temp(len(dims), 1) for _ in range(3))
    cx.issue('fill', slots, slots, -1)
    for candidate, dim in enumerate(dims):
        start = sum(other < dim for other in dims)
        emit(cx, slots, start, dims[:candidate].count(dim), marks.rows(candidate, 1), masks.rows(candidate, 1))
    shapes, ops = tuple(cx.shapes), tuple(cx.ops)

    @nki.jit
    def kernel(payload, active):
        tiles = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        nisa.dma_copy(dst=tiles[0], src=payload)
        nisa.dma_copy(dst=tiles[1], src=active)
        _conv.execute_ops(tiles, ops)
        out = nl.ndarray(shapes[2], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=tiles[2])
        return out

    return kernel


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize(('dims', 'patterns', 'nenv'), [
    ((3, 3, 3), ((0, 1, 1),), 1),
    ((3, 3, 3), ((1, 0, 1),), 1),
    ((3, 1, 3, 3), ((0, 1, 1, 1),), 7),
    ((3, 3, 3), ((0, 1, 1), (1, 0, 1), (1, 1, 1), (0, 0, 0)), 129),
], ids=['first_empty', 'middle_empty', 'preceding_group', 'different_holes'])
def test_masked_slot_writes(dims, patterns, nenv, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    layout = _layout(dims)
    group = (nenv + 127) // 128
    shape = (128, group, len(dims), 1)
    lane = np.arange(128 * group) % nenv
    masks = np.asarray(patterns, np.float32)[lane % len(patterns)]
    marks = 1 + lane[:, None] * len(dims) + np.arange(len(dims), dtype=np.float32)
    expected = np.full((len(lane), layout.ncon_max), -1, np.float32)
    for candidate, dim in enumerate(dims):
        slot = slot_of_candidate(layout, dim, dims[:candidate].count(dim))
        hit = masks[:, candidate].astype(bool)
        expected[hit, slot] = marks[hit, candidate]

    kernel = _probe(group, dims)
    args = (marks.astype(np.float32).reshape(shape), masks.reshape(shape))
    if compiled:
        compile_trn2 = namespace()['compile_trn2']
        neff, result = compile_trn2(kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            result = nki.simulate(kernel)(*args)
    np.testing.assert_array_equal(result.reshape(expected.shape), expected)
