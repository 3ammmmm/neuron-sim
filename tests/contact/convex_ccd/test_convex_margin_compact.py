"""Test the resident detection-to-contact boundary, independently of distance rounding."""

from pathlib import Path

import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.contact_compact import reference as _contact_compact
from neuron_sim.contact.convex_ccd.narrowphase_convex_convex import reference as numpy_ref
from tests.contact.convex_ccd.test_convex_margin_validity import BOUNDARY
from tests.contact.convex_ccd.test_convex_separated_margin import DIAGONAL, MARGIN, OUTSIDE, _inputs, _scene


def _probe(model, slots, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.contact.core.contact_compact import kernel as records
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.convex_ccd import convex_margin_compact as _convex_margin_compact

    cx = _conv.Context(group)
    for name, width in [('cand_dist', 1), ('cand_pos', 3), ('cand_frame', 9)]:
        cx.fields[name] = cx.temp(len(slots), width)
    cx.fields['pair_hit'] = cx.temp(1, 1, nl.int32)
    detected = cx.temp(len(slots), 1, nl.int32)
    outputs = {'contact_' + name: cx.temp(len(slots), width, nl.int32 if name in records._INT_FIELDS else nl.float32)
               for name, width in records._WIDTH.items()}
    outputs['ncon'] = cx.temp(1, 1, nl.int32)
    resident = cx.live
    _convex_margin_compact.emit(cx, make_contact_params(model), 0, slots, detected, outputs)
    assert cx.live == resident < cx.peak <= _conv.CAPACITY
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    indices = tuple(tile.slot for tile in outputs.values())

    @nki.jit
    def probe(dist, pos, frame, hit, bits):
        tiles = [nl.ndarray(shapes[index], types[index], buffer=nl.sbuf) for index in range(len(shapes))]
        for index, field in enumerate((dist, pos, frame, hit, bits)):
            nisa.dma_copy(dst=tiles[index], src=field)
        _conv.execute_ops(tiles, ops)
        result = []
        for index in indices:
            out = nl.ndarray(shapes[index], types[index], buffer=nl.shared_hbm)
            nisa.dma_copy(dst=out, src=tiles[index])
            result.append(out)
        return tuple(result)

    return probe, tuple(outputs), cx.peak


def _case(size, reverse, dtype, tied=False):
    choices = [DIAGONAL, OUTSIDE] if tied else BOUNDARY
    gaps = [choices[(env + env // 128 + reverse) % 2] for env in range(size)]
    model, data, refs = _inputs(_scene(tied=tied), gaps, dtype, tied=tied)
    candidates, ((indices, bits),) = numpy_ref.candidates_with_validity(model, data)
    slots, detected = indices[0], bits[:, 0]
    counts = np.array([ref.ncon for ref in refs])
    np.testing.assert_array_equal(counts, [gap == choices[0] for gap in gaps])
    np.testing.assert_array_equal(detected[:, 0], counts)
    np.testing.assert_array_equal(detected[:, 1:], False)
    if dtype == np.float32 and not tied:
        np.testing.assert_array_equal(candidates.cand_dist[:, slots[0]], MARGIN)
    return model, refs, candidates, slots, detected


def _against_c(got, refs, tied, dtype):
    counts = np.array([ref.ncon for ref in refs])
    np.testing.assert_array_equal(got['ncon'], counts)
    active = counts.astype(bool)
    ids = np.full(got['contact_cand'].shape, -1)
    ids[active, 0] = 0
    np.testing.assert_array_equal(got['contact_cand'], ids)
    contacts = [ref.contact for ref in refs if ref.ncon]
    if not contacts:
        return
    np.testing.assert_array_equal(got['contact_geom'][active, 0], np.concatenate([con.geom for con in contacts]))
    want = {'contact_' + name: np.concatenate([getattr(con, name) for con in contacts])
            for name in ('dist', 'pos', 'frame')}
    want['contact_frame'] = want['contact_frame'].reshape(-1, 3, 3)
    actual = {name: got[name][active, 0] for name in want}
    if tied and dtype == np.float32:
        pos = want['contact_pos']
        other = pos * [1, 1, -1]
        observed = actual['contact_pos']
        flip = np.linalg.norm(observed - other, axis=1) < np.linalg.norm(observed - pos, axis=1)
        pos[flip] = other[flip]
    testing.assert_fields(actual, want, 'narrowphase_box_mesh', 'convex', dtype)


@pytest.mark.simulator
@pytest.mark.parametrize('tied', [False, True])
def test_float64_source(tied):
    from neuron_sim.contact.core.contact_compact import kernel as records

    model, refs, candidates, slots, detected = _case(2, True, np.float64, tied)
    result = _contact_compact.compact(model, candidates, validity=[(slots, detected)])
    _against_c({name: getattr(result, name) for name in records.BINDING.writes}, refs, tied, np.float64)


@pytest.mark.parametrize('size,reverse,tied,mask', [(1, False, False, False), (2, True, False, False),
                                                    (129, False, False, False), (129, True, False, False),
                                                    (2, False, True, False), (2, False, False, True)])
@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'bir'])
def test_compact(size, reverse, tied, mask, compiled, tmp_path):
    import nki
    from tests.support import kernel_contract_checks as _testing

    model, refs, candidates, slots, detected = _case(size, reverse, np.float32, tied)
    if mask:
        candidates = candidates.replace(pair_hit=np.zeros_like(candidates.pair_hit))
    expected = _contact_compact.compact(model, candidates, validity=[(slots, detected)])
    group = (size + 127) // 128
    probe, names, peak = _probe(model, slots, group)
    lanes = np.minimum(np.arange(128 * group), size - 1)
    inputs = [field[lanes].reshape(128, group, field.shape[1], -1) for field in
              (candidates.cand_dist, candidates.cand_pos, candidates.cand_frame,
               candidates.pair_hit.astype(np.int32), detected.astype(np.int32))]
    if compiled:
        from tests.support import compiled as compiled_support

        compiler = compiled_support.fresh()
        neff, outputs = compiler.compile_trn2(probe, *inputs, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            outputs = nki.simulate(probe)(*inputs)
    want = {name: getattr(expected, name) for name in names}
    got = {name: output.reshape(128 * group, *want[name].shape[1:])[:size]
           for name, output in zip(names, outputs, strict=True)}
    if not mask:
        _against_c(got, refs, tied, np.float32)
    _testing.assert_kernel_fields('narrowphase_box_mesh', 'convex', got, want)
    for name in names:
        np.testing.assert_array_equal(got[name], want[name], err_msg=name)
