from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from tests.support.compiled import namespace


@pytest.fixture(scope='module')
def model():
    dims = (3, 1, 1, 3, 1)
    bodies = ''.join(f'<body pos="{index} 0 0"><joint type="slide" axis="0 0 1"/>'
                     f'<geom name="s{index}" size=".125"/></body>' for index in range(len(dims)))
    pairs = ''.join(f'<pair geom1="floor" geom2="s{index}" condim="{dim}"/>' for index, dim in enumerate(dims))
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><default><geom contype="0" conaffinity="0"/></default>
        <custom><numeric name="max_contact_points" data="2"/></custom>
        <worldbody><geom name="floor" type="plane" size="5 5 .1"/>{bodies}</worldbody>
        <contact>{pairs}</contact></mujoco>''')
    return mjm, loader.put_model(mjm)


def _records(model, dtype):
    mjm, converted = model
    poses = ((.5, .03, .10, .08, .06), (.5, .03, .06, .08, .10), (.08, .03, .10, .5, .06),
             (.5, .5, .10, .5, .06), (.08, .5, .5, .08, .06), (.5,) * 5, (.5, .03, .06, .08, .06))
    layout = make_contact_layout(converted)
    sources, maps, contacts = [], [], []
    for pose in poses:
        state = mujoco.MjData(mjm)
        state.qpos[:] = np.asarray(pose, dtype=dtype)
        mujoco.mj_forward(mjm, state)
        sources.append(state)
        records = {}
        for contact in state.contact:
            ((_, index, width),) = layout.candidates[*contact.geom, contact.dim]
            assert width == 1
            records[index] = contact
        contacts.append(records)
        capped = sorted((idx for idx in records if records[idx].dim == 1), key=lambda idx: records[idx].dist)[:2]
        fixed = [idx if idx in records else -1 for idx in np.flatnonzero(layout.pair_dim == 3)]
        maps.append(capped + [-1] * (2 - len(capped)) + fixed)
    data = loader.make_data(converted, len(poses), dtype).replace(
        geom_xpos=np.array([state.geom_xpos for state in sources], dtype=dtype),
        geom_xmat=np.array([state.geom_xmat.reshape(-1, 3, 3) for state in sources], dtype=dtype))
    return contact_assemble.run(converted, data), np.asarray(maps), contacts


def _probe(model, group):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.contact.slots import mixed_contact_slot_map as _mixed_contact_slot_map

    layout = make_contact_layout(model)
    cx = _conv.Context(group)
    distances = cx.temp(layout.ncand, 1)
    hits = cx.temp(layout.npair, 1, nl.int32)
    source, valid = (cx.temp(layout.ncon_max, 1, nl.int32) for _ in range(2))
    resident = cx.live
    _mixed_contact_slot_map.emit(cx, layout, make_contact_params(model), distances, hits, source, valid)
    assert cx.live == resident < cx.peak <= _conv.CAPACITY
    shapes, types, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(depth, hit):
        tiles = [nl.ndarray(shape, types[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        nisa.dma_copy(dst=tiles[0], src=depth)
        nisa.dma_copy(dst=tiles[1], src=hit)
        _conv.execute_ops(tiles, ops)
        indices = nl.ndarray(shapes[2], nl.int32, buffer=nl.shared_hbm)
        bits = nl.ndarray(shapes[3], nl.int32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=indices, src=tiles[2])
        nisa.dma_copy(dst=bits, src=tiles[3])
        return indices, bits

    return kernel, cx.peak


def test_float64_reference(model):
    data, expected, _ = _records(model, np.float64)
    np.testing.assert_array_equal(data.contact_cand, expected)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_slot_map(model, nenv, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    data, expected, contacts = _records(model, np.float32)
    group = (nenv + 127) // 128
    lane = np.arange(128 * group) % nenv % len(expected)
    inputs = tuple(value[lane].reshape(128, group, -1, 1) for value in (data.cand_dist, data.pair_hit.astype('int32')))
    kernel, peak = _probe(model[1], group)
    if compiled:
        tools = namespace()
        neff, outputs = tools['compile_trn2'](kernel, *inputs, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            outputs = nki.simulate(kernel)(*inputs)
    indices, bits = (out.reshape(len(lane), -1)[:nenv] for out in outputs)
    cases = lane[:nenv]
    np.testing.assert_array_equal(bits, expected[cases] >= 0)
    np.testing.assert_array_equal(indices[bits == 0], -1)
    compare = np.ones(indices.shape, dtype=bool)
    compare[cases == 6, 1] = False
    np.testing.assert_array_equal(indices[compare], expected[cases][compare])
    np.testing.assert_array_equal(indices[compare], data.contact_cand[cases][compare])
    cutoff = contacts[6][expected[6, 1]].dist
    tied = {idx for idx, rec in contacts[6].items() if rec.dim == 1 and rec.dist == cutoff}
    assert len(tied) == 2
    assert np.isin(indices[cases == 6, 1], list(tied)).all()
    env, slot = np.nonzero(bits)
    selected = indices[env, slot]
    want = {}
    got = {}
    for field, tail in [('dist', ()), ('pos', (3,)), ('frame', (3, 3))]:
        name = 'cand_' + field
        got[name] = getattr(data, name)[cases[env], selected]
        records = [contacts[case][idx] for case, idx in zip(cases[env], selected, strict=True)]
        want[name] = np.array([getattr(record, field) for record in records], dtype=np.float32).reshape(-1, *tail)
    _testing.assert_kernel_fields('narrowphase_plane_sphere', '*', got, want)


@pytest.mark.simulator
def test_pair_mask_and_margin(model):
    import nki

    from tests.support import kernel_contract_checks as _testing

    kernel, _ = _probe(model[1], 1)
    distances = np.full((128, 1, 5, 1), -1, np.float32)
    hits = np.ones(distances.shape, np.int32)
    hits[:, :, 1] = 0
    distances[:, :, 2] = 0
    distances[:, :, 3] = np.nan
    with _testing.simulator_only():
        source, valid = nki.simulate(kernel)(distances, hits)
    expected = np.tile([4, -1, 0, -1], (128, 1))
    np.testing.assert_array_equal(source.reshape(128, -1), expected)
    np.testing.assert_array_equal(valid.reshape(128, -1), expected >= 0)
