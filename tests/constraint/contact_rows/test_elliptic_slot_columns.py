# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint_test.py (MuJoCo 4.1.0).
# Changes: elliptic rows in batched keyframes.
"""Fixed slots, plus a capped slot whose owner varies across lanes."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.constraint.contact_rows.constraint_contact_elliptic.static import BINDING
from neuron_sim.constraint.contact_rows.constraint_contact_elliptic import reference as elliptic
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble


def case(nenv, capped):
    bodies = ''.join(f'<body pos="0 {slot} 0"><freejoint/><geom name="{side}{slot}"/></body>'
                     for slot in range(3) for side in ('a', 'b'))
    pairs = ''.join(f'<pair geom1="a{slot}" geom2="b{slot}" condim="3"/>' for slot in range(3))
    cap = '<custom><numeric name="max_contact_points" data="1"/></custom>' if capped else ''
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>{cap}<option cone="elliptic" jacobian="dense"/>
        <default><geom size=".25" contype="0" conaffinity="0"/></default>
        <worldbody>{bodies}</worldbody><contact>{pairs}</contact></mujoco>''')
    count = 1 if capped else 3
    sources = [mujoco.MjData(mjm) for _ in range(nenv)]
    for env, source in enumerate(sources):
        for slot, pose in enumerate(source.qpos.reshape(3, 2, 7)):
            present = slot == env % 3 if capped else env % 4 != 2 and slot != env % 4
            pose[1, 0] = .31 + .02 * slot if present else 1
            pose[1, 2] = .13 + .0001 * env
        source.qpos[:] = source.qpos.astype(np.float32)
    model = loader.put_model(mjm).cast(np.float32)
    entry = testing.staged(mjm, sources, 'mj_kinematics', 'mj_comPos')
    data = contact_assemble.run(model, loader.put_data(mjm, entry, model, np.float32))
    expected = np.zeros((nenv, count, 2, mjm.nv))
    for env, state in enumerate(testing.staged(mjm, sources, 'mj_fwdPosition')):
        contacts = {tuple(record.geom): record for record in state.contact}
        assert len(contacts) == np.count_nonzero(data.contact_cand[env] >= 0)
        for pair in range(3):
            geoms = tuple(mjm.geom(f'{side}{pair}').id for side in ('a', 'b'))
            if geoms not in contacts:
                continue
            slot = 0 if capped else pair
            record = contacts[geoms]
            assert data.contact_cand[env, slot] == pair and record.efc_address >= 0
            np.testing.assert_array_equal(data.contact_geom[env, slot], geoms)
            first, second = np.empty((2, 3, mjm.nv))
            for jacp, geom in zip((first, second), geoms, strict=True):
                mujoco.mj_jac(mjm, state, jacp, None, record.pos, mjm.geom_bodyid[geom])
            projected = record.frame.reshape(3, 3)[1:] @ (second - first)
            rows = record.efc_address + np.array([1, 2])
            expected[env, slot] = state.efc_J.reshape(-1, mjm.nv)[rows]
            testing.assert_fields({'efc_J': projected}, {'efc_J': expected[env, slot]}, BINDING.segment)
    if capped:
        data.contact_geom[1::2] = data.contact_geom[1::2, :, ::-1].copy()
        data.contact_frame[1::2] *= -1
    else:
        holes = data.contact_cand < 0
        data.contact_geom[holes] = [mjm.geom('a0').id, mjm.geom('b0').id]
        data.contact_frame[holes] = np.eye(3)
        data.contact_dist[holes] = -1
    numpy_ref = elliptic.run(model, data)
    fields = (data.cdof, data.subtree_com, data.contact_pos, data.contact_frame.reshape(nenv, 3 * count, 3),
              data.contact_geom, data.contact_cand[..., None], data.contact_dist[..., None],
              data.contact_includemargin[..., None])
    return model, fields, expected, numpy_ref.efc_J.reshape(nenv, count, 3, mjm.nv)[:, :, 1:]


def probe(model, group, fields):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.constraint.contact_rows import elliptic_slot_columns as _elliptic_slot_columns

    cx = _conv.Context(group)
    inputs = [cx.temp(*field.shape[1:], nl.int32 if field.dtype == np.int32 else nl.float32) for field in fields]
    count = fields[2].shape[1]
    width = 2 * model.nv
    result = cx.temp(count * width, 1)
    before = cx.live
    for slot in range(count):
        _elliptic_slot_columns.emit(cx, model, slot, *inputs, dest=result.rows(slot * width, width))
        assert cx.live == before
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    target = result.slot

    @nki.jit
    def kernel(cdof, com, pos, frame, geom, cand, dist, margin):
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, src in enumerate((cdof, com, pos, frame, geom, cand, dist, margin)):
            nisa.dma_copy(dst=tiles[index], src=src)
        _elliptic_slot_columns.execute_ops(tiles, ops)
        out = nl.ndarray(shapes[target], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=out, src=tiles[target])
        return out

    return kernel, cx.peak


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize(('nenv', 'capped'), [(1, False), (7, False), (129, True)])
def test_slot_columns(nenv, capped, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    model, fields, expected, numpy_ref = case(nenv, capped)
    group = (nenv + 127) // 128
    lanes = np.arange(128 * group) % nenv
    args = [field[lanes].reshape(128, group, *field.shape[1:]) for field in fields]
    kernel, peak = probe(model, group, fields)
    if compiled:
        from tests.support.compiled import namespace

        compiler = namespace()
        neff, tile = compiler['compile_trn2'](kernel, *args, artifacts_dir=str(tmp_path), simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
    else:
        with _testing.simulator_only():
            tile = nki.simulate(kernel)(*args)
    actual = tile.reshape(-1, *expected.shape[1:])[:nenv]
    testing.assert_fields({'efc_J': actual}, {'efc_J': expected}, BINDING.segment, dtype=np.float32)
    _testing.assert_kernel_fields(BINDING.segment, '*', {'efc_J': actual}, {'efc_J': numpy_ref})
    np.testing.assert_array_equal(actual[fields[5][..., 0] < 0], 0)
