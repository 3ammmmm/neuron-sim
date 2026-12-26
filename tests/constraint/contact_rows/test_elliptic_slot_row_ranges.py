from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.constraint.contact_rows.elliptic_slot_rows import elliptic_slot_rows
from tests.constraint.core.test_efc_jac import compile_program


def inputs(nenv, second_dim):
    bodies = ''.join(f'<body pos="0 {dim} 0"><freejoint/><geom name="{side}{dim}"/></body>'
                     for dim in (3, second_dim) for side in ('a', 'b'))
    pairs = ''.join(f'<pair geom1="a{dim}" geom2="b{dim}" condim="{dim}"/>' for dim in (3, second_dim))
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><option cone="elliptic" jacobian="dense"/>
        <default><geom size=".25" contype="0" conaffinity="0"/></default>
        <worldbody>{bodies}</worldbody><contact>{pairs}</contact></mujoco>''')
    nv = mjm.nv
    initial = np.broadcast_to(np.arange(12 * nv, dtype='f').reshape(12, nv) + 10, (nenv, 12, nv)).copy()
    reference = initial.astype(np.float64)
    touched = np.zeros(initial.shape[:2], bool)
    cdof = np.empty((nenv, nv, 6), 'f')
    com = np.empty((nenv, mjm.nbody, 3), 'f')
    pos = np.empty((nenv, 2, 3), 'f')
    frame = np.empty((nenv, 2, 3, 3), 'f')
    geom = np.empty((nenv, 2, 2), 'i')
    cand, dim, address = np.empty((3, nenv, 2), 'i')
    sides = np.empty((4, nenv, 2, nv, 3), 'f')
    for env in range(nenv):
        state = mujoco.MjData(mjm)
        for pair, pose in enumerate(state.qpos.reshape(2, 2, 7)):
            pose[1, :3] += [.27, .09 - .14 * pair, .11 + .015 * (env // 2 % 5)]
        state.qpos[:] = state.qpos.astype('f')
        mujoco.mj_fwdPosition(mjm, state)
        assert state.ncon == 2
        order = [0, 1] if env % 5 < 2 else [1, 0]
        for slot, index in enumerate(order):
            contact = state.contact[index]
            axes = contact.frame.reshape(3, 3)
            if slot == 1 and env % 2:
                axes[1:] = np.stack((axes[2], -axes[1]))
            axes[:] = axes.astype('f')
            contact.pos[:] = contact.pos.astype('f')
        mujoco.mj_makeConstraint(mjm, state)
        cdof[env], com[env] = state.cdof, state.subtree_com
        for slot, index in enumerate(order):
            contact = state.contact[index]
            geom[env, slot], pos[env, slot] = contact.geom, contact.pos
            frame[env, slot] = contact.frame.reshape(3, 3)
            width = dim[env, slot] = contact.dim
            start = 1 if index == 0 else 5
            if env % 4 >= 2:
                start = 7 if index == 0 else 1
            cand[env, slot] = -1 if (env % 7 == 3 and slot == 0) or env % 7 == 5 else index
            address[env, slot] = -1 if env % 7 == 4 and slot == 1 else start
            for side, ge in enumerate(contact.geom):
                linear, angular = np.empty((2, 3, nv))
                mujoco.mj_jac(mjm, state, linear, angular, contact.pos, mjm.geom_bodyid[ge])
                sides[2 * side:2 * side + 2, env, slot] = linear.T, angular.T
            if cand[env, slot] >= 0 and address[env, slot] >= 0:
                rows = contact.efc_address + np.arange(width)
                np.testing.assert_array_equal(state.efc_id[rows], index)
                reference[env, start:start + width] = state.efc_J.reshape(-1, nv)[rows]
                touched[env, start:start + width] = True
    numpy_ref = elliptic_slot_rows(initial, frame, dim, address, cand >= 0, *sides)
    fields = (cdof, com, pos, frame.reshape(nenv, 6, 3), geom, cand[..., None], dim[..., None], address[..., None],
              initial)
    if nenv > 1:
        for field in (*fields[:3], *fields[4:], frame[:, 0], frame[:, 1, 0]):
            np.testing.assert_array_equal(field[0], field[1])
        assert not np.array_equal(reference[0, 6:8], reference[1, 6:8])
    return mjm, fields, numpy_ref, reference, touched


def caller(model, group, fields):
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.constraint.contact_rows import elliptic_slot_row_ranges as device

    cx = _conv.Context(group)
    inputs = [cx.temp(*field.shape[1:], nl.int32 if field.dtype == np.int32 else nl.float32) for field in fields]
    before = cx.live
    output = device.emit(cx, model, *inputs).slot
    assert cx.live == before
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)

    @nki.jit
    def kernel(cdof, com, pos, frame, geom, cand, dim, address, initial):
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index, src in enumerate((cdof, com, pos, frame, geom, cand, dim, address, initial)):
            nisa.dma_copy(dst=tiles[index], src=src)
        device.execute_ops(tiles, ops)
        result = nl.ndarray(shapes[output], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=tiles[output])
        return result

    return kernel, cx.peak


@pytest.mark.simulator
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
@pytest.mark.parametrize(('nenv', 'second_dim'), [(1, 6), (7, 4), (129, 6)], ids=['1', '7', '129'])
def test_row_ranges(level, nenv, second_dim, tmp_path, monkeypatch):
    import nki

    from tests.support import kernel_contract_checks as _testing

    mjm, fields, numpy_ref, reference, touched = inputs(nenv, second_dim)
    group = (nenv + 127) // 128
    kernel, peak = caller(loader.put_model(mjm).cast(np.float32), group, fields)
    lanes = np.arange(128 * group) % nenv
    args = [field[lanes].reshape(128, group, *field.shape[1:]) for field in fields]
    if level == 'nki':
        with _testing.simulator_only():
            tile = nki.simulate(kernel)(*args)
    else:
        tile, _, counts = compile_program(SimpleNamespace(function=kernel), args, tmp_path)
    actual = tile.reshape(-1, *reference.shape[1:])[:nenv]
    from tests.support.mujoco_reference import kernel_compare

    name = 'constraint_contact_elliptic'
    segment = kernel_compare.seglib.Segment(name, 'fixed-slot row ranges', '', '', writes=('efc_J',))
    case = kernel_compare.runner.Case(seg=segment, key=name, model='mixed_spheres', xml='inline', variant='training',
                                      nenv=nenv, seed=0, group=group, nstep=1, mjm_e=mjm, mjm_r=mjm, inputs=[],
                                      expected=[{'dense': {'efc_J': rows}} for rows in reference], extras={})
    table = kernel_compare.metrics.CaseTolerances(kernel_compare.metrics.Tolerances.load(), {})
    got = {'efc_J': actual}
    results = kernel_compare.kernel_vs_reference(case, got, {'efc_J': numpy_ref}, table)
    results += kernel_compare.runner.compare(case, got, table, 'float32', 'float32')
    assert len(results) == 2 and all(result.ok for result in results), [result.line() for result in results]
    np.testing.assert_array_equal(actual[~touched], fields[-1][~touched])
