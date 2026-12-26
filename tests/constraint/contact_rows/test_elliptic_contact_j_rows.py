"""Run the replayed elliptic contact plus independent poses through a fused pair-Jacobian and elliptic-row kernel."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.contact_rows.constraint_contact_elliptic.static import BINDING, STAGES
from neuron_sim.constraint.contact_rows.constraint_contact_elliptic import reference as elliptic
from tests.constraint.contact_rows.test_elliptic_contact_rows_replay import packet as packet
from tests.constraint.core.test_efc_jac import compile_program


def case(packet, nenv):
    from neuron_sim.constraint.core import efc_jac as _efc_jac
    from neuron_sim.constraint.contact_rows import elliptic_contact_j_rows as _elliptic_contact_j_rows

    with np.load(packet / 'entry.npz', allow_pickle=False) as entry:
        mjm = mujoco.MjModel.from_binary_path('pair.mjb', {'pair.mjb': entry['mjb'].tobytes()})
    with np.load(packet / 'reference.npz', allow_pickle=False) as frozen:
        geom, first = frozen['geom'], frozen['efc_J']
    dim, nv = first.shape
    sources = [mujoco.MjData(mjm) for _ in range(nenv)]
    rng = np.random.default_rng(140)
    for source in sources[1:]:
        mujoco.mj_integratePos(mjm, source.qpos, rng.normal(size=nv), .008)
    if nenv > 1:
        velocity = np.zeros(nv)
        angular = mjm.body('left').dofadr.item() + np.arange(3, 6)
        velocity[angular] = [1., -2., 3.]
        sources[1].qpos[:] = sources[0].qpos
        mujoco.mj_integratePos(mjm, sources[1].qpos, velocity, .2)
    model = loader.put_model(mjm).cast(np.float32)
    data = loader.put_data(mjm, testing.staged(mjm, sources, *STAGES), model, np.float32)
    refs = []
    for state in testing.staged(mjm, sources, 'mj_fwdPosition'):
        assert state.ncon == 1
        contact = state.contact[0]
        np.testing.assert_array_equal(contact.geom, geom)
        start = contact.efc_address
        assert contact.dim == dim and 0 <= start <= state.nefc - dim
        refs.append(state.efc_J.reshape(-1, nv)[start:start + dim])
    np.testing.assert_array_equal(refs[0], first)
    slot, = np.flatnonzero((data.contact_geom == geom).all(axis=(0, 2)) & (data.contact_cand >= 0).all(axis=0))
    if nenv > 1:
        np.testing.assert_array_equal(data.contact_frame[0, slot], data.contact_frame[1, slot])
        assert not np.array_equal(refs[0][:, angular], refs[1][:, angular])
    offset = make_constraint_layout(model).contact_efc_address[slot]
    numpy_ref = elliptic.run(model, data).efc_J[:, offset:offset + dim]
    bodies = mjm.geom_bodyid[geom]

    def emit(cx, cdof, com, point, frame):
        dest = cx.temp(dim * nv, 1)

        def project(context, index, pos, rot):
            _elliptic_contact_j_rows.emit(context, frame, pos, rot, dim, dest=dest)

        _efc_jac.emit_pair(cx, model, cdof, com, point, (bodies,), consume=project)
        return (dest,)

    group = (nenv + 127) // 128
    inputs = (data.cdof, data.subtree_com, data.contact_pos[:, slot:slot + 1], data.contact_frame[:, slot])
    sizes = [field.shape[1:] for field in inputs]
    kernel = _efc_jac._wrapper(model, group, sizes, emit)
    lanes = np.arange(128 * group) % nenv
    args = [field[lanes].reshape(128, group, *field.shape[1:]) for field in inputs]
    return kernel, args, np.stack(refs), numpy_ref


def compare(actual, reference):
    for direction in range(reference.shape[1]):
        testing.assert_fields({'efc_J': actual[:, direction]}, {'efc_J': reference[:, direction]},
                              BINDING.segment, dtype=np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize('compiled', [False, pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_directions(packet, compiled, tmp_path):
    import nki

    from tests.support import kernel_contract_checks as _testing

    with np.load(packet / 'reference.npz', allow_pickle=False) as ref:
        dim = len(ref['efc_J'])
    kernel, args, reference, numpy_ref = case(packet, 129 if dim == 6 else 7)
    if compiled:
        (tile,), _, counts = compile_program(kernel, args, tmp_path)
    else:
        with _testing.simulator_only():
            tile, = nki.simulate(kernel.function)(*args)
    actual = tile.reshape(-1, *reference.shape[1:])[:len(reference)]
    compare(actual, reference)
    compare(actual, numpy_ref)
    with pytest.raises(AssertionError, match='efc_J:'):
        compare(actual[:, [0, 2, 1, *range(3, dim)]], reference)
    wrong = actual.copy()
    wrong[1] = actual[0]
    with pytest.raises(AssertionError, match='efc_J:'):
        compare(wrong, reference)


@pytest.mark.simulator
def test_single_environment(packet):
    import nki

    from tests.support import kernel_contract_checks as _testing

    kernel, args, reference, _ = case(packet, 1)
    with _testing.simulator_only():
        tile, = nki.simulate(kernel.function)(*args)
    compare(tile[0].reshape(reference.shape), reference)
