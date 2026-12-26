"""Replay fixed equality rows on one trn2 core."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.postconstraint.equality_body_force import equality_body_force
from tests.support.chip_probe import Probe
from tests.solver.postconstraint import test_equality_body_force as frozen
from tests.solver.postconstraint.test_postconstraint_equality_force import _wrapper

pytestmark = pytest.mark.chip


def _run(name, model, fields, expected, group=1, **metadata):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    size = len(expected)
    sizes = [(field.shape[1], field.shape[2] if field.ndim == 3 else 1) for field in fields]
    function, context = _wrapper(model, group, sizes)
    shapes = tuple((128, group, *tail) for tail in sizes)
    kernel = _conv.Kernel('equality_wrench', frozen.FIELDS, ('cfrc_ext',), group,
                          dict(context.instructions, DMA=5), context.peak, function, shapes)
    probe = Probe(kernel)
    batches = (size + 128 * group - 1) // (128 * group)
    indices = np.minimum(np.arange(batches * 128 * group), size - 1)
    args = [field[indices].reshape(-1, group, *tail) for field, tail in zip(fields, sizes, strict=True)]
    probe.bind(*args)
    timings = probe.launch()
    assert len(timings) == batches
    raw, = probe.read()
    actual = raw.reshape(-1, model.nbody, 6)[:size]
    frozen.check(actual, expected)
    numpy_ref = equality_body_force(model, *fields)
    _testing.assert_kernel_fields(frozen.SEGMENT, '*', {'cfrc_ext': actual}, {'cfrc_ext': numpy_ref})
    np.testing.assert_array_equal(actual, expected, err_msg='exact dyadic cfrc_ext fixture')
    np.testing.assert_array_equal(actual[:, 0], 0)
    return actual


@pytest.fixture(scope='module')
def packet(tmp_path_factory):
    folder = tmp_path_factory.mktemp('equality_body_force') / 'packet'
    frozen.export(folder)
    return folder


@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_frozen_rows(packet, nenv):
    model, fields, identity = frozen.restore(packet, nenv)
    expected = np.load(packet / 'cfrc_ext.npy', allow_pickle=False)[:nenv]
    actual = _run('replay', model, fields, expected, (nenv + 127) // 128, model_sha256=identity)
    if nenv > 1:
        np.testing.assert_array_equal(actual[0, :, 3:], actual[1, :, 3:])
        assert not np.array_equal(actual[0, 1, :3], actual[1, 1, :3])
        np.testing.assert_array_equal(actual[2, :, 3:], 0)
        np.testing.assert_array_equal(actual[2, 1, :3], -actual[2, 2, :3])
        assert actual[2, 1, :3].any()


SHIFT = np.array([[.5, -.25, .125], [-.25, .75, .5]])
CONNECT = np.array([2, -3, 5])
WELD = np.array([-4, 1, 2, 3, -1, 4])


def _cases(anchor):
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <default><geom size=".125" mass="1" contype="0" conaffinity="0"/></default>
      <worldbody><body><freejoint/><geom/><body name="tip" pos="1 0 0">
        <joint type="slide"/><geom/></body></body>
        <body name="other" pos="-1 .5 0"><freejoint/><geom/></body></worldbody>
      <equality><weld body1="tip" body2="other" anchor=".5 -.25 .75" torquescale="2.5"/>
        <connect body1="tip" body2="other" anchor="{anchor}"/></equality></mujoco>''')
    model = loader.put_model(mjm)
    states = []
    for lane in range(132):
        case = lane % 8 if lane < 131 else 2
        state = mujoco.MjData(mjm)
        state.eq_active[:] = (case in (1, 2, 4, 6, 7), case not in (1, 3, 7))
        if case == 6:
            state.qpos[-4:] = (.5, .5, -.5, .5)
        mujoco.mj_forward(mjm, state)
        assert not state.ncon and not state.xfrc_applied.any()
        if case == 4:
            state.subtree_com[[1, 3]] += SHIFT
        scale = 1 + lane // 8 if lane < 131 else 100
        for eq, force in enumerate((WELD, CONNECT)):
            if state.eq_active[eq]:
                values = force.copy()
                if case == 5:
                    values[:] = (5, 2, -3)
                if case == 7:
                    values[3:] = 0
                values *= scale
                if lane == 131 and eq == 0:
                    values[3:] = (-20, 220, 100)
                state.efc_force[state.efc_id == eq] = values
        mujoco.mj_rnePostConstraint(mjm, state)
        states.append(state)
    data = loader.put_data(mjm, states, model, np.float32)
    np.testing.assert_array_equal(data.efc_force[~data.efc_active], 0)
    np.testing.assert_array_equal(data.efc_active.sum(axis=1)[:4], [3, 6, 9, 0])
    fields = tuple(getattr(data, key) for key in frozen.FIELDS)
    expected = np.stack([state.cfrc_ext for state in states])
    return _run('paired', model, fields, expected, anchor=anchor), expected, fields


@pytest.fixture(scope='module')
def paired():
    return _cases('.25 -.5 1')


def test_anchor_only(paired):
    base, _, fields = paired
    moved, _, changed = _cases('-.5 .75 .125')
    for before, after in zip(fields, changed, strict=True):
        np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(moved[:, :, 3:], base[:, :, 3:])
    for body in (2, 3):
        assert not np.array_equal(moved[0, body, :3], base[0, body, :3])
    np.testing.assert_array_equal(moved[1], base[1])


@pytest.mark.parametrize(('lane', 'force'), [(0, CONNECT), (1, WELD[:3]), (5, [5, 2, -3]), (7, WELD[:3])])
def test_world_endpoints(paired, lane, force):
    actual = paired[0][lane]
    np.testing.assert_array_equal(actual[2, 3:], force)
    np.testing.assert_array_equal(actual[3, 3:], -np.asarray(force))
    assert actual[2, :3].any() and actual[3, :3].any()


def test_root_reference_shift(paired):
    base, shifted = paired[0][[2, 4], 2:]
    np.testing.assert_array_equal(shifted[:, 3:], base[:, 3:])
    np.testing.assert_array_equal(shifted[:, :3], base[:, :3] - np.cross(SHIFT, base[:, 3:]))


def test_weld_orientation(paired):
    base, rotated = paired[0][[2, 6], 2:]
    np.testing.assert_array_equal(rotated[:, 3:], base[:, 3:])
    assert np.all(np.any(rotated[:, :3] != base[:, :3], axis=1))


def test_active_reduction_and_tail(paired):
    actual = paired[0]
    np.testing.assert_array_equal(actual[3:131:8], 0)
    np.testing.assert_array_equal(actual[2::8], actual[0::8] + actual[1::8])
    np.testing.assert_array_equal(actual[128:131], 17 * actual[:3])
    np.testing.assert_array_equal(actual[131, 2, :3], 0)
    assert actual[131, 3, :3].any()


@pytest.mark.parametrize('fault', ['swapped_endpoints', 'missing_connect_moment', 'missing_weld_moment'])
def test_reject_fault(paired, fault):
    actual, expected, _ = paired
    wrong = actual[-1:].copy()
    if fault == 'swapped_endpoints':
        wrong[:, [2, 3]] = wrong[:, [3, 2]]
    else:
        isolated = 0 if fault == 'missing_connect_moment' else 7
        wrong[:, 2:, :3] -= 100 * actual[isolated, 2:, :3]
    with pytest.raises(AssertionError, match=r'^cfrc_ext: .+ > .+'):
        frozen.check(wrong, expected[-1:])
