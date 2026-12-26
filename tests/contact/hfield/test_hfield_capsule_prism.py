from copy import copy
from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.contact.hfield.hfield_capsule_pair import hfield_capsule_local_record, hfield_capsule_pair
from tests.contact.hfield.test_hfield_capsule_local_record import _check_contact, _inputs
from tests.contact.hfield.test_hfield_capsule_pair import DEEP, INSIDE, SEPARATED, _scene
from tests.support import compiled


@pytest.fixture
def metrics(monkeypatch):
    from tests.support.mujoco_reference.kernel_compare import metrics
    return metrics


def _flat(angle, case):
    model = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <asset><hfield name="flat" nrow="4" ncol="5" size="2 1.5 .5 .5"/></asset>
      <worldbody><geom type="sphere" size=".1" contype="0" conaffinity="0"/>
        <geom type="hfield" hfield="flat" pos="0 0 1" axisangle="1 0 0 {angle}"/>
        <body><freejoint/><geom type="capsule" size=".1 .15"/></body>
      </worldbody></mujoco>''')
    model.geom_size[2] = model.geom_size[2].astype(np.float32)
    if case == 'shortened':
        model.geom_size[2, 1] = np.nextafter(np.float32(.15), np.float32(0))
    height = .25 + {'up': .001, 'down': -.001}.get(case, 0.)
    refs = []
    for local_center in ((.25, .125, height), (.1, .15, height)):
        ref = mujoco.MjData(model)
        mujoco.mj_kinematics(model, ref)
        ref.qpos[:3] = ref.geom_xpos[1] + ref.geom_xmat[1].reshape(3, 3) @ local_center
        ref.qpos[3:] = model.geom_quat[1]
        mujoco.mj_kinematics(model, ref)
        ref.geom_xpos[:] = ref.geom_xpos.astype(np.float32)
        if case == 'raised':
            ref.geom_xpos[2, 2] = np.nextafter(np.float32(1.25), np.float32(np.inf))
        ref.geom_xmat[:] = ref.geom_xmat.astype(np.float32)
        mujoco.mj_collision(model, ref)
        assert ref.ncon <= 1
        if ref.ncon:
            contact = ref.contact[0]
            local = (contact.pos - ref.geom_xpos[1]) @ ref.geom_xmat[1].reshape(3, 3)
            assert 0 < local[0] < local[1] + .5 < 1
        refs.append(ref)

    counts = [ref.ncon for ref in refs]
    np.testing.assert_array_equal(counts, [int(angle == 0), 1] if case == 'shallow' else [int(case == 'down')] * 2)
    return refs


def _contact(contact):
    return (False, None, None) if contact is None else (True, contact.dist, contact.pos)


@pytest.mark.parametrize('angle,case', [(angle, case) for angle in (0, 75) for case in ('shallow', 'up', 'down')]
                         + [(0, 'raised'), (0, 'shortened')])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_slot12_reference_agreement(angle, case, dtype, metrics):
    refs = _flat(angle, case)
    record = hfield_capsule_local_record(*_inputs(refs, dtype), prism_index=12)
    for env, ref in enumerate(refs):
        if dtype == np.float64:
            assert record.valid[env] == bool(ref.ncon)
        else:
            want = _contact(ref.contact[0] if ref.ncon else None)
            got = record.valid[env], record.dist[env], record.pos[env]
            assert metrics.boundary_bit(ref.model, (1, 2), want, got, 0., 'float32')[0]
        if ref.ncon and record.valid[env]:
            _check_contact(record, env, ref.contact[0], dtype)


def _sample(ref, slot, contact, parallel=False):
    args = _inputs([ref], np.float32)
    record = hfield_capsule_local_record(*args, prism_index=slot)
    field, origin, rotation, center, mat, size, _ = args
    rows, cols = np.subtract(field.hfield_data.shape, 1)
    row, col, tri = np.unravel_index(slot, (rows, cols, 2))
    grid = np.array([(col, row + 1 - tri), (col + tri, row), (col + 1, row + 1)])
    extent = field.hfield_size
    xy = grid.astype('f') * (2 * extent[:2] / np.array([cols, rows], 'f')) - extent[:2]
    heights = field.hfield_data[grid[:, 1], grid[:, 0]] * extent[2]
    prism = np.column_stack((np.tile(xy, (2, 1)), np.r_[np.full(3, -extent[3]), heights]))
    inputs = prism.T, origin[0, :, None], rotation[0], size[:, None], center[0, :, None], mat[0]
    return inputs, ref.model, record, contact, parallel


def _samples():
    for angle in (0, 75):
        for case in ('shallow', 'down', 'up') if angle else ('shallow', 'down', 'up', 'raised', 'shortened'):
            for ref in _flat(angle, case):
                yield _sample(ref, 12, ref.contact[0] if ref.ncon else None)
    for rotated in (False, True):
        pair, refs = _scene([INSIDE, SEPARATED, DEEP], np.float32, rotated=rotated)
        for env, ref in enumerate(refs):
            assert pair.valid[env, 12] == (env != 1)
            assert ref.ncon == pair.valid[env].sum()
            ordinal = pair.valid[env, :12].sum()
            yield _sample(ref, 12, ref.contact[ordinal] if env != 1 else None)

    _, (ref,) = _scene([INSIDE], np.float32)
    ref.model.hfield_data[:] = 0
    ref.geom_xmat[2] = np.eye(3).ravel()
    ref.geom_xpos[2] = (ref.geom_xpos[1] + [.07, .19, .2]).astype('f')
    mujoco.mj_collision(ref.model, ref)
    assert ref.ncon == 2
    yield _sample(ref, 11, ref.contact[0], parallel=True)
    yield _sample(ref, 12, ref.contact[1])

    original, (ref,) = _scene([(.07, .13, .55)], np.float32, crowded=True)
    assert original.valid[0, 151]
    contact = ref.contact[original.valid[0, :151].sum()]
    before = _sample(ref, 151, contact)
    modified = copy(ref.model)
    modified.hfield_data.reshape(14, 18)[:, :6] = .95
    other = mujoco.MjData(modified)
    other.geom_xpos[:] = ref.geom_xpos
    other.geom_xmat[:] = ref.geom_xmat
    mujoco.mj_collision(modified, other)
    assert other.ncon == ref.ncon == 50
    assert [np.count_nonzero(np.all(data.contact.pos == contact.pos, axis=1)) for data in (ref, other)] == [2, 1]
    changed = hfield_capsule_pair(*_inputs([other], np.float32))
    assert not changed.valid[0, 151] and changed.valid.sum() == 50
    after = _sample(other, 151, contact)
    np.testing.assert_array_equal(before[0][0], after[0][0])
    assert before[2].valid[0] and after[2].valid[0]
    yield before
    yield after


def _fields(dist, pos, frame):
    return dict(contact_dist=np.asarray(dist, 'f').reshape(()), contact_pos=np.asarray(pos, 'f').reshape(3),
                contact_frame=np.asarray(frame, 'f').reshape(3, 3))


def _check(metrics, sample, outputs):
    from tests.support import kernel_contract_checks as _testing

    inputs, model, record, contact, parallel = sample
    valid, dist, pos, frame = outputs
    assert valid.dtype == np.int32 and dist.dtype == pos.dtype == frame.dtype == np.float32
    assert valid.item() in (0, 1)
    actual = _fields(dist, pos, frame)
    got = bool(valid.item()), dist.item(), pos.reshape(3)
    errors = np.zeros((2, 3))
    for ref32 in (False, True):
        want = (record.valid[0], record.dist[0], record.pos[0]) if ref32 else _contact(contact)
        assert metrics.boundary_bit(model, (1, 2), want, got, 0., 'kernel', ref32=ref32)[0], ('valid', want, got)
        if want[0] and got[0]:
            expected = _fields(want[1], want[2].copy(), record.frame[0] if ref32 else contact.frame)
            if parallel:
                prism, origin, _, size, center, _ = inputs
                lower = max(center[2, 0] - size[1, 0], origin[2, 0] + prism[2].min())
                upper = min(center[2, 0] + size[1, 0], origin[2, 0] + prism[2].max())
                expected['contact_pos'][2] = np.clip(got[2][2], lower, upper)
            _testing.assert_kernel_fields('narrowphase_hfield_capsule', '*', actual, expected)
            errors[int(ref32)] = [np.max(abs(actual[key] - expected[key])) for key in actual]
    return errors


def _run(metrics, count, folder=None):
    from neuron_sim.contact.hfield import hfield_capsule_prism as _hfield_capsule_prism
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    samples = list(_samples())
    group = (count + 127) // 128
    batch = [samples[index % count % len(samples)] for index in range(128 * group)]
    fields = zip(*(sample[0] for sample in batch), strict=True)
    arrays = [np.stack(field).reshape(128, group, *field[0].shape) for field in fields]
    if folder is None:
        with _testing.simulator_only():
            kernel = _hfield_capsule_prism.build(G=group)
            results = kernel.simulate_batch(*arrays)
    else:
        kernel = _hfield_capsule_prism.build(G=group)
        compiler = compiled.fresh()
        binary, results = compiler.compile_trn2(kernel.function, *arrays, artifacts_dir=str(folder),
                                                simulate_compiled=True)
        assert Path(binary).stat().st_size
    assert kernel.sbuf_peak <= _conv.CAPACITY
    flat = [field.reshape(-1, *field.shape[2:]) for field in results]
    for index, sample in enumerate(batch[:count]):
        _check(metrics, sample, [field[index] for field in flat])


@pytest.mark.simulator
@pytest.mark.parametrize('count', [1, 31, 129])
def test_simulator(metrics, count):
    _run(metrics, count)


@pytest.mark.compiled
@pytest.mark.parametrize('count', [128, 129])
def test_compiled(metrics, count, tmp_path):
    _run(metrics, count, tmp_path)


@pytest.mark.simulator
def test_capacity():
    from neuron_sim.contact.hfield import hfield_capsule_prism as _hfield_capsule_prism
    from neuron_sim.runtime import conv as _conv

    with pytest.raises(_conv.CapacityError):
        _hfield_capsule_prism.build(G=16)


@pytest.mark.simulator
def test_epa_iterations_are_capped(monkeypatch):
    """The EPA polytope holds at most 1000 expansion steps, MuJoCo's EPA cap, as in the sibling cylinder and
    convex pairs.

    A larger ccd_iterations emits the same tiles as 1000. The cap does not keep the polytope inside SBUF: its
    tiles grow by about 0.56 KB per step and lane, so 1000 steps need about 569 KB of a 208 KB partition even
    at G=1, and the emitter refuses them with a CapacityError. The shapes and peaks are therefore compared
    with the capacity check lifted.
    """
    from neuron_sim.contact.hfield import hfield_capsule_prism as _hfield_capsule_prism
    from neuron_sim.runtime import conv as _conv

    def emitted(iterations):
        cx = _conv.Context(1)
        inputs = [cx.temp(*shape) for shape in ((3, 6), (3, 1), (3, 3), (3, 1), (3, 1), (3, 3))]
        _hfield_capsule_prism.emit(cx, *inputs, ccd_iterations=iterations)
        return cx.shapes, cx.peak

    with pytest.raises(_conv.CapacityError):
        emitted(1000)
    monkeypatch.setattr(_conv, 'CAPACITY', 2**30)
    assert emitted(5000) == emitted(1000)
