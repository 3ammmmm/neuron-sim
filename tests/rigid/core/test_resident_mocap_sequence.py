"""Physical left-edge poses compared bitwise with incremental MjData writes."""

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import compiled

STEPS = 3


def case(nenv, hold, count=2):
    bodies = ''.join(f'<body name="gap{num}"/><body name="target{num}" mocap="true"/>'
                     for num in range(count))
    mjm = loader.compile_source(f'<mujoco><worldbody><body name="base"/>{bodies}</worldbody></mujoco>')
    model = loader.put_model(mjm).cast(np.float32)
    ids = tuple(mjm.body(f'target{num}').id for num in reversed(range(count)))
    rng = np.random.default_rng(1395 + nenv)
    shape = (nenv, 1 if hold else STEPS, count)
    pos = rng.normal(size=(*shape, 3)).astype(np.float32)
    quat = rng.normal(size=(*shape, 4))
    quat = (quat / np.linalg.norm(quat, axis=-1, keepdims=True)).astype(np.float32)
    if count:
        pos[0, 0, 0, 0] = -0.0
        quat[0, 0, 0] = (-1., 0., -0., 0.)
    return model, mjm, ids, SimpleNamespace(nenv=nenv, pos_sequence=pos, quat_sequence=quat)


def reference(model, mjm, ids, data, hold, evaluations):
    refs = [mujoco.MjData(mjm) for _ in range(data.nenv)]
    frames = []
    for step in range(STEPS):
        if not hold or step == 0:
            for env, ref in enumerate(refs):
                for column, body in enumerate(ids):
                    address = mjm.body(body).mocapid[0]
                    ref.mocap_pos[address] = data.pos_sequence[env, step, column]
                    ref.mocap_quat[address] = data.quat_sequence[env, step, column]
        entry = loader.put_data(mjm, refs, model, dtype=np.float32)
        frames.append((entry.mocap_pos, entry.mocap_quat))
    return tuple(np.repeat(np.stack(field, axis=1)[:, :, None], evaluations, axis=2)
                 for field in zip(*frames, strict=True))


def check(actual, expected):
    for got, want in zip(actual, expected, strict=True):
        assert got.dtype == want.dtype == np.float32
        np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 128, 129])
@pytest.mark.parametrize('hold', [False, True])
@pytest.mark.parametrize('count,evaluations', [(1, 1), (2, 4)])
def test_block(nenv, hold, count, evaluations):
    from neuron_sim.rigid.core import resident_mocap_sequence as device
    model, mjm, ids, data = case(nenv, hold, count)
    expected = reference(model, mjm, ids, data, hold, evaluations)
    actual = device.simulate(model, data.pos_sequence, data.quat_sequence, STEPS,
                             hold=hold, body_ids=ids, evaluations=evaluations)
    check(actual, expected)


@pytest.mark.simulator
def test_address_order_and_padding():
    from neuron_sim.rigid.core import resident_mocap_sequence as device
    model, mjm, ids, data = case(129, False)
    expected = reference(model, mjm, ids[::-1], data, False, 1)
    program = device.build(model, STEPS, G=2)
    args, = program.batches(data)
    for array in args:
        array.reshape(256, -1)[129:] = np.nan
    outputs = program.simulate_batch(*args)
    check(tuple(out.reshape(256, *want.shape[1:])[:129] for out, want in zip(outputs, expected, strict=True)),
          expected)


@pytest.mark.simulator
@pytest.mark.parametrize('hold', [False, True])
def test_empty_binding(hold):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.rigid.core import resident_mocap_sequence as device
    model, mjm, ids, data = case(7, hold, 0)
    cx = _conv.Context(1)
    device.emit(cx, model, (), 0, hold=hold)
    assert not cx.ops and not cx.fields and not cx.peak
    check(device.simulate(model, data.pos_sequence, data.quat_sequence, STEPS, hold=hold),
          reference(model, mjm, ids, data, hold, 1))


@pytest.mark.simulator
@pytest.mark.parametrize('ids', [(0, 1), (3, 3), (3,), (-1, 3)])
def test_invalid_binding(ids):
    from neuron_sim.rigid.core import resident_mocap_sequence as device
    model, *_ = case(1, False)
    with pytest.raises(ValueError, match='body'):
        device.build(model, STEPS, body_ids=ids)


@pytest.mark.simulator
@pytest.mark.parametrize('hold', [False, True])
def test_no_implicit_hold_or_truncation(hold):
    from neuron_sim.rigid.core import resident_mocap_sequence as device
    model, _, _, data = case(1, not hold)
    with pytest.raises(ValueError, match='sample'):
        device.simulate(model, data.pos_sequence, data.quat_sequence, STEPS, hold=hold)


@pytest.mark.simulator
def test_internal_evaluations_do_not_advance_selection():
    from neuron_sim.rigid.core import resident_mocap_sequence as device
    model, _, ids, _ = case(1, False)
    once, repeated = (device.build(model, STEPS, evaluations=num, body_ids=ids) for num in (1, 4))
    assert once.instructions['Vector'] == repeated.instructions['Vector'] == STEPS * 4
    assert once.sbuf_peak == repeated.sbuf_peak == 4 * 7 * 2 * (STEPS + 1)


@pytest.mark.compiled
@pytest.mark.parametrize('nenv', [1, 7, 128, 129])
@pytest.mark.parametrize('hold', [False, True])
def test_compiled_block(tmp_path, nenv, hold):
    from neuron_sim.rigid.core import resident_mocap_sequence as device
    compiler = compiled.namespace()
    model, mjm, ids, data = case(nenv, hold)
    expected = reference(model, mjm, ids, data, hold, 4)
    program = device.build(model, STEPS, hold=hold, body_ids=ids, evaluations=4)
    assert program.sbuf_peak == 4 * 7 * 2 * (2 if hold else STEPS + 1)
    batches = list(program.batches(data))
    assert len(batches) == (nenv + 127) // 128
    for number, args in enumerate(batches):
        folder = tmp_path / str(number)
        folder.mkdir()
        neff, outputs = compiler['compile_trn2'](program.function, *args, artifacts_dir=str(folder),
                                                 simulate_compiled=True)
        assert Path(neff).stat().st_size > 0
        rows = number * 128 + np.arange(128)
        rows[rows >= nenv] = 0
        check(tuple(out.reshape(128, *want.shape[1:]) for out, want in zip(outputs, expected, strict=True)),
              tuple(want[rows] for want in expected))
