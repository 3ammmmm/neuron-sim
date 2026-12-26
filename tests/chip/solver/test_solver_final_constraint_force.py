from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.solver.core.solver_common import reference as numpy_ref
from tests.support.chip_probe import Probe
from tests.support.segment_chip_measure import metrics

pytestmark = pytest.mark.chip

TOLS = metrics.Tolerances.load()
SEGMENT = 'solve_newton@training'
SIZES = (1, 7, 129)
ROWS = np.arange(12)
CYCLE = np.array([1, 2, 0, 5, 3, 4, 8, 9, 10, 11, 6, 7])
ORDERS = {'original': ROWS, 'cycle': CYCLE, 'reverse_cycle': np.argsort(CYCLE)}
WIDTH = dict(efc_force=12, active=12, qfrc_constraint=3, gauss=1, cost=1, h=1)


def build():
    from neuron_sim.runtime import device as _device
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.solver.core import solver_final_constraint_force as product

    assert Path('/dev/neuron0').is_char_device()
    _device._runtime()
    axes = ('1 0 0', '0 1 0', '0 0 1')
    position = (-1.015625, 1.03125, -1.0625)
    impedance = ('0.9 0.95 0.001', '0.75 0.875 0.001', '0.8 0.9 0.001')
    joints = ''.join(f'<joint name="j{index}" type="slide" axis="{axis}" range="-1 1" '
                     f'solimpfriction="{impedance[index]}" solimplimit="{impedance[index]}" '
                     f'frictionloss="{128 * (index + 1)}"/>' for index, axis in enumerate(axes))
    rules = ''.join(f'<joint joint1="j{index}" solimp="{impedance[index]}" polycoef="{value} 0 0 0 0"/>'
                    for index, value in enumerate(position))
    mjm = mujoco.MjModel.from_xml_string(f'''
        <mujoco><option gravity="0 0 0"/><worldbody><body>{joints}
        <geom size=".1" mass="1"/></body></worldbody><equality>{rules}</equality></mujoco>''')
    source = mujoco.MjData(mjm)
    source.qpos[:] = position
    mujoco.mj_forward(mjm, source)
    model = loader.put_model(mjm).cast(np.float32)
    probes = dict(update=Probe(_solver.build(model, G=1, update_only=True)), product=Probe(product.build(model)))
    return mjm, source, model, probes


def execute(probe, frame, widths):
    from neuron_sim.runtime import device as _device

    _, reads, writes = probe.executable
    assert set(reads.values()) == frame.keys() and set(writes.values()) == widths.keys()
    count = len(frame['efc_J'])
    state = _device.DeviceData(count, np.float32, {}, {}, {})
    for name, values in frame.items():
        state.fields[name] = (values.shape[1:], values.dtype)
        batches = state.tensors[name] = []
        for start in range(0, count, 128):
            indices = start + np.arange(128)
            indices[indices >= count] = 0
            batches.append(_device._upload_batch(values[indices], name, None))
    for name, width in widths.items():
        dtype = np.dtype(np.int32 if name == 'active' else np.float32)
        state.fields[name] = ((width,), dtype)
        sentinel = np.full((128, width), -98765, dtype)
        state.tensors[name] = [_device._upload_batch(sentinel, name, None) for _ in range(0, count, 128)]
    events = []
    _device._launch(probe, state, probe.kernel, events)
    assert state.written == widths.keys() and all(event['executed'] == 'chip' for event in events)
    assert sum(event['nenv'] for event in events) == count
    result = {name: _device.read_field(state, name) for name in widths}
    return {name: value[:, 0] if widths[name] == 1 else value for name, value in result.items()}, [
        [event['nenv'], event['seconds']] for event in events]


def check(name, got, want):
    if name in ('active', 'h'):
        np.testing.assert_array_equal(got, want, err_msg=name)
        return 0.
    field = 'solver_cost' if name in ('cost', 'row_cost', 'gauss') else name
    result = metrics.check_array(field, got, want, *TOLS.lookup(SEGMENT, field, 'chip'), np.float32)
    assert result.ok, result.line()
    if name in ('qfrc_constraint', 'efc_force'):
        np.testing.assert_array_equal(np.sign(got), np.sign(want), err_msg=name)
    return float(result.err)


def snapshot(hardware, count):
    mjm, source, model, _ = hardware
    data = loader.put_data(mjm, [source] * count, model, np.float32)
    np.testing.assert_array_equal(np.flatnonzero(data.efc_active[0]), [0, 1, 2, 3, 4, 5, 6, 9, 10])
    np.testing.assert_array_equal(data.efc_J[0, data.efc_active[0]], source.efc_J.reshape(-1, 3))
    for group in ([0, 1, 2], [3, 4, 5], [6, 9, 10]):
        assert np.unique(data.efc_D[0, group]).size == 3
    np.testing.assert_array_equal(data.M, 1)
    assert not data.qacc_smooth.any() and not data.qfrc_smooth.any()
    env = np.arange(count)[:, None]
    speed = np.array([8, -64, 256], np.float32)[(env + np.arange(3)) % 3]
    qacc = speed * np.where(env % 2, -1., 1.).astype(np.float32)
    qacc *= 1 + (env // 6).astype(np.float32) / 128
    if count >= 7:
        weight = data.efc_D[5]
        balance = (weight[6] * data.efc_aref[5, 6] - data.efc_frictionloss[5, 3]) / (weight[0] + weight[6])
        qacc[5, 0] = balance + 0.125
        qacc[6] = 0
    jar = np.einsum('erv,ev->er', data.efc_J, qacc) - data.efc_aref
    frame = dict(efc_J=data.efc_J, efc_D=data.efc_D, efc_active=data.efc_active,
                 efc_frictionloss=data.efc_frictionloss, Jaref=jar, qacc=qacc, Ma=qacc,
                 qacc_smooth=data.qacc_smooth, qfrc_smooth=data.qfrc_smooth)
    return data, frame


def reference(frame):
    residual = frame['Jaref'].astype(np.float64)
    weight = frame['efc_D'].astype(np.float64)
    loss = frame['efc_frictionloss'].astype(np.float64)
    enabled = frame['efc_active']
    free = -weight * residual
    force = free.copy()
    force[:, 3:6] = np.clip(free[:, 3:6], -loss[:, 3:6], loss[:, 3:6])
    force[:, 6:] = np.maximum(free[:, 6:], 0)
    force[~enabled] = 0
    active = enabled.copy()
    active[:, 3:6] &= abs(free[:, 3:6]) < loss[:, 3:6]
    active[:, 6:] &= residual[:, 6:] < 0
    penalty = -force * residual - 0.5 * force**2 / np.where(enabled, weight, 1.)
    gauss = 0.5 * (frame['qacc'].astype(np.float64)**2).sum(axis=1)
    return dict(efc_force=force, active=active, row_cost=penalty, cost=gauss + penalty.sum(axis=1),
                gauss=gauss, h=np.zeros_like(gauss), qfrc_constraint=(frame['efc_J'] * force[..., None]).sum(axis=1))


def permute(frame, order, fault=None):
    moved = frame.copy()
    if fault != 'parameters_only':
        moved['efc_J'] = frame['efc_J'][:, order]
    if fault != 'jacobian_only':
        for name in ('efc_D', 'efc_active', 'efc_frictionloss', 'Jaref'):
            moved[name] = frame[name][:, order]
    return moved


def run(hardware, count, order):
    _, _, model, probes = hardware
    data, frame = snapshot(hardware, count)
    inverse = np.argsort(order)
    np.testing.assert_array_equal(order[inverse], ROWS)
    np.testing.assert_array_equal(data.efc_type[:, order], data.efc_type)
    np.testing.assert_array_equal(order[6:].reshape(-1, 2) % 2, [[0, 1]] * 3)
    np.testing.assert_array_equal(order[6::2] + 1, order[7::2])
    moved = permute(frame, order)
    expected = reference(frame)
    records, singles = [], []
    for slot in (None, *range(len(order))):
        mask = moved['efc_active'] if slot is None else moved['efc_active'] & (ROWS == slot)
        got, launches = execute(probes['update'], dict(moved, efc_active=mask), WIDTH)
        for name in ('efc_force', 'active'):
            got[name] = got[name][:, inverse]
        enabled = mask[:, inverse]
        context = numpy_ref.init_context(model, data.replace(efc_active=enabled), frame['qacc'])
        errors = {name: check(name, got[name], getattr(context, name)) for name in WIDTH}
        target = expected if slot is None else reference(dict(frame, efc_active=enabled))
        independent = {name: check(name, got[name], target[name]) for name in WIDTH}
        np.testing.assert_array_equal(got['efc_force'][~enabled], 0)
        inputs = dict(efc_J=frame['efc_J'], efc_active=enabled, efc_force=got['efc_force'])
        rebuilt, products = execute(probes['product'], inputs, dict(qfrc_constraint=3))
        qfrc = rebuilt['qfrc_constraint']
        product_error = check('qfrc_constraint', qfrc, target['qfrc_constraint'])
        check('qfrc_constraint', got['qfrc_constraint'], qfrc)
        np.testing.assert_array_equal(got['qfrc_constraint'], qfrc)
        records.append(dict(slot=slot, update=launches, product=products, numpy_ref=errors,
                            independent=independent, product_error=product_error))
        if slot is None:
            full = got
        else:
            singles.append(got)
    for name in ('efc_force', 'active', 'qfrc_constraint'):
        check(name, np.stack([item[name] for item in singles]).sum(axis=0), full[name])
    row_cost = np.stack([item['cost'] - item['gauss'] for item in singles], axis=1)[:, inverse]
    row_error = check('row_cost', row_cost, expected['row_cost'])
    sum_error = check('cost', full['gauss'] + row_cost.sum(axis=1), full['cost'])
    full['row_cost'] = row_cost
    return full, dict(count=count, order=order.tolist(), row_error=row_error, sum_error=sum_error, records=records,
                      first={name: value[0].tolist() for name, value in full.items()})


@pytest.fixture(scope='module')
def hardware():
    return build()


@pytest.fixture(scope='module', params=SIZES)
def history(hardware, request):
    return {name: run(hardware, request.param, order)[0] for name, order in ORDERS.items()}


@pytest.mark.parametrize('name', ['cycle', 'reverse_cycle'])
def test_joint_recovery(history, name):
    for field, original in history['original'].items():
        check(field, history[name][field], original)
        if field != 'cost':
            np.testing.assert_array_equal(history[name][field], original, err_msg=field)


def test_single_row_response(history):
    got = history['cycle']
    assert got['active'][:, :3].all()
    assert got['active'][:, 3:6].any() and not got['active'][:, 3:6].all()
    assert got['active'][:, 6:].any() and not got['active'][:, [6, 9, 10]].all()
    np.testing.assert_array_equal(got['row_cost'] > 0, got['efc_force'] != 0)
    with pytest.raises(AssertionError, match='solver_cost'):
        check('row_cost', got['row_cost'][:, CYCLE], history['original']['row_cost'])


def partial_permutation(hardware, fault):
    _, frame = snapshot(hardware, 7)
    got, launches = execute(hardware[-1]['update'], permute(frame, CYCLE, fault), WIDTH)
    want = reference(frame)
    field = 'qfrc_constraint'
    result = metrics.check_array(field, got[field], want[field], *TOLS.lookup(SEGMENT, field, 'chip'), np.float32)
    assert np.isfinite(got[field]).all() and result.err > result.tol, result.line()
    with pytest.raises(AssertionError, match='efc_force'):
        force = got['efc_force'][:, np.argsort(CYCLE)] if fault == 'jacobian_only' else got['efc_force']
        check('efc_force', force, want['efc_force'])
    return dict(update=launches, qfrc_scaled=result.err, tolerance=result.tol)


@pytest.mark.parametrize('fault', ['jacobian_only', 'parameters_only'])
def test_reject_partial_permutation(hardware, fault):
    partial_permutation(hardware, fault)
