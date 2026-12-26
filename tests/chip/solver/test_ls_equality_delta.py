"""Run the line-search mass-cost and score-sum ports on trn2."""

from types import SimpleNamespace

import numpy as np
import pytest

from tests.support import fixtures as testing
from neuron_sim.solver.linesearch.equality_search_delta import equality_search_delta
from neuron_sim.solver.linesearch.search_delta_sum import search_delta_sum
from neuron_sim.solver.linesearch.search_limit_delta import limit_delta
from neuron_sim.solver.linesearch.search_mass_delta import search_mass_delta
from neuron_sim.primitives.support.reference import full_m
from neuron_sim.types import Model, Option
from tests.support.chip_probe import Probe
from tests.solver.linesearch import test_linesearch_mass_cost_replay as mass_packet
from tests.solver.linesearch import test_linesearch_score_sum_replay as score_packet

pytestmark = pytest.mark.chip

CASES = {'negative': 1, 'positive': 1, 'cancel': 1, 'zero': 7, 'mixed': 7, 'inactive': 7, 'tail': 129}


def mixed_rows():
    import nki
    import nki.isa as nisa
    import nki.language as nl

    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.linesearch import ls_equality_delta as _ls_equality_delta
    from neuron_sim.solver.newton import ls_limit_delta as _ls_limit_delta

    context = _conv.Context(1)
    columns = [context.temp(2, 1) for _ in range(3)]
    step = context.temp(1, 1)
    result = context.temp(2, 1)
    for index, emit in enumerate((_ls_equality_delta.emit, _ls_limit_delta.emit)):
        delta = emit(context, *(column.rows(index, 1) for column in columns), step)
        context.issue('copy', result.rows(index, 1), delta)
        context.release(delta)
    shapes, operations, output = tuple(context.shapes), tuple(context.ops), result.slot
    context.instructions['DMA'] += 5

    @nki.jit
    def kernel(Jaref, Jv, efc_D, alpha):
        slots = [nl.ndarray(shape, nl.float32, buffer=nl.sbuf) for shape in shapes]
        for index, source in enumerate((Jaref, Jv, efc_D, alpha)):
            nisa.dma_copy(dst=slots[index], src=source)
        _conv.execute_ops(slots, operations)
        rows = nl.ndarray(shapes[output], nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=rows, src=slots[output])
        return rows

    return _conv.Kernel('mixed_rows', ('Jaref', 'Jv', 'efc_D', 'alpha'), ('row_delta',), 1,
                        context.instructions, context.peak, kernel, shapes[:4])


def prepare(folder):
    from neuron_sim.solver.linesearch import linesearch_delta_sum as _linesearch_delta_sum
    from neuron_sim.solver.linesearch import ls_mass_delta as _ls_mass_delta

    path = folder / 'mass.npz'
    mass_packet.freeze(path, 1)
    with np.load(path) as packet:
        model = Model(opt=Option(), sizes={'nv': packet['search'].shape[1], 'nC': packet['M'].shape[1]},
                      arrays={key: packet[key] for key in mass_packet.CSR}, stat={}, dtype=np.float32)
    return SimpleNamespace(model=model, mass=Probe(_ls_mass_delta.build(model)), rows=Probe(mixed_rows()),
                           score=Probe(_linesearch_delta_sum._build(2, 1)))


@pytest.fixture(scope='module')
def probes(tmp_path_factory):
    return prepare(tmp_path_factory.mktemp('candidate'))


def launch(probe, **fields):
    from neuron_sim.runtime import device as _device

    kernel = probe.kernel
    count = len(next(iter(fields.values())))
    assert all(len(field) == count for field in fields.values())
    state = _device.DeviceData(count, np.float32, {}, {}, {})
    batches = list(kernel.batches(SimpleNamespace(nenv=count, **fields)))
    for name, inputs in zip(kernel.reads, zip(*batches, strict=True), strict=True):
        state.fields[name] = (inputs[0].shape[1:], inputs[0].dtype)
        state.tensors[name] = [_device._upload_batch(array, name, None) for array in inputs]
    output, = kernel.writes
    shape, = probe.shapes
    state.fields[output] = (shape[1:], np.dtype(np.float32))
    state.tensors[output] = [None] * len(batches)
    events = []
    _device._launch(probe, state, kernel, events)
    assert len(events) == (count + 127) // 128 and all(event['executed'] == 'chip' for event in events)
    actual = _device.read_field(state, output).reshape(count, shape[2])
    assert actual.dtype == np.float32 and np.isfinite(actual).all()
    return actual[:, 0] if shape[2] == 1 else actual


def check_score(probes, mass, rows, active, expected):
    total = launch(probes.score, mass_delta=mass, row_delta=rows, efc_active=active)
    np.testing.assert_array_equal(total, expected, strict=True, err_msg='candidate delta_sum')
    return total


def frozen_score(probes, folder, change):
    path = folder / 'score.npz'
    expected = score_packet.freeze(path, 129, change)
    with np.load(path) as packet:
        mass, rows, active = (packet[name].reshape(-1, packet[name].shape[2])[:129]
                              for name in probes.score.kernel.reads)
    actual = check_score(probes, mass[:, 0], rows, active, expected)
    return {'tail': actual[-1].item(), 'max_abs_error': abs(actual - expected).max().item()}


def candidate(probes, folder, case, fault=None):
    from tests.support import kernel_contract_checks as _testing

    count = CASES[case]
    path = folder / 'trial.npz'
    mass_packet.freeze(path, count)
    with np.load(path) as packet:
        for key in mass_packet.CSR:
            np.testing.assert_array_equal(packet[key], getattr(probes.model, key))
        matrix, offset, search, alpha = (packet[name] for name in mass_packet.PORTS)
    if case in ('positive', 'cancel'):
        alpha *= -1
    if case == 'zero':
        alpha.fill(0)
    dense = full_m(probes.model, SimpleNamespace(nenv=count, M=matrix))
    inputs = dict(M=matrix, offset=offset, search=search)
    mass = launch(probes.mass, **inputs, alpha=alpha)
    opposite = launch(probes.mass, **inputs, alpha=-alpha)
    reference = search_mass_delta(dense, offset, search, alpha)
    reverse = search_mass_delta(dense, offset, search, -alpha)
    direction = search.astype(np.float64) * alpha[:, None]
    product = np.einsum('eij,ej->ei', dense, direction)
    linear = (offset * product).sum(axis=1)
    quadratic = .5 * (direction * product).sum(axis=1)
    for actual, numpy_ref, exact in ((mass, reference, linear + quadratic), (opposite, reverse, quadratic - linear)):
        _testing.assert_kernel_fields(mass_packet.SEGMENT, '*', {'solver_cost': actual}, {'solver_cost': numpy_ref})
        testing.assert_fields({'solver_cost': actual}, {'solver_cost': exact}, mass_packet.SEGMENT, dtype=np.float32)

    start = np.tile(np.array([192, -16], np.float32), (count, 1))
    rate = search[:, ::-1].copy()
    weight = np.tile(np.array([8, 2], np.float32), (count, 1))
    if case == 'cancel':
        weight[:] = (6, .375)
    rows = launch(probes.rows, Jaref=start, Jv=rate, efc_D=weight, alpha=alpha)
    row_ref = np.column_stack([evaluate(start[:, index], rate[:, index], weight[:, index], alpha)
                               for index, evaluate in enumerate((equality_search_delta, limit_delta))])
    index = np.arange(count)
    active = np.column_stack((index % 3 != 1, index % 3 != 2))
    if case == 'inactive':
        active.fill(False)
    expected = search_delta_sum(reference, row_ref, active)
    initial_mass = .5 * np.einsum('ei,eij,ej->e', offset, dense, offset)
    initial_rows = .5 * weight * start**2
    initial = initial_mass + np.sum(initial_rows, axis=1, where=active)
    assert np.all(initial > 0) and np.all(expected != initial + expected)
    if case == 'cancel':
        assert reference[0] < 0 and expected[0] == 0
    if case in ('positive', 'negative'):
        assert reference[0] * row_ref[0].sum() < 0
    if case == 'zero':
        assert not np.any(expected) and np.all(offset != 0) and np.all(start != 0)
    if case == 'tail':
        assert expected[-1] != expected[0] and expected[-1] != expected[-2]
    wrong_mass = {'other-step': opposite, 'no-mass': np.zeros_like(mass), 'absolute': initial_mass + mass}
    supplied = wrong_mass.get(fault, mass)
    if fault == 'other-rows':
        rows = launch(probes.rows, Jaref=start, Jv=rate, efc_D=weight, alpha=-alpha)
    total = check_score(probes, supplied, rows, active, expected)
    fields = {'mass': (mass, reference), 'opposite_mass': (opposite, reverse),
              'linear': ((mass - opposite) / 2, linear), 'quadratic': ((mass + opposite) / 2, quadratic),
              'equality': (rows[:, 0], row_ref[:, 0]), 'limit': (rows[:, 1], row_ref[:, 1]), 'total': (total, expected)}
    errors = {}
    for name, (actual, wanted) in fields.items():
        np.testing.assert_array_equal(actual, wanted, err_msg=name)
        errors[name] = abs(actual - wanted).max().item()
    samples = [dict(env=env, alpha=alpha[env].item(), active=active[env].tolist(), start_cost=initial[env].item(),
                    **{name: values[0][env].item() for name, values in fields.items()})
               for env in sorted({*range(min(3, count)), count - 1})]
    return dict(nenv=count, max_abs_error=errors, samples=samples)


CHANGES = ('base', 'mass', 'masked-row')


@pytest.mark.parametrize('change', CHANGES)
def test_frozen_score(probes, tmp_path, change):
    frozen_score(probes, tmp_path, change)


@pytest.mark.parametrize('case', CASES)
def test_candidate(probes, tmp_path, case):
    candidate(probes, tmp_path, case)


@pytest.mark.parametrize('fault', ['other-step', 'other-rows', 'no-mass', 'absolute'])
def test_reject_wrong_score(probes, tmp_path, fault):
    with pytest.raises(AssertionError, match='candidate delta_sum'):
        candidate(probes, tmp_path, 'tail', fault)
