import json
from collections import Counter
from copy import copy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.constraint.core.constraint_assemble import reference as numpy_ref
from neuron_sim.constraint.core.constraint_assemble import reference as reference_rows
from neuron_sim.contact.core.contact_assemble import reference as reference_contacts
from neuron_sim.solver.core.solver_common import reference as solver_ref
from neuron_sim.constraint.core.constraint_assemble import reference as assembly_ref
from tests.support.chip_probe import ENGINES, SIZES, Probe
from tests.constraint.core.test_constraint_assemble import FIELDS, _inputs, _model
from tests.constraint.core.test_constraint_assemble import _compare
from tests.solver.core.test_matvec_te import baseline, expected
from tests.primitives.test_matvec import compare, fixture, reference, samples
from tests.constraint.core.test_resident_contact_gap_activation import PAIRS, _scene
from tests.support.cases.cases import CASES, rebuild
from tests.support import segment_chip_measure as chip_measure
from tests.support.segment_chip_measure import harness_path, metrics, mjref, segments

pytestmark = pytest.mark.chip

SEGMENT = 'constraint_assemble'
MODELS = ('humanoid', 'boxstack', 'quadratic_frictionloss', 'constraints', 'tendon', 'sensor')
NAMES = ('_matvec', 'jv', 'jtf_pretransposed', '_matvec_te', SEGMENT)
CHIP_DAY = dict(source='nki-kernel-guide 14.8, ns/environment, 128 environments',
                jv=115, jtf_pretransposed=115, packed_jv=110,
                comparison='Standalone timings include blocking launch and HBM traffic, not isolated math.')


def compile_probe(kernel):
    before = kernel.sbuf_peak
    probe = Probe(kernel)
    probe.stats['precompile_sbuf_bytes_per_partition'] = before
    probe.stats['declaration_basis'] = 'unchanged' if before == kernel.sbuf_peak else 'post_allocation'
    return probe


def bind(probe, inputs):
    from neuron_sim.runtime import device as _device
    from tests.support import kernel_contract_checks as _testing

    kernel = probe.kernel
    group = kernel.G
    size = len(inputs[0])
    assert size % 128 == 0
    # Inputs are partition rows (size, G, ...); partition p holds environments p * G .. p * G + G - 1, so
    # with G > 1 they are staged as size * G environment rows under envs_per_partition=G and Probe.read
    # restores the partition rows. Probe.read leaves a G = 1 state as staged, so there the G axis stays in
    # the field shape (as Probe.bind stages it) and reads come back as (size, 1, ...).
    state = _device.DeviceData(size * group, np.float32, {}, {}, {}, envs_per_partition=group)
    axis = 2 if group > 1 else 1
    for name, array in zip(kernel.reads, inputs, strict=True):
        assert array.shape[1] == group, (name, array.shape)
        rows = array.reshape(size * group, *array.shape[axis:])
        state.fields[name] = (rows.shape[1:], rows.dtype)
        state.tensors[name] = [_device._upload_batch(batch, name, None) for batch in np.split(rows, size // 128)]
    for name, shape in zip(kernel.writes, probe.shapes, strict=True):
        assert shape[:2] == (128, group), (name, shape)
        state.fields[name] = (shape[axis:], np.dtype('f'))
        state.tensors[name] = [None] * (size // 128)
    probe.view = _testing.resident_view(probe, state)


def repeat(probe):
    probe.launch()
    first = probe.read()
    probe.launch()
    for left, right in zip(first, probe.read(), strict=True):
        assert np.isfinite(left).all()
        assert left.tobytes() == right.tobytes()
    return first


def products(name, size, dofs=27, rows=256, group=1, cached=True):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.primitives import matvec as _matvec
    from neuron_sim.solver.core import matvec_te as _matvec_te

    model = fixture(dofs, rows)
    combined = _matvec.build(model, group, cache_transpose=cached)
    batches = [samples(combined, 100 + rows + index) for index in range(size // 128)]
    inputs = tuple(np.concatenate(values) for values in zip(*batches, strict=True))
    kernel = combined
    if name == '_matvec':
        double = reference(model, inputs)
        single = reference(model, inputs, np.float32)
    else:
        if name == 'jtf_pretransposed':
            inputs = (inputs[0].swapaxes(-1, -2).copy(), inputs[2])
            rows, dofs = dofs, rows
        else:
            inputs = inputs[:2]
        if name == '_matvec_te':
            kernel = _matvec_te.build(model, group)
        else:
            function, cx = baseline(dofs, rows, group)
            kernel = _conv.Kernel(name, ('matrix', 'vector'), ('result',), group, cx.instructions, cx.slot_bytes,
                                  function, tuple(cx.shapes[:2]))
        double = (expected(*inputs),)
        single = ((np.einsum('...ij,...jk->...ik', *inputs), double[0][1]),)
    probe = compile_probe(kernel)
    bind(probe, inputs)
    actual = repeat(probe)
    probe.stats.update(error_vs_float64=float(compare(actual, double)), error_vs_float32=float(compare(actual, single)))
    return probe


def assembled(model, data):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.core.constraint_assemble import kernel as constraint_assemble

    probe = compile_probe(constraint_assemble.build(model))
    probe.view = _testing.resident_view(model, data)
    probe.view.write(qvel=data.qvel)
    outputs = dict(zip(probe.kernel.writes, repeat(probe), strict=True))
    assert set(probe.executable[2].values()) == set(numpy_ref.BINDING.writes) == set(outputs)
    assert probe.view._data.written == set(outputs) | {'qvel'}
    assert outputs['efc_active'].any()
    return probe, outputs


def assembly(size):
    from tests.support import kernel_contract_checks as _testing

    model, data = _testing.fixture(SEGMENT, 'humanoid', size, 42)
    probe, outputs = assembled(model, data)
    expected = numpy_ref.run(model, data)
    _compare(SEGMENT, 'humanoid', outputs, {name: getattr(expected, name) for name in outputs})
    return probe


def resources(probe):
    stats = probe.stats
    assert stats['build_sbuf_bytes_per_partition'] == probe.kernel.sbuf_peak
    check_record(stats)
    return stats


def check_record(run):
    from neuron_sim.runtime import conv as _conv

    estimate = run['precompile_sbuf_bytes_per_partition']
    declared = run['build_sbuf_bytes_per_partition']
    allocated = run['sbuf_bytes_per_partition']
    assert all(type(value) is int and 0 < value <= _conv.CAPACITY for value in (estimate, declared, allocated))
    assert allocated <= declared
    if estimate == declared:
        assert run['declaration_basis'] == 'unchanged'
    else:
        assert run['declaration_basis'] == 'post_allocation' and declared == allocated
    counts = run['instructions']
    assert set(counts) == set(ENGINES.values())
    assert all(type(count) is int and count >= 0 for count in counts.values())
    assert counts['Vector'] > 0 and counts['DMA'] > 0


def exercise(name, size, fixed=None):
    from neuron_sim.runtime import device as _device

    probe = assembly(size) if name == SEGMENT else products(name, size)
    stats = resources(probe)
    if fixed is not None:
        probe.launch()
        steps = []
        for _ in range(1000 // (size // 128)):
            events = []
            _device._launch(probe, probe.view._data, probe.kernel, events)
            assert all(event['executed'] == 'chip' and event['kernel'] == name and event['nenv'] == 128
                       for event in events)
            steps.append([event['seconds'] * 1e6 for event in events])
        batches = len(steps[0])
        assert batches == size // 128
        times = [duration for step in steps for duration in step]
        assert len(times) == 1000 and all(len(step) == batches for step in steps)
        launch = median(times)
        stats.update(kernel=name, model='humanoid' if name == SEGMENT else 'matrix_256x27', nenv=size,
                     repeats=len(steps), batch_us=steps, launches=len(times), launches_per_step=batches,
                     median_launch_us=launch, fixed_us=fixed, fixed_fraction=fixed / launch,
                     us_per_env_step=median(map(sum, steps)) / size)
    return stats


def check_timing(run, name, size):
    assert run['kernel'] == name and run['nenv'] == size
    assert run['model'] == ('humanoid' if name == SEGMENT else 'matrix_256x27')
    steps = run['batch_us']
    assert len(steps) == run['repeats']
    assert all(len(step) == run['launches_per_step'] == size // 128 for step in steps)
    times = [duration for step in steps for duration in step]
    assert type(run['launches']) is int and run['launches'] == len(times) == 1000
    assert all(np.isfinite(value) and value > 0 for value in times)
    assert run['median_launch_us'] == median(times)
    assert run['fixed_fraction'] == run['fixed_us'] / median(times)
    assert run['us_per_env_step'] == median(map(sum, steps)) / size


def _contact_step_measurements(runs):
    return {size: values['us_per_env_step'] for size, values in runs.items()
            if values['launches'] > 0 and 0 < values['us_per_env_step'] < float('inf')}


def _step_coverage_timings(report, name):
    if 'models' in report:
        return {model: data['kernels'][name] for model, data in report['models'].items() if name in data['kernels']}
    if 'runs' in report:
        return report['runs']
    kernels = report['kernels']
    if 'model' in report:
        return {report['model']: kernels[name]}
    if report.get('segment') == name:
        return kernels
    return kernels.get(name, {key.split('/', 1)[1]: value for key, value in kernels.items()
                              if key.startswith(name + '/')})


def _step_coverage_measurements(report, segments):
    items = report.get('measurements', report.get('measurement', {}))
    if 'segment' in items:
        items = {items['segment']: items}
    for name in sorted(segments.intersection(items)):
        item = items[name]
        sizes = []
        for model, data in sorted(_step_coverage_timings(report, name).items()):
            runs = _contact_step_measurements(data.get('runs', data))
            if runs:
                sizes.append(f"{model} ({'/'.join(sorted(runs, key=int))})")
        models = ', '.join(sorted(item['chip'].get(name, {}))) or '—'
        yield name, f"{models} (nenv={item['nenv']}, seed={item['seed']})", ', '.join(sizes) or '—'


def check_coverage(report):
    measurement = report['measurement']
    assert measurement['segment'] == SEGMENT
    assert (measurement['nenv'], measurement['seed']) == (128, 0)
    assert set(measurement['chip'][SEGMENT]) == set(MODELS)
    segment = chip_measure.reference_segment(SEGMENT)
    planned = Counter((model, Path(plan['xml']).name, plan['variant']) for model in MODELS
                      for plan in chip_measure.plans(segment, model, 128, 0))
    cases = measurement['cases']
    assert Counter((case['model'], case['xml'], case['variant']) for case in cases) == planned
    assert all(case['status'] == 'measured' and case['key'] == SEGMENT for case in cases)
    timings = _step_coverage_timings(report, SEGMENT)
    assert set(timings) == {'humanoid'}
    runs = timings['humanoid']
    assert set(runs) == set(map(str, SIZES))
    for size in SIZES:
        check_timing(runs[str(size)], SEGMENT, size)
    assert set(_contact_step_measurements(runs)) == set(runs)
    entry, = _step_coverage_measurements(report, set(NAMES))
    assert entry[0] == SEGMENT and entry[2] == 'humanoid (128/1024)'


def test_empty():
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.constraint.core.constraint_assemble import kernel as constraint_assemble

    model, data = _testing.fixture(SEGMENT, 'tendon', 129, 42)
    kernel = constraint_assemble.build(model)
    data = data.replace(time=np.arange(data.time.size, dtype='f').reshape(data.time.shape))
    actual = _testing._outputs(model, data, kernel, device='trn')
    assert all(not array.size for array in actual.values())
    probe = Probe(kernel)
    probe.view = _testing.resident_view(model, data)
    assert kernel.input_names == kernel.output_names == ('time',)
    assert tuple(probe.executable[1].values()) == tuple(probe.executable[2].values()) == ('time',)
    # Every field the kernel writes is empty, so the device launches nothing (as ``conv.Kernel.idle`` on the
    # simulator) and ``time`` keeps what was written.
    from neuron_sim.runtime import device as _device

    for offset in (0., 17.):
        probe.view.write(time=data.time + offset)
        launches = []
        _device._launch(probe, probe.view._data, kernel, launches)
        assert launches == []
        assert probe.view._data.written == {'time'}
        np.testing.assert_array_equal(probe.view.read('time')['time'], data.time + offset)


@pytest.mark.parametrize('kind', ['connect', 'weld'])
@pytest.mark.parametrize('sites', [False, True])
def test_quadratic(kind, sites):
    from tests.support import kernel_contract_checks as _testing

    raw = _model(kind, sites)
    model = loader.put_model(raw)
    data = _inputs(raw, model, [0., 1., -1., 2., -2.])
    _, outputs = assembled(model, data)
    expected = numpy_ref.run(model, data)
    _testing.assert_kernel_fields(SEGMENT, '*', outputs, {name: getattr(expected, name) for name in FIELDS})
    zero, plus, minus, fast, reverse = outputs['efc_aref']
    even = (plus + minus) * .5 - zero
    assert even.any()
    testing.assert_fields({'efc_aref': (fast + reverse) * .5 - zero}, {'efc_aref': 4 * even},
                          SEGMENT, '*', np.float32)


def public_build(module, order):
    model = loader.put_model(testing.model('humanoid'))
    results = []
    for group in order:
        kernel = module.build(model, G=group)
        assert kernel.G == group and all(shape[1] == group for shape in kernel.shapes)
        stats = resources(compile_probe(kernel))
        results.append(dict(G=group, **stats))
    return results


@pytest.mark.parametrize('dofs,rows,group', [(1, 1, 1), (1, 11, 4), (5, 1, 1), (6, 13, 2), (27, 256, 1)])
def test_transpose(dofs, rows, group):
    direct = products('_matvec', 128, dofs, rows, group, False)
    cached = products('_matvec', 128, dofs, rows, group)
    np.testing.assert_array_equal(direct.read()[1], cached.read()[1])


@pytest.mark.parametrize('dofs,rows,group', [(6, 13, 4), (27, 256, 1), (48, 1, 1)])
def test_packs(dofs, rows, group):
    from neuron_sim.primitives import matvec as _matvec

    packed = products('_matvec_te', 128, dofs, rows, group)
    vector = products('jv', 128, dofs, rows, group)
    inputs = samples(_matvec.build(fixture(dofs, rows), group), 100 + rows)[:2]
    compare(packed.read(), ((vector.read()[0], expected(*inputs)[1]),))


@pytest.mark.parametrize('module,dofs', [('_matvec', 4), ('_matvec_te', 6)])
def test_padding(module, dofs):
    from neuron_sim.primitives import matvec as _matvec
    from neuron_sim.solver.core import matvec_te as _matvec_te

    module = {'_matvec': _matvec, '_matvec_te': _matvec_te}[module]
    model = fixture(dofs, 9)
    kernel = module.build(model)
    probe = Probe(kernel)
    for size in (1, 7, 129):
        batches = [samples(kernel, 21 + index) for index in range((size + 127) // 128)]
        inputs = tuple(np.concatenate(values) for values in zip(*batches, strict=True))
        bind(probe, inputs)
        actual = tuple(value[:size] for value in repeat(probe))
        valid = tuple(value[:size] for value in inputs)
        compare(actual, reference(model, valid) if module is _matvec else (expected(*valid),))
        for value in inputs:
            value[size:] = 0
        bind(probe, inputs)
        probe.launch()
        for before, after in zip(actual, probe.read(), strict=True):
            assert before.tobytes() == after[:size].tobytes()


def test_no_constraints():
    from neuron_sim.primitives import matvec as _matvec

    model = fixture(4, 0)
    kernel = _matvec.build(model)
    probe = Probe(replace(kernel, reads=kernel.input_names, writes=kernel.output_names))
    vector, mass = samples(kernel, 37)
    bind(probe, (vector, mass))
    zeros = np.zeros((128, 1, 0, 1), np.float32)
    inputs = (np.zeros((128, 1, 0, 4)), vector, zeros, zeros, zeros, mass)
    compare(repeat(probe), reference(model, inputs)[1:])


def inline_product(cx, result, execute_ops, matrix, vector):
    import nki
    import nki.isa as nisa
    import nki.language as nl
    from neuron_sim.runtime import conv as _conv

    shapes, ops, dest = tuple(cx.shapes), tuple(cx.ops), result.slot

    @nki.jit
    def fused(jacobian, direction):
        slots = [nl.ndarray(shape, dtype=nl.float32, buffer=nl.sbuf) if shape[2] and shape[3] else None
                 for shape in shapes]
        nisa.dma_copy(dst=slots[0], src=jacobian)
        nisa.dma_copy(dst=slots[1], src=direction)
        execute_ops(slots, ops)
        output = nl.ndarray(shapes[dest], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=output, src=slots[dest])
        return output

    cx.instructions['DMA'] += 3
    probe = Probe(_conv.Kernel('inline_product', ('matrix', 'vector'), ('result',), cx.G, cx.instructions,
                               cx.slot_bytes, fused, shapes[:2]))
    bind(probe, (matrix, vector))
    return repeat(probe)


@pytest.mark.parametrize('size', SIZES)
@pytest.mark.parametrize('operation,source,rhs,index', [('jv', 0, 1, 0), ('jtf', 0, 2, 1), ('mp', 5, 1, 3)])
def test_inline(operation, source, rhs, index, size):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.primitives import matvec as _matvec

    model = fixture(4, 7)
    batches = [samples(_matvec.build(model), 181 + batch) for batch in range(size // 128)]
    inputs = tuple(np.concatenate(values) for values in zip(*batches, strict=True))
    matrix, vector = inputs[source], inputs[rhs]
    cx = _conv.Context(1)
    left, right = (cx.temp(*value.shape[-2:]) for value in (matrix, vector))
    result = (_matvec.emit_mp(cx, model, left, right) if operation == 'mp' else
              getattr(_matvec, 'emit_' + operation)(cx, left, right))
    assert cx.live == sum(4 * np.prod(tile.shape) for tile in (left, right, result))
    actual = inline_product(cx, result, _matvec.execute_ops, matrix, vector)
    compare(actual, (reference(model, inputs)[index],))


@pytest.mark.parametrize('module', ['_matvec', '_matvec_te'])
@pytest.mark.parametrize('dofs,rows', [(0, 7), (0, 0), (6, 0)])
def test_empty_product(module, dofs, rows):
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.primitives import matvec as _matvec
    from neuron_sim.solver.core import matvec_te as _matvec_te

    module = {'_matvec': _matvec, '_matvec_te': _matvec_te}[module]
    cx = _conv.Context(1)
    left, right = cx.temp(7, 1), cx.temp(7, 1)
    if rows:
        stale = cx.binary('add', left, right)
        cx.release(stale)
    product = module.emit_jv(cx, cx.temp(rows, dofs), cx.temp(dofs, 1))
    assert product.shape == (rows, 1)
    if not rows:
        assert not cx.ops
    residual = cx.binary('sub', left, right)
    if rows:
        assert product.slot == stale.slot
        cx.issue('add', residual, residual, product)
    inputs = np.random.default_rng(118).standard_normal((2, *cx.shapes[0]), dtype=np.float32)
    actual, = inline_product(cx, residual, module.execute_ops, *inputs)
    np.testing.assert_array_equal(actual, inputs[0] - inputs[1])


def test_resident_subviews():
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.core import matvec_te as _matvec_te

    cx = _conv.Context(2)
    matrix, vector = cx.temp(5, 8), cx.temp(8, 2)
    result = _matvec_te.emit_jv(cx, matrix.rows(1, 3).cols(2, 6), vector.rows(1, 6).cols(1))
    cx.issue('scale', result, result, -1.)
    rng = np.random.default_rng(117)
    jacobian, direction = (rng.standard_normal(shape, dtype=np.float32) for shape in cx.shapes[:2])
    actual = inline_product(cx, result, _matvec_te.execute_ops, jacobian, direction)
    value, scale = expected(jacobian[:, :, 1:4, 2:], direction[:, :, 1:7, 1:])
    compare(actual, ((-value, scale),))


def measure():
    distributions = {}
    summarize = chip_measure.summarize

    def capture(samples, key, model, tolerances):
        fields = summarize(samples, key, model, tolerances)
        errors = []
        for _, single, _, chip in samples:
            ref = single['efc_D'].astype(np.float64)
            mask = single['efc_active'].astype(bool) & (ref != 0)
            errors.extend(np.abs((chip['efc_D'][mask] - ref[mask]) / ref[mask]))
        distributions[model] = dict(count=len(errors), percentiles=dict(zip(
            ('p50', 'p90', 'p99', 'max'), np.percentile(errors, [50, 90, 99, 100]), strict=True)) if errors else {})
        return fields

    with patch.object(chip_measure, 'summarize', capture):
        report = chip_measure.measure(SEGMENT, MODELS, 128, 0)
    assert all(case['status'] in ('measured', 'not applicable') for case in report['cases']), report['cases']
    return report, distributions


SIZES_CONTACT_GAP_ROWS = (1, 7, 128, 129)
INPUTS = ('geom_xpos', 'geom_xmat', 'cdof', 'subtree_com', 'qvel')
SEED = 1433


def _trials(scene, size):
    rng = np.random.default_rng(SEED)
    margin = scene.geom_margin[PAIRS].sum(axis=1)
    gap = scene.geom_gap[PAIRS].sum(axis=1)
    for phase, bounds in [('active', (-.8, -.3)), ('withdraw', (.1, .9)), ('return', (-.25, -.05)),
                          ('scan', (-.95, .95))]:
        offsets = rng.uniform([bounds[0], -.9], [bounds[1], -.1], (size, 2)) * gap
        if phase == 'scan' and size >= 128:
            offsets[:25, 0] = np.arange(-12, 13) / 65536
            offsets[25:50, 0] = gap[0] - np.arange(1, 26) / 65536
            offsets[-1, 0] = gap[0] / 2
        heights = scene.geom_size[1:, 0] + margin + offsets
        yield phase, heights, rng.uniform(-.4, -.01, heights.shape)


def _inputs_contact_gap_rows(scene, data, heights, velocity):
    states = []
    for position, speed in zip(heights.astype(data.dtype), velocity.astype(data.dtype), strict=True):
        state = mujoco.MjData(scene)
        state.qpos[:] = position
        state.qvel[:] = speed
        mujoco.mj_kinematics(scene, state)
        mujoco.mj_comPos(scene, state)
        states.append(state)
    fields = {name: np.stack([getattr(state, name) for state in states]).astype(data.dtype)
              .reshape(getattr(data, name).shape) for name in INPUTS}
    return fields, states


def _addresses(data):
    blocks = data.efc_active.reshape(data.nenv, 2, 4)
    enabled = blocks.all(axis=2)
    np.testing.assert_array_equal(blocks.any(axis=2), enabled)
    return np.where(enabled, 4 * (enabled.cumsum(axis=1) - 1), -1)


def _check_mapping(data, addresses, expected, ties):
    enabled = data.contact_cand >= 0
    np.testing.assert_array_equal(data.contact_cand, np.where(enabled, np.arange(2), -1))
    np.testing.assert_array_equal(data.ncon, enabled.sum(axis=1))
    np.testing.assert_array_equal(data.efc_active, enabled.repeat(4, axis=1), err_msg='active bits')
    np.testing.assert_array_equal(addresses, _addresses(data), err_msg='current addresses')
    np.testing.assert_array_equal(enabled[~ties], expected[~ties] >= 0, err_msg='activation threshold')
    np.testing.assert_array_equal(addresses[~ties.any(axis=1)], expected[~ties.any(axis=1)], err_msg='C addresses')
    np.testing.assert_array_equal(data.efc_id, np.broadcast_to(np.repeat([0, 1], 4), data.efc_id.shape))
    np.testing.assert_array_equal(data.efc_type, int(mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL))


@harness_path()
def _check(scene, model, data, states):
    from neuron_sim.constraint.core.constraint_assemble import kernel as constraint_assemble

    for state in states:
        mujoco.mj_fwdPosition(scene, state)
        mujoco.mj_comVel(scene, state)
        mujoco.mj_referenceConstraint(scene, state)
        assert state.ncon == 2
    dtype = data.dtype
    records = [mjref.contacts(scene, state) for state in states]
    replay = [metrics.replay32_source(scene, state.geom_xpos, state.geom_xmat, record)
              for state, record in zip(states, records, strict=True)]
    got = loader.get_data(model, data)
    table = metrics.Tolerances.load()
    match = metrics.match_contacts(scene, records, got, 'contact_assemble', table, dtype.name, dtype.type,
                                   params=True, pointwise=dtype == np.float64, replay=replay)
    rows = metrics.match_rows(scene, [mjref.efc(scene, state) for state in states], records, got, match,
                              'constraint_assemble', table, dtype.name, dtype.type,
                              fields=segments.get('constraint_assemble').row_fields)
    for result in (*match.results, *rows):
        assert result.ok, result.line()

    assert data.pair_hit.all() and not data.flags.any() and not data.overflow_count.any()
    for pairs in (data.broadphase_geom, data.contact_geom):
        np.testing.assert_array_equal(pairs, np.broadcast_to(PAIRS, pairs.shape))
    contacts = []
    for state in states:
        by_pair = {tuple(contact.geom): contact for contact in state.contact}
        contacts.append([by_pair[tuple(pair)] for pair in PAIRS])
    enabled = data.contact_cand >= 0
    for field in ('dist', 'pos', 'frame'):
        name = 'cand_' + field
        candidate = getattr(data, name)
        reference = np.array([[getattr(contact, field) for contact in group] for group in contacts])
        testing.assert_fields({name: candidate}, {name: reference.reshape(candidate.shape)},
                              'contact_assemble', dtype=dtype)
        compact = getattr(data, 'contact_' + field)
        np.testing.assert_array_equal(compact[enabled], candidate[enabled])
        np.testing.assert_array_equal(compact[~enabled], CONTACT_INACTIVE_DIST if field == 'dist' else 0)
    expected = np.array([[contact.efc_address for contact in group] for group in contacts])
    margin = scene.geom_margin[PAIRS].sum(axis=1)
    distance = np.array([[contact.dist for contact in group] for group in contacts])
    np.testing.assert_array_equal(data.contact_includemargin, np.broadcast_to(margin, distance.shape))
    ties = (dtype == np.float32) & (abs(distance - margin) < 16 * np.finfo(np.float32).eps * (1 + margin))
    assert 100 * ties.sum() <= ties.size
    addresses = _addresses(data)
    _check_mapping(data, addresses, expected, ties)
    for env, state in enumerate(states):
        for slot in np.flatnonzero(enabled[env] & (expected[env] >= 0)):
            start = expected[env, slot]
            source = match.slot_to_mj[env][slot]
            np.testing.assert_array_equal(state.efc_id[start:start + 4], source)
            assert tuple(state.contact[source].geom) == tuple(PAIRS[slot])
    for name in constraint_assemble.BINDING.writes:
        values = getattr(data, name)
        assert np.isfinite(values).all(), name
        if name != 'efc_D':
            assert not values[~data.efc_active].any(), name
    inactive = data.efc_D[~data.efc_active]
    testing.assert_fields({'efc_D': inactive}, {'efc_D': np.full(inactive.shape, 1 / mujoco.mjMINVAL)},
                          'constraint_assemble', dtype=dtype)
    return dict(retained=int(data.pair_hit.sum()), active=int(enabled.sum()), rows=int(data.efc_active.sum()),
                first_addresses=addresses[0].tolist(), ties=int(ties.sum()), replay_pairs=len(match.replay),
                max_contact_error=max(float(result.err) for result in match.results),
                max_row_error=max(float(result.err) for result in rows))


def _resources():
    from neuron_sim.constraint.core.constraint_assemble import kernel as constraint_assemble
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    scene = mjref.round_model_f32(_scene())
    model = loader.put_model(scene).cast(np.float32)
    np.testing.assert_array_equal(make_contact_layout(model).pair_geom, PAIRS)
    leaf, = contact_assemble.build(model).steps
    assert leaf.regions == ('broadphase', 'narrowphase_plane_sphere', 'contact_compact')
    with patch.dict(ENGINES, Unassigned='Unassigned'):
        probes = (Probe(leaf), Probe(constraint_assemble.build(model)))
    return scene, model, probes


def _launch(probes, view, size, timings, fields=None):
    from neuron_sim.constraint.core.constraint_assemble import kernel as constraint_assemble
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    OUTPUTS = (*contact_assemble.BINDING.writes, *constraint_assemble.BINDING.writes, 'efc_id', 'efc_type')
    if fields is not None:
        for name in INPUTS:
            view._store(name, np.arange(size), fields[name])
    for probe, times in zip(probes, timings, strict=True):
        probe.view = view
        elapsed = probe.launch()
        assert len(elapsed) == (size + 127) // 128
        times.extend(elapsed)
    return view.read(*OUTPUTS)


def _run(resources, size):
    from tests.support import kernel_contract_checks as _testing

    scene, model, probes = resources
    data = loader.put_data(scene, [mujoco.MjData(scene)] * size, model, np.float32)
    view = _testing.resident_view(model, data)
    timings = ([], [])
    frames, summaries = {}, {}
    for phase, heights, velocity in _trials(scene, size):
        fields, states = _inputs_contact_gap_rows(scene, data, heights, velocity)
        output = _launch(probes, view, size, timings, fields)
        frames[phase] = data.replace(**fields, **output)
        summaries[phase] = _check(scene, model, frames[phase], states)
        repeated = _launch(probes, view, size, timings)
        for name, value in output.items():
            np.testing.assert_array_equal(repeated[name], value, err_msg=name)
    for data in frames.values():
        reverse = {name: getattr(data, name)[::-1] for name in INPUTS}
        reversed_output = _launch(probes, view, size, timings, reverse)
        for name, value in reversed_output.items():
            np.testing.assert_array_equal(value, getattr(data, name)[::-1], err_msg=name)
    runs = {probe.kernel.segment: dict(launches=len(times), median_us=median(times[1:]))
            for probe, times in zip(probes, timings, strict=True)}
    return frames, dict(phases=summaries, components=runs)


@pytest.fixture(scope='module')
def resources_contact_gap_rows():
    return _resources()


@pytest.fixture(scope='module', params=SIZES_CONTACT_GAP_ROWS)
def trace(resources_contact_gap_rows, request):
    return _run(resources_contact_gap_rows, request.param)


@pytest.mark.parametrize('size', SIZES_CONTACT_GAP_ROWS)
def test_float64(size):
    scene = _scene()
    model = loader.put_model(scene)
    data = loader.put_data(scene, [mujoco.MjData(scene)] * size, model, np.float64)
    for _, heights, velocity in _trials(scene, size):
        fields, states = _inputs_contact_gap_rows(scene, data, heights, velocity)
        data = reference_rows.run(model, reference_contacts.run(model, data.replace(**fields)))
        _check(scene, model, data, states)


def test_transition(trace):
    frames, report = trace
    for phase, wanted in [('active', [0, 4]), ('withdraw', [-1, 0]), ('return', [0, 4])]:
        data = frames[phase]
        np.testing.assert_array_equal(_addresses(data), np.tile(wanted, (data.nenv, 1)))
        assert report['phases'][phase]['retained'] == 2 * data.nenv
    assert np.all(frames['active'].efc_aref[:, 0] != frames['return'].efc_aref[:, 0])
    scan = frames['scan']
    if scan.nenv >= 128:
        assert np.unique(scan.cand_dist[:25, 0]).size == 25
        assert np.unique(scan.cand_dist[25:50, 0]).size == 25
        assert scan.efc_active[0, 0] and not scan.efc_active[-1, 0]


@pytest.mark.parametrize(('fault', 'reason'), [('old_bits', 'active bits'), ('old_address', 'current addresses'),
                                              ('detection', 'activation threshold')])
def test_reject_stale(trace, fault, reason):
    frames, _ = trace
    previous, data = frames['active'], frames['withdraw']
    expected = np.tile([-1, 0], (data.nenv, 1))
    addresses = _addresses(data)
    if fault == 'old_bits':
        data = data.replace(efc_active=previous.efc_active)
    elif fault == 'old_address':
        addresses[:, 1] = _addresses(previous)[:, 1]
    else:
        detected = data.cand_dist < data.contact_includemargin + _scene().geom_gap[PAIRS].sum(axis=1)
        data = data.replace(contact_cand=np.where(detected, np.arange(2), -1), ncon=detected.sum(axis=1),
                            efc_active=detected.repeat(4, axis=1))
        addresses = _addresses(data)
    with pytest.raises(AssertionError, match=reason):
        _check_mapping(data, addresses, expected, np.zeros_like(expected, dtype=bool))


RECIPES = {case.xml.split('/')[0]: case for case in CASES if case.solver == mujoco.mjtSolver.mjSOL_NEWTON}
PORTS = {'efc_active', 'efc_J', 'efc_D', 'efc_aref', 'efc_frictionloss'}
TRAINING = 'solve_newton@training'


def build(kernel):
    from neuron_sim.runtime import conv as _conv, device as _device

    compile_neff = _device._compile_neff
    info = dict(segment=kernel.segment, G=kernel.G, emitted=kernel.instructions, sbuf_peak=kernel.sbuf_peak,
                sbuf_estimate=kernel.sbuf_estimate, inputs=kernel.input_names, outputs=kernel.output_names)

    def observe(current, folder):
        compiled, tensors = compile_neff(current, folder)
        artifact, = (Path(folder) / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
        function, = json.loads(artifact.read_text())['functions']
        counts = Counter(op['engine'] for block in function['blocks'] for op in block['instructions'])
        assert counts and counts.keys() <= ENGINES.keys()
        info['instructions'] = {name: counts[key] for key, name in ENGINES.items()}
        info['sha256'] = sha256(Path(compiled.neff_path).read_bytes()).hexdigest()
        return compiled, tensors

    start = perf_counter()
    with patch.object(_device, '_compile_neff', observe):
        executable = _device._compile(kernel)
    assert 0 < kernel.sbuf_allocated == executable.sbuf_allocated <= _conv.CAPACITY
    assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
    info.update(sbuf_allocated=kernel.sbuf_allocated, compile_load_s=perf_counter() - start)
    return executable, info


def states(name, scene, initial):
    shallow, empty = copy(initial), copy(initial)
    if name == 'boxstack':
        shallow.qpos[9] += .0003
        empty.qpos[2::7] += np.arange(1, scene.njnt + 1)
    else:
        shallow.qpos[2] += .0018
        shallow.qvel[2] -= 5
        empty.qpos[2] += 1
        empty.qpos[7:] = scene.jnt_range[1:].mean(axis=1)
    for source in (initial, empty, shallow):
        mujoco.mj_forward(scene, source)
        assert not source.warning.number.any()
    assert initial.nefc and not empty.nefc and shallow.nefc
    pool = [initial, empty, shallow]
    if name == 'humanoid':
        limits = copy(initial)
        limits.qpos[2] += 1
        mujoco.mj_forward(scene, limits)
        assert 0 < limits.nefc < initial.nefc and not limits.ncon and not limits.warning.number.any()
        pool.append(limits)
    return pool


def mapping(scene, source, layout, data, env):
    slots = []
    jac = source.efc_J.reshape(source.nefc, scene.nv)
    for row, (kind, owner) in enumerate(zip(source.efc_type, source.efc_id, strict=True)):
        if kind == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT:
            sign = jac[row, scene.jnt_dofadr[owner]]
            assert abs(sign) == 1
            slot = layout.starts[kind, owner] + int(sign < 0)
        else:
            assert kind == mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL
            contact = source.contact[owner]
            matches = ((data.contact_cand[env] >= 0) & (data.contact_geom[env] == contact.geom).all(axis=1)
                       & (data.contact_dim[env] == contact.dim))
            owner, = np.flatnonzero(matches)
            offset = row - contact.efc_address
            assert 0 <= offset < 2 * (contact.dim - 1)
            slot = layout.contact_efc_address[owner] + offset
        assert (data.efc_type[env, slot], data.efc_id[env, slot]) == (kind, owner)
        slots.append(int(slot))
    assert len(set(slots)) == source.nefc
    return slots


def check_rows(mask, slots):
    assert np.count_nonzero(mask) == len(slots), 'row count'
    np.testing.assert_array_equal(np.flatnonzero(mask), sorted(slots), err_msg='row identity')


def check_port(name, producer, consumer):
    assert producer.shape == consumer.shape and producer.dtype == consumer.dtype, name
    np.testing.assert_array_equal(producer.view('u4'), consumer.view('u4'), err_msg=name)


def check(table, segment, field, got, expected):
    assert got.shape == expected.shape and np.isfinite(got).all(), field
    floor, tol = table.lookup(segment, field, 'chip')
    result = metrics.check_array(field, got, expected, floor, tol, np.float32)
    assert result.ok, result.line()
    return float(result.err / tol)


def replay(table, model, data, rows, updated):
    expected = assembly_ref.run(model, data)
    assembly = {}
    for field, got in rows.items():
        want = getattr(expected, field)
        if field in ('efc_J', 'efc_D', 'efc_aref', 'efc_pos', 'efc_margin', 'efc_frictionloss'):
            assembly[field] = check(table, 'constraint_assemble', field, got, want)
        elif field == 'efc_active':
            np.testing.assert_array_equal(got, want)
        else:
            np.testing.assert_allclose(got, want, rtol=16 * np.finfo('f').eps, atol=16 * np.finfo('f').eps,
                                       err_msg=field, equal_nan=False)
    actual = data.replace(**rows)
    context = solver_ref.init_context(model, actual, data.qacc)
    matched = solver_ref.update_constraint(model, actual, replace(context, Jaref=updated['Jaref'], Ma=updated['Ma']))
    update = {}
    for key, got in updated.items():
        want = getattr(context, key)
        if key in ('active', 'h', 'gauss'):
            np.testing.assert_array_equal(got, want, err_msg=key)
        else:
            field = {'cost': 'solver_cost', 'Ma': 'qfrc_constraint'}.get(key, key)
            update[key] = check(table, TRAINING, field, got, want)
            if key in ('efc_force', 'qfrc_constraint', 'cost'):
                update['matched_' + key] = check(table, TRAINING, field, got, getattr(matched, key))
    np.testing.assert_array_equal(updated['active'], matched.active)
    np.testing.assert_array_equal(updated['efc_force'][~rows['efc_active']], 0)
    return dict(assembly=assembly, update=update)


def chain(table, scene, sources, slots, data, rows, updated):
    force = np.zeros_like(updated['efc_force'], dtype=np.float64)
    generalized = np.zeros_like(data.qacc, dtype=np.float64)
    acceleration = np.empty_like(data.qacc)
    expected = np.empty_like(generalized)
    for env, (source, indices) in enumerate(zip(sources, slots, strict=True)):
        check_rows(rows['efc_active'][env], indices)
        if indices:
            jac = source.efc_J.reshape(source.nefc, scene.nv)
            check(table, 'constraint_assemble', 'efc_J', rows['efc_J'][env, indices], jac)
            jar = jac @ data.qacc[env].astype(np.float64) - source.efc_aref
            mujoco.mj_constraintUpdate(scene, source, jar, None)
            force[env, indices] = source.efc_force
            generalized[env] = source.qfrc_constraint
        rhs = np.stack((updated['qfrc_constraint'][env], generalized[env]))
        delta = np.empty_like(rhs)
        mujoco.mj_solveM(scene, source, delta, rhs)
        acceleration[env], expected[env] = source.qacc_smooth + delta
    return {key: check(table, 'forward', key, got, want) for key, got, want in (
        ('efc_force', updated['efc_force'], force), ('qfrc_constraint', updated['qfrc_constraint'], generalized),
        ('qacc', acceleration, expected))}


def execute(programs, data, buffers):
    from neuron_sim.runtime import device as _device

    runtime, session = _device._runtime()
    shapes = dict(Jaref=data.efc_active.shape, Ma=data.qacc.shape, active=data.efc_active.shape,
                  cost=(data.nenv,), gauss=(data.nenv,), h=(data.nenv,))
    results, launches, produced = [], [], {}
    for stage, (executable, reads, writes) in enumerate(programs):
        parts = []
        for batch, start in enumerate(range(0, data.nenv, 128)):
            valid = min(128, data.nenv - start)
            indices = np.where(np.arange(128) < valid, start + np.arange(128), 0)
            tensors = buffers.setdefault(batch, {})
            inputs, outputs = {}, {}
            for key, name in reads.items():
                if name not in PORTS:
                    array = getattr(data, name)[indices]
                    tensors[name] = _device._upload_batch(array, name, None)
                else:
                    tensor, snapshot = produced[batch, name]
                    assert stage == 1 and tensors[name] is tensor
                    check_port(name, snapshot, tensors[name].numpy()[:valid])
                inputs[key] = tensors[name].tensor_ref
            for key, name in writes.items():
                if name not in tensors:
                    shape = shapes[name] if name in shapes else getattr(data, name).shape
                    dtype = np.int32 if name in ('efc_active', 'active') else np.float32
                    sentinel = np.full((128, *shape[1:]), -98765, dtype)
                    assert sentinel.nbytes == executable.output_tensors_info[key].size
                    tensors[name] = runtime.NrtpyTensor.from_numpy(sentinel, name, core_id=0)
                outputs[key] = tensors[name].tensor_ref
            start_time = perf_counter()
            session.execute(executable.model_ref, inputs, outputs)
            launches.append(dict(stage=stage, start=start, valid=valid, seconds=perf_counter() - start_time))
            parts.append({name: tensors[name].numpy()[:valid].copy() for name in writes.values()})
            if not stage:
                for name in PORTS:
                    produced[batch, name] = tensors[name], parts[-1][name]
        result = {name: np.concatenate([part[name] for part in parts]) for name in writes.values()}
        mask = 'active' if stage else 'efc_active'
        assert np.isin(result[mask], [0, 1]).all()
        result[mask] = result[mask].astype(bool)
        results.append(result)
    return *results, launches


def measure_assemble_update(name):
    from neuron_sim.solver.core.solver_common import kernel as _solver
    from neuron_sim.constraint.core.constraint_assemble import kernel as constraint_assemble

    recipe = RECIPES[name]
    scene, initial = rebuild(recipe)
    model = loader.put_model(scene).cast(np.float32)
    layout = make_constraint_layout(model)
    pool = states(name, scene, initial)
    table = metrics.Tolerances.load().for_model(name)
    programs, builds = zip(*(build(kernel) for kernel in (constraint_assemble.build(model), _solver.build(model))),
                           strict=True)
    assert set(programs[0][2].values()) & set(programs[1][1].values()) == PORTS
    report = dict(recipe=recipe.label(), builds=builds, shared_hbm=sorted(PORTS), frames=[],
                  row_layout=dict(efc_type=layout.efc_type.tolist(), efc_id=layout.efc_id.tolist()))
    history = []
    for size in (1, 7, 129):
        buffers = {}
        for phase in range(3):
            sources = [pool[(env + phase) % 3] for env in range(size)]
            if len(pool) > 3 and size > 1:
                sources[1 + phase] = pool[3]
            data = loader.put_data(scene, sources, model, np.float32)
            for key in ('efc_type', 'efc_id'):
                np.testing.assert_array_equal(getattr(data, key), np.broadcast_to(getattr(layout, key),
                                                                                 data.efc_active.shape))
            data = data.replace(qacc=data.qacc_smooth.copy(), **{
                key: np.zeros_like(getattr(data, key)) for key in constraint_assemble.BINDING.writes})
            slots = [mapping(scene, source, layout, data, env) for env, source in enumerate(sources)]
            rows, updated, launches = execute(programs, data, buffers)
            ratios = replay(table, model, data, rows, updated)
            ratios['forward'] = chain(table, scene, sources, slots, data, rows, updated)
            report['frames'].append(dict(size=size, phase=phase, launches=launches, max_error_over_limit=ratios,
                                         valid_row_counts=dict(Counter(map(len, slots))),
                                         tail_slots=slots[-1], tail_types=data.efc_type[-1, slots[-1]].tolist(),
                                         tail_owners=data.efc_id[-1, slots[-1]].tolist(),
                                         tail_aref=rows['efc_aref'][-1, slots[-1]].tolist(),
                                         tail_active=updated['active'][-1, slots[-1]].tolist(),
                                         tail_D=rows['efc_D'][-1, slots[-1]].tolist(),
                                         tail_force=updated['efc_force'][-1, slots[-1]].tolist()))
            if size == 1:
                history.append((slots[0], rows, updated))
    return report, history


@pytest.fixture(scope='module', params=RECIPES)
def record(request):
    return request.param, *measure_assemble_update(request.param)


@pytest.mark.parametrize('size', (1, 7, 129))
def test_chip_handoff(record, size):
    name, report, history = record
    frames = [frame for frame in report['frames'] if frame['size'] == size]
    assert len(frames) == 3
    for frame in frames:
        expected = [128, 1] if size == 129 else [size]
        for stage in range(2):
            assert [call['valid'] for call in frame['launches'] if call['stage'] == stage] == expected
        phase = (size - 1 + frame['phase']) % len(history)
        slots, rows, updated = history[phase]
        assert frame['tail_slots'] == slots
        np.testing.assert_array_equal(frame['tail_force'], updated['efc_force'][0, slots])
        np.testing.assert_array_equal(frame['tail_D'], rows['efc_D'][0, slots])
        if phase == 1:
            assert not slots and not updated['qfrc_constraint'].any()
        else:
            assert len(set(frame['tail_types'])) == (2 if name == 'humanoid' else 1)
            assert updated['efc_force'].any()
        if phase == 2:
            contacts = np.array(frame['tail_types']) == mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL
            assert np.any(np.array(frame['tail_force'])[contacts])


@pytest.mark.parametrize('fault', ('row identity', 'row count', 'stale D', 'swapped J'))
def test_bad_handoff(record, fault):
    _, _, history = record
    slots, rows, _ = history[0]
    mask = rows['efc_active'][0].copy()
    if fault == 'stale D':
        current = history[2][1]['efc_D'][:, slots]
        with pytest.raises(AssertionError, match='efc_D'):
            check_port('efc_D', current, rows['efc_D'][:, slots])
    elif fault == 'swapped J':
        wrong = rows['efc_J'].copy()
        wrong[:, slots[:2]] = wrong[:, slots[1::-1]]
        with pytest.raises(AssertionError, match='efc_J'):
            check_port('efc_J', rows['efc_J'], wrong)
    else:
        mask[slots[0]] = False
        if fault == 'row identity':
            mask[np.flatnonzero(~rows['efc_active'][0])[0]] = True
        with pytest.raises(AssertionError, match=fault):
            check_rows(mask, slots)
