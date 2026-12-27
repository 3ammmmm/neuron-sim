"""Read each trn2 allocation independently of the production declaration."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import execnet
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.types import make_data_class
from tests.support.chip_probe import resources
from tests.support.cases.accepted_budget_witness import accepted_budget_witness
from tests.runtime.test_layout_constraint_behaviour import CG, _before_constraint, compiled_launch, mjref
from tests.constraint.core.test_efc_jac import compile_program
from tests.solver.linesearch.test_linesearch_row_rate import case


def _address_count(allocations):
    addresses = set()
    for item in allocations:
        if item['Skind'] == 'register':
            assert 'memorylocations' not in item
            continue
        for location in item['memorylocations']:
            if location['type'] == 'SB' and not location.get('runtime_reserved'):
                assert location['allocated'] and location['dims'][0] == 128
                start = location['addr']
                addresses.update(range(start, start + location['dims'][1]))
    return len(addresses)


def _write_bir(folder, allocations):
    path = folder / 'sg00' / 'bir_debug.000.after-coloring_allocator_sb.test.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({'functions': [{'allocations': allocations}]}))


def _memory(start, width, **extra):
    location = dict(type='SB', allocated=True, addr=start, dims=[128, width], **extra)
    return dict(Skind='memory_location_set', memorylocations=[location])


@pytest.mark.simulator
def test_registers_among_allocations(tmp_path):
    from neuron_sim.runtime import conv as _conv
    registers = [dict(Skind='register', allocated=False, engine='ALL0', name=f'reg_{index}',
                      num_physical_regs=1, origin='Internal', reg_id=-1) for index in range(3)]
    valid = [_memory(12, 8), _memory(16, 12), _memory(12, 8), _memory(0, 64, runtime_reserved=True), _memory(48, 4)]
    valid[0]['allocated'] = False
    expected = _address_count(valid)
    mixed = [registers[0], *valid[:2], registers[1], *valid[2:], registers[2]]
    for records in (valid, mixed, mixed[::-1]):
        _write_bir(tmp_path, records)
        assert _conv._allocated_bytes(tmp_path) == expected
    _write_bir(tmp_path, mixed[:-2] + mixed[-1:])
    with pytest.raises(AssertionError, match='BIR allocation'):
        assert _conv._allocated_bytes(tmp_path) == expected, 'BIR allocation'


@pytest.mark.simulator
def test_partial_partition_tile(tmp_path):
    """A tile on fewer than 128 partitions holds its address range: it counts like a full-height one."""
    from neuron_sim.runtime import conv as _conv
    partial = _memory(8, 4)
    partial['memorylocations'][0]['dims'] = [3, 4]
    _write_bir(tmp_path, [_memory(0, 8), partial, _memory(10, 4)])
    assert _conv._allocated_bytes(tmp_path) == 14


@pytest.mark.simulator
def test_broken_allocation(tmp_path):
    from neuron_sim.runtime import conv as _conv
    with pytest.raises(ValueError):
        _conv._allocated_bytes(tmp_path)
    with pytest.raises(KeyError, match='memorylocations'):
        _write_bir(tmp_path, [dict(Skind='memory_location_set')])
        _conv._allocated_bytes(tmp_path)
    broken = _memory(0, 4)
    del broken['memorylocations'][0]['addr']
    _write_bir(tmp_path, [_memory(4, 8), broken])
    with pytest.raises(KeyError, match='addr'):
        _conv._allocated_bytes(tmp_path)
    narrow, tall = _memory(0, 4), _memory(0, 4)
    narrow['memorylocations'][0]['dims'] = [0, 4]
    tall['memorylocations'][0]['dims'] = [129, 4]
    for item in (_memory(-1, 4), _memory(0, 0), narrow, tall):
        _write_bir(tmp_path, [item])
        with pytest.raises(ValueError, match='Unexpected SB allocation'):
            _conv._allocated_bytes(tmp_path)
    _write_bir(tmp_path, [_memory(0, 4), _memory(4, 8, runtime_reserved='false')])
    with pytest.raises(ValueError, match='Unexpected SB reservation'):
        _conv._allocated_bytes(tmp_path)


@pytest.mark.simulator
def test_allocation_order_and_reset(monkeypatch):
    from neuron_sim.runtime import conv as _conv, device as _device
    from neuron_sim.ops import registry
    leaves = {name: SimpleNamespace(segment=name, G=1, instructions={}, sbuf_peak=8)
              for name in ('first', 'second')}
    leaves['first'].sbuf_allocated = 12
    leaves['both'] = _conv.Schedule(('second', 'first'))
    model = SimpleNamespace(cache=lambda key, build: build())
    session = SimpleNamespace(execute=lambda executable, inputs, outputs: None)
    monkeypatch.setattr(_device, '_runtime', lambda: (None, session))
    monkeypatch.setattr(_device, 'upload', lambda model, data, transfers: data)
    monkeypatch.setattr(_device, '_compile', lambda leaf: (SimpleNamespace(model_ref=leaf), {}, {}))
    for name in leaves:
        monkeypatch.setitem(registry._PROVIDED, ('kernel', name), SimpleNamespace(
            build=lambda model, G, name=name: leaves[name]))
    data = _device.DeviceData(129, np.float32, {}, {}, {})
    _, record = _device.run_segment(model, data, 'both')
    expected = [dict(kernel=name, nenv=rows, sbuf_allocated=used)
                for name, used in [('second', None), ('first', 12)] for rows in (128, 1)]
    snapshot = _device.last_allocations()
    assert snapshot == expected
    assert all('sbuf_allocated' not in launch for launch in record['launches'])
    snapshot[0]['nenv'] = 0
    snapshot.clear()
    assert _device.last_allocations() == expected
    _device.run_segment(model, replace(data, nenv=0), 'both')
    assert _device.last_allocations() == []


def _check(kernel, stats):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    assert 0 < stats['sbuf_bytes_per_partition'] == kernel.sbuf_allocated <= _conv.CAPACITY, 'BIR allocation'
    assert _testing.instruction_report(kernel)['sbuf_bytes_per_partition'] == kernel.sbuf_peak


def _compile(kernel, args, folder):
    assert kernel.G == 1 and kernel.sbuf_allocated is None
    assert 0 < kernel.live_peak <= kernel.sbuf_estimate
    before = kernel.sbuf_peak, kernel.sbuf_estimate
    with kernel.compilation(folder):
        outputs, seconds, _ = compile_program(kernel, args, folder)
    stats = resources(folder)
    assert (kernel.sbuf_peak, kernel.sbuf_estimate) == before
    _check(kernel, stats)
    return outputs, stats


def _launch(model, data, segment):
    from neuron_sim.runtime import conv as _conv
    result, record = _conv.run_segment(model, data, segment)
    assert record['executed'] == 'simulator'
    assert 'sbuf_allocated' not in record
    assert all('sbuf_allocated' not in step for step in record.get('steps', ()))
    return result, record


@pytest.mark.compiled
@pytest.mark.parametrize('module,name,stages', [
    ('integrate_euler', 'pendula', ('mj_forward',)),
    ('acceleration', 'humanoid', ('mj_fwdPosition', 'mj_fwdVelocity', 'mj_fwdActuation')),
    ('constraint_contact_pyramidal', 'boxstack', ()),
    ('constraint_contact_elliptic', 'boxstack/boxstack_elliptic.xml', ()),
    ('constraint_assemble', 'humanoid', ()),
], ids=lambda value: getattr(value, '__name__', None))
def test_single_segment(module, name, stages, tmp_path, monkeypatch):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.core.acceleration import kernel as acceleration
    from neuron_sim.constraint.core.constraint_assemble import kernel as constraint_assemble
    from neuron_sim.constraint.contact_rows.constraint_contact_elliptic import kernel as constraint_contact_elliptic
    from neuron_sim.constraint.contact_rows.constraint_contact_pyramidal import kernel as constraint_contact_pyramidal
    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler
    module = dict(integrate_euler=integrate_euler, acceleration=acceleration,
                  constraint_contact_pyramidal=constraint_contact_pyramidal,
                  constraint_contact_elliptic=constraint_contact_elliptic,
                  constraint_assemble=constraint_assemble)[module]
    segment = module.BINDING.segment
    if stages:
        monkeypatch.setitem(_testing.STAGES, segment, stages)
    model, data = _testing.fixture(segment, name, 7, 41)
    kernel = module.build(model)
    peak = module.sbuf_bytes(model)
    readings = []

    def launch(leaf, *args):
        assert leaf is kernel
        outputs, stats = _compile(leaf, args, tmp_path)
        readings.append(stats['sbuf_bytes_per_partition'])
        return outputs

    with patch.object(_conv.Kernel, 'simulate_batch', launch):
        _, record = _launch(model, data, segment)
    assert readings == [kernel.sbuf_allocated]
    assert peak == record['sbuf_peak'] == module.sbuf_bytes(model)


@pytest.mark.compiled
@pytest.mark.parametrize('module', ['budget_trace_ports', 'linesearch_row_rate'])
def test_standalone_ports(module, tmp_path):
    from neuron_sim.solver.linesearch import budget_trace_ports as _budget_trace_ports, linesearch_row_rate as _linesearch_row_rate
    module = dict(budget_trace_ports=_budget_trace_ports, linesearch_row_rate=_linesearch_row_rate)[module]
    if module is _budget_trace_ports:
        witness = accepted_budget_witness(4)
        model = loader.put_model(witness.mjm)
        rows = np.array([entry.probe for entry in witness.evaluations], np.float32)
        inputs = module.prepare_inputs([rows] * 7, [np.arange(4)] * 7, [(2, 3, 2)] * 7, 4)
        kernel = module.build(width=4, history_width=len(rows))
    else:
        model, jac, active, search, initial, reference = case(7)
        inputs = jac, active.astype(np.int32), search
        kernel = module.build(model)
    fields = dict(zip(kernel.reads, inputs, strict=True))
    for name in kernel.writes:
        shape = (7, 2) if name == 'Jv' else (7, 4) if name in kernel.writes[:5] else (7,)
        dtype = np.int32 if name in kernel.writes[4:] else np.float32
        fields[name] = np.empty(shape, dtype)
    data = make_data_class(fields)(nenv=7, dtype=np.float32, **fields)
    readings = []

    def launch(*args):
        outputs, stats = _compile(kernel, args, tmp_path)
        readings.append(stats['sbuf_bytes_per_partition'])
        return outputs

    with patch.object(module, 'build', return_value=kernel), patch.object(kernel, 'simulate_batch', launch):
        result, record = _launch(model, data, kernel.segment)
    assert readings == [kernel.sbuf_allocated]
    if module is _budget_trace_ports:
        assert np.all(result.budget == 4) and np.all(result.source_index == 2)
    else:
        np.testing.assert_array_equal(initial + result.Jv, reference[1])


@pytest.mark.compiled
def test_boxstack_training_tail(tmp_path, monkeypatch, record_property):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    from neuron_sim.solver.cg import cg_iteration
    from neuron_sim.solver.cg.solve_cg import kernel as solve_cg
    base, original = _before_constraint('training', 0.)
    _, loaded = _before_constraint('training', -10.)
    raw = mjref.round_model_f32(mjref.with_options(base, {'iterations': 1}))
    for source in (original, loaded):
        mjref.round_data_f32(source)
        mjref.scrub(source, CG.scrub)
        source.solver_niter[:] = 0
    model = loader.put_model(raw)
    data = loader.put_data(raw, [original] * 128 + [loaded], model, np.float32)
    plan = solve_cg.build(model)
    artifacts = {}
    launches = []

    def launch(leaf, *args):
        folder = tmp_path / leaf.segment
        if leaf.segment not in artifacts:
            with _config.neuron_cc_flags('--internal-print-after=hbm_usage'):
                outputs, stats = _compile(leaf, args, folder)
            artifacts[leaf.segment] = leaf, stats
        else:
            first, stats = artifacts[leaf.segment]
            assert leaf is first
            outputs = compiled_launch(leaf, args, folder, record_property)
        _check(leaf, stats)
        launches.append((leaf.segment, stats['sbuf_bytes_per_partition']))
        return outputs

    monkeypatch.setattr(_conv.Kernel, 'simulate_batch', launch)
    with patch.object(_conv, '_allocated_bytes', wraps=_conv._allocated_bytes) as reads:
        result, record = _launch(model, data, CG.name)
    assert reads.call_count == 2
    assert np.all(result.solver_niter == 1)
    assert [name for name, _ in launches] == ['cg_start', 'cg_iteration'] * 2
    assert [(step['kernel'], artifacts[step['kernel']][0].sbuf_allocated) for step in record['steps']] == launches
    assert solve_cg.build(model) is plan
    assert cg_iteration.sbuf_bytes(model) == record['steps'][1]['sbuf_peak']
    assert solve_cg.sbuf_bytes(model) == record['sbuf_peak']
    iteration = artifacts['cg_iteration'][0]
    with patch.object(iteration, 'sbuf_peak', record['sbuf_peak'] + 1):
        assert solve_cg.sbuf_bytes(model) == iteration.sbuf_peak


def _motion(name):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.core.com_pos import kernel as com_pos
    with patch.dict(_testing.STAGES, com_pos=('mj_kinematics',)):
        model, data = _testing.fixture('com_pos', name, 1, 41)
    kernel = com_pos.build(model)
    assert kernel.sbuf_allocated is None
    stats = resources(Path(kernel.compile()['artifacts']))
    _check(kernel, stats)
    return model, data, kernel, stats


@pytest.mark.simulator
@pytest.mark.compiled
def test_underreport():
    model, data, kernel, stats = _motion('pendula')
    wrong = stats['sbuf_bytes_per_partition'] - 1
    with patch.dict(kernel._allocations, {kernel.build_key: wrong}):
        with pytest.raises(AssertionError, match='BIR allocation'):
            _check(kernel, stats)
        _launch(model, data, 'com_pos')
        assert kernel.sbuf_allocated == wrong
    _check(kernel, stats)


@pytest.mark.compiled
def test_capacity_after_compile(monkeypatch):
    from neuron_sim.runtime import conv as _conv
    _, _, kernel, stats = _motion('pendula')
    used = stats['sbuf_bytes_per_partition']
    monkeypatch.setattr(_conv, 'CAPACITY', used - 1)
    with pytest.raises(_conv.CapacityError, match=f'{used} bytes/partition'):
        kernel.compile()


@pytest.mark.simulator
def test_parallel_record(record_property):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.core.com_pos import kernel as com_pos
    model, _ = _testing.fixture('kinematics', 'pendula', 1, 41)
    kernel = com_pos.build(model)
    record = [('instructions', kernel.instructions), ('sbuf_peak', kernel.sbuf_peak)]
    for key, value in record:
        record_property(key, value)
    assert execnet.loads(execnet.dumps(record)) == record
    with pytest.raises(execnet.DumpError):
        execnet.dumps(_conv.Context(1).instructions)


@pytest.mark.simulator
def test_slot_estimate_is_not_a_capacity_check(monkeypatch):
    from neuron_sim.runtime import conv as _conv
    monkeypatch.setattr(_conv, 'CAPACITY', 16)
    context = _conv.Context(1)
    context.release(context.temp(1, 4))
    context.temp(1, 3)
    kernel = _conv.Kernel('scratch', (), (), 1, context.instructions, context.peak, None, ())
    assert kernel.sbuf_peak == 16 < kernel.sbuf_estimate == context.slot_bytes
    assert kernel.sbuf_allocated is None
    with pytest.raises(_conv.CapacityError):
        context.temp(1, 2)


@pytest.mark.simulator
@pytest.mark.parametrize('separator', ['=', ' '])
def test_print_options(separator):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    flags = f'--optlevel=1 --internal-print-after{separator}hbm_usage --internal-print-after=coloring_allocator_sb'
    with _config.neuron_cc_flags(flags):
        assert _conv._compiler_flags() == (('--optlevel=1',), '--internal-print-after=coloring_allocator_sb,hbm_usage')


@pytest.mark.simulator
def test_missing_print_pass():
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    with _config.neuron_cc_flags('--internal-print-after --optlevel=1'), pytest.raises(ValueError, match='Missing'):
        _conv._compiler_flags()


@pytest.mark.simulator
@pytest.mark.parametrize('value', ['hbm_usage,', ',hbm_usage', 'hbm_usage,,other', 'hbm_usage,--bad', 'pass=bad'])
def test_invalid_print_pass(value):
    from nki import _config
    from neuron_sim.runtime import conv as _conv
    with _config.neuron_cc_flags('--internal-print-after=' + value), pytest.raises(ValueError, match='Invalid'):
        _conv._compiler_flags()
