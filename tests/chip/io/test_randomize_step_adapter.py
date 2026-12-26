import json
from collections import Counter
from dataclasses import replace
from functools import cache
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pytest

from neuron_sim.runtime import loader, plan
from neuron_sim.actuation.pd import step_implicit_pd
from neuron_sim.io.randomization import step_randomization
from neuron_sim.io.randomization.randomize_step.static import HISTORY, INERTIA, MATERIAL
from neuron_sim.io.randomization.randomize_step_adapter.static import BINDING
from neuron_sim.actuation.pd.implicit_pd_loaded_step import reference as pd_reference
from neuron_sim.io.randomization.randomize_step import reference as randomize_step
from tests.support.cases.random_pd import OUTPUTS, check_frame, frame_inputs, initialize
from tests.support import extension_case_runner

pytestmark = pytest.mark.chip

TENSORS = ('randomize_body_inertia', 'randomize_reference_inertia')
LIVE = ((129, 0), (1, 1305), (7, 0), (128, 1305))


def _hinge_drive(model):
    """For one DOF the current LDL inverse pivot is the entire response matrix."""
    assert model.nv == 1
    drive = step_implicit_pd.extension(model)

    def ports(names):
        return tuple('qLDiagInv' if name == 'mass_response' else name for name in names)

    binding = replace(drive.binding, reads=ports(drive.binding.reads))

    def build(model, G):
        from neuron_sim.actuation.pd.implicit_pd_loaded_step import kernel as implicit_pd_loaded_step
        leaf = implicit_pd_loaded_step.build(model, G)
        return replace(leaf, reads=binding.reads, input_names=ports(leaf.input_names), _allocations={})

    def run(model, data):
        return pd_reference.run(model, data.replace(mass_response=data.qLDiagInv[..., None]))

    return replace(drive, binding=binding, implementation=plan.Implementation(binding, run, build))


def _general(config, state):
    tensor = config.inertia['body_inertia'].copy()
    tensor[1, 0, 1] = tensor[1, 1, 0] = .0625
    offsets = config.ranges['com_offset'].copy()
    offsets[1, 1:] = [[-.125, -.0625], [.03125, .125]]
    for name in TENSORS:
        state[name][:, 1, 0, 1] = state[name][:, 1, 1, 0] = tensor[1, 0, 1]
        state[name][:, 1, 0, 2] = state[name][:, 1, 2, 0] = -0.
    return replace(config, inertia=dict(config.inertia, body_inertia=tensor),
                   ranges=dict(config.ranges, com_offset=offsets))


def _check_general(config, entry, actual):
    counts = entry['randomize_counts'].view(np.uint32).astype(np.uint64)
    data = config.unpack(entry, env_ids=entry['randomize_env_ids'].view(np.uint32),
                         episodes=entry['randomize_episodes'].view(np.uint32),
                         counts=counts[:, 0] | (counts[:, 1] << 32))
    expected = config.pack(randomize_step.run(config, data))
    rules = {name: dict(kind='float' if value.dtype.kind == 'f' else 'exact') for name, value in expected.items()}
    checks = extension_case_runner.compare(actual, expected, rules, len(data.counts))
    for fields, mask in ((HISTORY, data.selected), ((*INERTIA, *MATERIAL), data.apply)):
        for field in fields:
            name = 'randomize_' + field
            assert actual[name][~mask].tobytes() == entry[name][~mask].tobytes(), name
    for field in INERTIA:
        name = 'randomize_' + field
        assert actual[name][:, 0].tobytes() == entry[name][:, 0].tobytes(), name
        fixed = expected[name] == 0
        assert actual[name][fixed].tobytes() == expected[name][fixed].tobytes(), name
    return checks


@cache
def _run(size, seed, general=False):
    from neuron_sim.runtime import device as _device
    source, config, state = initialize(size, seed)
    if general:
        config = _general(config, state)
    frames = list(frame_inputs(size))
    full = np.ones(size, bool)
    if general:
        frames[1]['randomize_selected'] = full
    frames.extend([dict(frames[-1], randomize_selected=full, randomize_apply=full)] * 2)
    drive = _hinge_drive(loader.put_model(source))
    extensions = (*step_randomization.extensions(config), drive)
    initial = {spec.name: state[spec.name] for item in extensions for spec in item.state if spec.name in state}
    inputs = {name: state[name] for name in ('qpos', 'qvel', 'time')}
    case = dict(source=source, nenv=size, extensions=extensions, initial=initial, inputs=inputs, frames=frames)
    build = {}
    compile_neff = _device._compile_neff

    def observe(kernel, folder):
        start = perf_counter()
        result = compile_neff(kernel, folder)
        if kernel.segment == BINDING.segment:
            build.update(compile_seconds=perf_counter() - start,
                         neff_bytes=(Path(folder) / 'kernel.neff').stat().st_size,
                         emitted=kernel.instructions, slot_bytes=kernel.sbuf_peak)
            path, = (Path(folder) / 'sg00').glob('bir_debug.*after-coloring_allocator_sb*.json')
            function, = json.loads(path.read_text())['functions']
            counts = Counter(ins['engine'] for block in function['blocks'] for ins in block['instructions'])
            build.update(instructions=dict(counts), sbuf_bytes_per_partition=kernel.sbuf_allocated)
        return result

    with patch.object(_device, '_compile_neff', observe):
        sim, allocations = extension_case_runner.warm_up(case)
    assert build['instructions'] and 0 < build['sbuf_bytes_per_partition'] <= 212984
    sim.reset(**{name: inputs[name] for name in ('qpos', 'qvel')})
    for name, value in sim.read(*state).items():
        assert value.tobytes() == state[name].tobytes(), name
    records = []
    for index, controls in enumerate(frames):
        sim.write(**controls)
        entry = state | controls
        sample = extension_case_runner.measure(sim, size, [item.binding.segment for item in extensions])
        launches = [event for event in sample['accounting']['launches'] if event['kernel'] == BINDING.segment]
        batches = [event['nenv'] for event in launches]
        assert batches == [min(128, size - start) for start in range(0, size, 128)]
        if general:
            actual = sim.read(*BINDING.writes)
        else:
            actual = sim.read(*(name for name in OUTPUTS if name != 'mass_response'), 'qLDiagInv')
            actual['mass_response'] = actual.pop('qLDiagInv')[..., None]
        checks = _check_general(config, entry, actual) if general else check_frame(entry, actual)
        apply = controls['randomize_apply']
        record = dict(frame=index, selected=int(controls['randomize_selected'].sum()), applied=int(apply.sum()),
                      batches=batches, seconds=sum(event['seconds'] for event in launches),
                      launches=len(sample['execute_seconds']),
                      max_residual=max(check.get('residual_ratio', 0.) for check in checks.values()),
                      max_ratio=max(check.get('max_ratio', 0.) for check in checks.values()),
                      tensors={name: checks[name]['actual_sha256'] for name in TENSORS})
        if general:
            for name in TENSORS:
                assert np.all(actual[name][apply, 1, 0, 1] != 0)
            assert np.all(actual[TENSORS[1]][apply, 1, 0, 2] < 0)
            record['retained_negative_zeros'] = {
                name: int(np.sum(actual[name][~apply].view(np.uint32) == 0x80000000)) for name in TENSORS}
            if apply.all():
                for name in ('randomize_body_mass', 'randomize_body_ipos'):
                    record[name] = len(np.unique(actual[name][:, 1], axis=0))
                    assert record[name] >= 20
        else:
            off = ~np.eye(3, dtype=bool)
            record['off_diagonal_bit_errors'] = {
                name: int(np.count_nonzero(actual[name][apply, 1][:, off].view(np.uint32))) for name in TENSORS}
            assert not any(record['off_diagonal_bit_errors'].values())
        records.append(record)
        if index == 0:
            first = entry, actual
        state.update(actual)
    return dict(size=size, seed=seed, general=general, build=build, allocations=allocations, frames=records), first


@pytest.mark.parametrize(('size', 'seed'), LIVE)
def test_fixed_bits(size, seed):
    record, _ = _run(size, seed)
    json.dumps(record, allow_nan=False)


def test_tensor_scan():
    record, _ = _run(129, 1305, True)
    for frame in record['frames'][:5]:
        assert min(frame['retained_negative_zeros'].values()) > 0
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize('name', TENSORS)
def test_reject_negative_zero(name):
    _, (entry, actual) = _run(129, 0)
    wrong = actual[name].copy()
    wrong[1, 1, 0, 1] = -0.
    with pytest.raises(ValueError, match=name + ': fixed entries changed'):
        check_frame(entry, actual | {name: wrong})


def test_reject_unselected_write():
    _, (entry, actual) = _run(129, 0)
    name = TENSORS[0]
    wrong = actual[name].copy()
    wrong[0, 1, 0, 0] = np.nextafter(wrong[0, 1, 0, 0], np.float32(1))
    with pytest.raises(ValueError, match=name + ': inactive rows changed'):
        check_frame(entry, actual | {name: wrong})


@pytest.mark.parametrize('name', TENSORS)
def test_reject_cross_term_loss(name):
    _, (entry, actual) = _run(129, 1305, True)
    _, config, state = initialize(129, 1305)
    config = _general(config, state)
    wrong = actual[name].copy()
    wrong[1, 1, 0, 1] = 0.
    with pytest.raises(ValueError, match=name + ': error/bound'):
        _check_general(config, entry, actual | {name: wrong})
