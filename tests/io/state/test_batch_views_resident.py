"""Replay real commit boundaries through the resident leaves at both device levels."""

import inspect
import subprocess
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import launcher
from neuron_sim.io.state import step_batch_views as formal
from neuron_sim.sim import Sim
from tests.support import compiled
from tests.support.chip_probe import resources
from tests.io.state.test_step_batch_views_behaviour import CONTACT
from tests.support.cases.views_step_reference import MJCF, Step, Write, views_step_reference

pytestmark = pytest.mark.simulator


@dataclass(frozen=True, eq=False)
class Handle:
    tensor_ref: np.ndarray


@pytest.fixture(scope='module', params=('nki', pytest.param('trn2', marks=pytest.mark.compiled)))
def launch(request, tmp_path_factory):
    from nki import _config

    from tests.support import kernel_contract_checks as _testing

    programs = {}
    if request.param == 'trn2':
        compile_trn2 = compiled.namespace()['compile_trn2']
        package = Path(find_spec('neuronxcc').origin).parent
        driver = package / 'starfish/bin/walrus_driver'
        tables = package / 'pwp/pwp_bin_trainium/act_info.json'

    def execute(kernel, *handles):
        ports = []
        for index, (handle, shape, dtype) in enumerate(zip(handles, kernel.shapes, kernel.dtypes, strict=True)):
            if isinstance(handle, Handle):
                array = handle.tensor_ref
            else:
                assert kernel.input_names[index] in ('objects', 'env_ids')
                array = handle
            assert array.dtype == dtype
            ports.append(array.reshape(shape))
        assert 0 < kernel.sbuf_peak <= 212984
        if request.param == 'nki':
            with _testing.simulator_only():
                outputs = kernel.simulate_batch(*ports)
        elif kernel.function not in programs:
            folder = tmp_path_factory.mktemp('views')
            with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
                neff, outputs = compile_trn2(kernel.function, *ports, artifacts_dir=str(folder), simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
            programs[kernel.function], = (folder / 'sg00').glob('bir_debug.*after-hbm_usage*.json')
            stats = resources(folder)
            assert 0 < stats['sbuf_bytes_per_partition'] <= kernel.sbuf_peak
            assert stats['instructions']['DMA']
        else:
            graph = programs[kernel.function]
            work = graph.parent
            names = tuple(inspect.signature(kernel.function).parameters)[:len(ports)]
            for name, port in zip(names, ports, strict=True):
                np.save(work / f'{name}.npy', port)
            paths = [work / f'value_output_{index}-birsim.npy' for index in range(2)]
            for path in paths:
                path.unlink()
            subprocess.run([driver, '-i', graph, '--pass=bir_sim', '--enable-birsim=true', '--mem-mode=physical',
                            '--enable-check-outputs=false', f'--program-dir={work.parent}',
                            f'--act-root-json={tables}'], cwd=work, check=True, capture_output=True)
            outputs = tuple(np.load(path) for path in paths)
        return tuple(Handle(array) for array in outputs)

    return execute


@pytest.fixture(scope='module')
def model():
    return Sim(MJCF)._model


@pytest.fixture(autouse=True)
def clear_recorder():
    yield
    launcher.set_recorder(None)


def _tiles(array):
    indices = np.arange((len(array) + 127) // 128 * 128)
    indices[len(array):] = 0
    return tuple(Handle(array[batch]) for batch in indices.reshape(-1, 128))


def _initial(plan):
    from neuron_sim.io.state import batch_views_resident as device
    from neuron_sim.io.state.view_snapshot_publish.kernel import _words

    width, columns = (shape[1] for shape in plan.gather.shapes[:2])
    values = np.zeros((plan.nenv, width), np.float32)
    header = np.zeros((plan.nenv, columns), np.int32)
    header[:, 4:8] = _words(np.full(plan.nenv, -1))
    header[:, 10:] = -1
    return device.Publication(plan, tuple(zip(_tiles(values), _tiles(header), strict=True)))


def _ports(plan, sim, frame, generation=None, ready=None, field_versions=None):
    from neuron_sim.io.state import batch_views_resident as device
    from neuron_sim.io.state.view_snapshot_publish.kernel import _words

    state = sim._data
    for part in formal._refresh_parts(sim._model):
        state = launcher.run_segment(sim._model, state, part.segment, device='reference')
    fields = {name: _tiles(getattr(state, name)) for name in plan.publication.steps[0].kernel.input_names}
    epoch = np.zeros(plan.nenv, np.int64) if generation is None else generation
    ready = np.ones(plan.nenv, np.int32) if ready is None else ready.astype(np.int32)
    frame = np.broadcast_to(frame, (plan.nenv,))
    stamps = np.column_stack((_words(epoch), _words(frame)))
    fields['tags'] = _tiles(np.column_stack((stamps, ready)))
    versions = []
    for name in device.BINDING.reads:
        pair = (epoch, frame) if field_versions is None else field_versions[name]
        versions.append(np.column_stack(tuple(map(_words, pair))))
    fields['versions'] = _tiles(np.stack(versions, axis=1))
    return fields


def _freeze(plan, current, sim, launch):
    frozen = plan.snapshot(current, launch)
    for handle, name in ((frozen.values, 'view_values'), (frozen.header, 'view_header')):
        expected = getattr(sim._data, name).copy()
        if name == 'view_header':
            expected[:, (3, 7)] = expected[:, (3, 7)].astype(np.int16)
        assert_array_equal(handle.tensor_ref[:plan.nenv], expected, strict=True)
        for pair in current.batches:
            assert all(not np.shares_memory(handle.tensor_ref, source.tensor_ref) for source in pair)
    return frozen


def _check(plan, frozen, reference, launch, **selection):
    from neuron_sim.io.state.view_snapshot_publish.kernel import _words

    expected = reference.read(**selection)
    results = plan.read(frozen, launch, **selection)
    rows = len(expected['env_ids'])
    axes = [expected[name] for name in ('joint_ids', 'body_ids', 'slot_ids')]
    count = max(1, *map(len, axes))
    assert len(results) == (rows * count + 127) // 128
    if not rows:
        return
    values, status = (np.concatenate([port.tensor_ref for port in ports])[:rows * count].reshape(rows, count, -1)
                      for ports in zip(*results, strict=True))
    assert values.dtype == np.float32 and status.dtype == np.int32
    for column, name in ((0, 'generation'), (4, 'frame')):
        assert_array_equal(status[:, :, column:column + 4], np.repeat(_words(expected[name])[:, None], count, axis=1))
    for column, name in ((8, 'ready'), (9, 'committed'), (43, 'env_ids')):
        assert_array_equal(status[:, :, column], np.repeat(expected[name][:, None], count, axis=1))
    assert_array_equal(values[:, :, 0], np.repeat(expected['time'][:, None], count, axis=1))
    for axis, ids in enumerate(axes):
        assert_array_equal(status[:, :, 40 + axis], np.broadcast_to(np.pad(ids, (0, count - len(ids)),
                                                                          constant_values=-1), (rows, count)))
    for name, start, base in (('qpos', 1, 10), ('qvel', 8, 17)):
        _, length, width = expected[name].shape
        assert_array_equal(values[:, :length, start:start + width], expected[name])
        assert_array_equal(status[:, :length, base:base + width], expected[name + '_adr'])
        assert_array_equal(status[:, :length, base + 13:base + 13 + width], expected[name + '_valid'])
    for name, start in (('xpos', 14), ('xquat', 17), ('cvel', 21), ('contact_dist', 27),
                        ('contact_includemargin', 28), ('contact_pos', 29), ('contact_frame', 32)):
        want = expected[name]
        width = int(np.prod(want.shape[2:]))
        assert_array_equal(values[:, :want.shape[1], start:start + width].reshape(want.shape), want)
    assert_array_equal(status[:, :len(axes[1]), 8], expected['body_valid'])
    assert_array_equal(status[:, :len(axes[2]), 36], expected['contact_cand'])
    assert_array_equal(status[:, :len(axes[2]), 37:39], expected['contact_geom'])
    assert_array_equal(status[:, :len(axes[2]), 39], expected['contact_valid'])
    return values, status


@pytest.mark.parametrize('size', [1, 7, 129])
def test_transactions(model, launch, size):
    from neuron_sim.io.state import batch_views_resident as device

    sim = Sim(MJCF, size)
    formal.enable(sim)
    plan = device.build(model, nenv=size)
    version = 0
    current = plan.publish(_ports(plan, sim, version), _initial(plan), launch)
    retained = []
    for event in views_step_reference(size, np.float32):
        if isinstance(event, Write | Step):
            for _ in range(event.count if isinstance(event, Step) else 1):
                if isinstance(event, Step):
                    sim.step()
                else:
                    formal.write(sim, env_ids=event.env_ids, **event.values)
                version += 1
                current = plan.publish(_ports(plan, sim, version), current, launch)
            if isinstance(event, Step) and not event.count:
                sim.step(0)
            continue
        assert version == event.version
        frozen = _freeze(plan, current, sim, launch)
        reference = formal.snapshot(sim)
        ids = None if event.full else event.env_ids
        output = _check(plan, frozen, reference, launch, env_ids=ids)
        if event.env_ids:
            values, status = output
            assert_array_equal(status[:, 0, 4], event.version)
            for column, name in ((0, 'time'), (1, 'qpos'), (8, 'qvel')):
                assert_array_equal(values[:, 0, column], event.expected[name].reshape(-1), strict=True)
            retained.append((frozen, reference, ids))
        for name, column in sim.read('ctrl', 'qfrc_applied', env_ids=ids).items():
            assert_array_equal(column, event.expected[name], strict=True)
    for pair in current.batches:
        for handle in pair:
            handle.tensor_ref.fill(73)
    for frozen, reference, ids in (retained[0], retained[2], retained[-1]):
        _check(plan, frozen, reference, launch, env_ids=ids)


@pytest.fixture(scope='module')
def published(model, launch):
    from neuron_sim.io.state import batch_views_resident as device

    sim = Sim(MJCF, 129)
    formal.enable(sim)
    formal.write(sim, qpos=np.arange(129, dtype=np.float32)[:, None])
    plan = device.build(model, nenv=129)
    current = plan.publish(_ports(plan, sim, 1), _initial(plan), launch)
    return plan, current, _freeze(plan, current, sim, launch), formal.snapshot(sim)


@pytest.mark.parametrize('selection', [
    dict(env_ids=[128, 0, 127, 128, 1], joint_ids=[0, 0, 0], body_ids=[1, 0]),
    dict(env_ids=[0, 128] * 70, body_ids=[1, 1, 0]),
    dict(env_ids=[128], joint_ids=[], body_ids=[]),
    dict(env_ids=[], joint_ids=[0], body_ids=[0, 1]),
    dict(env_ids=[1, 127], joint_ids=[], body_ids=[1, 0, 1]),
    dict(env_ids=[128, 127], joint_ids=[0], body_ids=[]),
])
def test_dynamic_requests(published, launch, selection):
    plan, _, frozen, reference = published
    _check(plan, frozen, reference, launch, **selection)
    _check(plan, frozen, reference, launch, env_ids=[128, 0, 128])


@pytest.mark.parametrize('reason', ['stale', 'same', 'unready', 'mixed', 'reset', 'wide'])
def test_commit_filter(model, launch, reason):
    from neuron_sim.io.state import batch_views_resident as device

    sim = Sim(MJCF, 7)
    formal.enable(sim)
    formal.write(sim, qpos=np.arange(7, dtype=np.float32)[:, None])
    plan = device.build(model, nenv=7)
    current = plan.publish(_ports(plan, sim, 1), _initial(plan), launch)
    saved = _freeze(plan, current, sim, launch)
    before = formal.snapshot(sim)
    sim.write(qpos=np.full((7, 1), -500, np.float32))
    frame = np.full(7, 2, np.int64)
    generation = np.zeros(7, np.int64)
    ready = np.ones(7, bool)
    versions = None
    if reason in ('same', 'stale'):
        frame[::2] = int(reason == 'same')
    elif reason in ('unready', 'reset'):
        ready[::2] = False
        generation[::2] = int(reason == 'reset')
    elif reason == 'mixed':
        versions = dict.fromkeys(device.BINDING.reads, (generation, frame))
        stale = frame.copy()
        stale[::2] -= 1
        versions['cvel'] = generation, stale
    else:
        frame[::2] += 2**49 + 65535
    options = dict(frame=frame, generation=generation, ready=ready, field_versions=versions)
    fields = _ports(plan, sim, **options)
    formal.publish(sim, **options)
    current = plan.publish(fields, current, launch)
    frozen = _freeze(plan, current, sim, launch)
    _check(plan, frozen, formal.snapshot(sim), launch, env_ids=[6, 1, 0, 3, 6])
    _check(plan, saved, before, launch)


def test_contact(launch):
    from neuron_sim.io.state import batch_views_resident as device

    sim = Sim(CONTACT, 7)
    formal.enable(sim)
    formal.write(sim, qpos=np.linspace(-.1, .4, 7, dtype=np.float32)[:, None])
    plan = device.build(sim._model, nenv=7)
    current = plan.publish(_ports(plan, sim, 1), _initial(plan), launch)
    frozen = _freeze(plan, current, sim, launch)
    reference = formal.snapshot(sim)
    valid = reference.read()['contact_valid']
    assert valid.any() and not valid.all()
    _check(plan, frozen, reference, launch, env_ids=[6, 0, 2, 0], slot_ids=[0, 0])


def test_alias_and_padding(published, launch):
    from neuron_sim.io.state import batch_views_resident as device

    plan, current, frozen, reference = published
    other = device.build(plan.model, nenv=130)
    with pytest.raises(ValueError, match='foreign snapshot'):
        other.read(frozen, launch, env_ids=[129])
    with pytest.raises(ValueError, match='foreign publication'):
        other.snapshot(current, launch)
    with pytest.raises(ValueError, match='aliased'):
        plan.snapshot(current, lambda kernel, *args: tuple(Handle(port.tensor_ref) for port in args[:2]))
    with pytest.raises(IndexError):
        plan.read(frozen, launch, env_ids=[129])
    with pytest.raises(IndexError):
        plan.read(frozen, launch, joint_ids=[-1])
    _check(plan, frozen, reference, launch, env_ids=[128, 0])


def test_three_batches(model, launch):
    from neuron_sim.io.state import batch_views_resident as device

    sim = Sim(MJCF, 257)
    formal.enable(sim)
    formal.write(sim, qpos=np.arange(257, dtype=np.float32)[:, None])
    plan = device.build(model, nenv=257)
    current = plan.publish(_ports(plan, sim, 1), _initial(plan), launch)
    frozen = _freeze(plan, current, sim, launch)
    _check(plan, frozen, formal.snapshot(sim), launch, env_ids=[256, 128, 255, 0, 127, 256])


def test_failed_publication(published, launch):
    from neuron_sim.io.state.batch_view_step import kernel as leaves

    plan, current, frozen, reference = published
    sim = Sim(MJCF, 129)
    sim.write(qpos=np.full((129, 1), 999, np.float32))
    calls = []

    def interrupt(kernel, *handles):
        calls.append(kernel.segment)
        if len(calls) == 4:
            raise RuntimeError('second batch failed')
        return launch(kernel, *handles)

    with pytest.raises(RuntimeError, match='second batch failed'):
        plan.publish(_ports(plan, sim, 2), current, interrupt)
    assert calls == ['view_pack'] * 2 + [leaves.BINDING.segment] * 2
    for saved in (frozen, plan.snapshot(current, launch)):
        _check(plan, saved, reference, launch, env_ids=[0, 128])
