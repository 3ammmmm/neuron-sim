"""Replay actual physical leaves and read only the published SHADOW spans.
"""

import json
import os
import subprocess
from dataclasses import replace
from importlib.metadata import distribution
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from neuron_sim.runtime import launcher, loader
from neuron_sim.render.lighting import step_shadow
from neuron_sim.sim import Sim
from tests.support import compiled as compiled_support
from tests.support.cases.shadow_step_reference import check_shadow_boundaries, shadow_reference, shadow_trajectory
from tests.render.lighting.test_step_shadow_behaviour import LEAVES, _check, _ratio, _scene
from tests.render.lighting.test_render_shadow_step import report


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def backend(request, tmp_path_factory):
    from nki import _config

    if request.param == 'nki':
        return lambda kernel, *args: kernel.simulate_batch(*args)
    helper = compiled_support.namespace()
    root = distribution('neuronx-cc').locate_file('neuronxcc')
    programs = {}

    def compiled(kernel, *args):
        if kernel.function not in programs:
            folder = tmp_path_factory.mktemp(kernel.segment)
            started = perf_counter()
            with _config.neuron_cc_flags('--internal-print-after=hbm_usage'):
                neff, outputs = helper['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                        simulate_compiled=True)
            assert Path(neff).stat().st_size > 0
            log = (folder / 'log-neuron-cc.txt').read_text()
            assert '--target trn2' in log and '--lnc 1' in log and 'bir_sim finished' in log
            graph, = (folder / 'sg00').glob('bir_debug.*after-hbm_usage*.json')
            function, = json.loads(graph.read_text())['functions']
            memory = [item for item in function['allocations'] if item.get('Skind') != 'register']
            report(kernel, dict(function, allocations=memory), folder, helper, perf_counter() - started)
            names = [item['debug']['tensor_name'] for item in memory if item['kind'] == 'ExternalInput']
            paths = [graph.parent / f'value_output_{idx}-birsim.npy' for idx in range(len(outputs))]
            programs[kernel.function] = graph, names, paths
            return outputs
        graph, names, paths = programs[kernel.function]
        for name, arg in zip(names, args, strict=True):
            np.save(graph.parent / f'{name}.npy', arg)
        for path in paths:
            path.unlink()
        result = subprocess.run([root / 'starfish/bin/walrus_driver', '-i', graph, '--pass=bir_sim',
                                 '--enable-birsim=true', '--mem-mode=physical', '--enable-check-outputs=false',
                                 f'--program-dir={graph.parent.parent}', '--jobs=1',
                                 f'--act-root-json={root}/pwp/pwp_bin_trainium/act_info.json'], cwd=graph.parent,
                                check=True, capture_output=True, text=True, timeout=60,
                                env=dict(os.environ, OMP_NUM_THREADS='1'))
        assert 'bir_sim_0 finished' in result.stdout + result.stderr
        return tuple(np.load(path) for path in paths)

    return compiled


def _run(model, data, backend, *, batch_plan=None):
    from neuron_sim.render.lighting import shadow_resident

    state = {name: np.empty_like(getattr(data, name)) for name in step_shadow.BINDING.writes}
    trace = []

    def launch(kernel, *values):
        args = []
        for value, shape, dtype in zip(values, kernel.shapes, kernel.dtypes, strict=True):
            assert value.dtype == dtype
            args.append(value.reshape(shape))
        trace.append(kernel.segment)
        return backend(kernel, *args)

    for start in range(0, data.nenv, 128):
        rows = min(128, data.nenv - start)
        plan = batch_plan or shadow_resident.build(model, rows=rows)
        indices = start + np.arange(128) % rows
        inputs = {name: getattr(data, name)[indices] for name in plan.inputs}
        published = plan.execute(inputs, plan.constants, launch)
        assert published.keys() == state.keys()
        for name, chunks in published.items():
            dest = state[name][start:start + rows]
            written = np.zeros(dest.shape[:4], bool)
            for span, value in chunks:
                where = np.unravel_index(np.arange(span.start, span.start + span.count), (rows, *dest.shape[2:4]))
                index = (where[0], span.camera, *where[1:])
                assert not written[index].any()
                written[index] = True
                block = value.reshape(128, *dest.shape[4:])[:span.count]
                assert block.dtype == (np.float32 if dest.dtype == np.float32 else np.int32)
                if dest.dtype == bool:
                    assert np.isin(block, [0, 1]).all()
                dest[index] = block
            assert written.all()
    assert set(LEAVES) <= set(trace)
    assert trace.count('render_shadow_step') == model.nlight * trace.count('shadow_lighting')
    return state


@pytest.fixture(scope='module')
def scene(tmp_path_factory):
    source = _scene(tmp_path_factory.mktemp('shadow'), reverse=True)
    sim = Sim(source, 1, 'sim')
    step_shadow.enable(sim)
    frames = [(shadow_reference(source, states, tick, np.float32), states[0].qpos.astype(np.float32))
              for tick, states in shadow_trajectory(source, 1)]
    check_shadow_boundaries([ref for ref, _ in frames])
    return sim, frames


def _compare(state, expected, boundary=None):
    for name, actual in state.items():
        target = getattr(expected, name)
        assert actual.dtype == target.dtype
        if boundary is not None and name in ('shadow_visibility', 'shadow_ray_geomid'):
            actual, target = actual[~boundary], target[~boundary]
        if boundary is not None and name == 'shadow_rgb':
            same = np.all(state['shadow_visibility'] == expected.shadow_visibility, axis=-1)
            actual, target = actual[same], target[same]
        if target.dtype == np.float32:
            _ratio(actual, target)
        else:
            assert_array_equal(actual, target)


@pytest.fixture(scope='module')
def sequence(scene, backend):
    sim, frames = scene
    data = sim._data
    results = {}
    for tick in (0, 6, 12, 20, 28, 48):
        reference, qpos = frames[tick]
        data = data.replace(qpos=qpos[None])
        state = _run(sim._model, data, backend)
        _compare(state, step_shadow.run(sim._model.cast(np.float32), data))
        _check(state, reference, slice(None))
        results[tick] = state
        data = data.replace(**state)
    return results


@pytest.mark.parametrize('tick,red,blue', [(0, False, True), (6, True, True), (12, False, True),
                                           (20, True, True), (28, True, False), (48, True, True)])
def test_center(sequence, tick, red, blue):
    rgb = sequence[tick]['shadow_rgb'][0, 0, 0, 16]
    assert_array_equal(rgb > 0, [red, True, blue])
    assert rgb[1] == .125


@pytest.mark.parametrize('fault', ['stale', 'identity', 'missing', 'unshaded'])
def test_reject_fault(scene, sequence, fault):
    _, frames = scene
    state = sequence[12].copy()
    if fault == 'stale':
        state.update(sequence[6])
    elif fault == 'identity':
        for name in ('shadow_visibility', 'shadow_ray_geomid'):
            state[name] = state[name][..., ::-1]
    elif fault == 'missing':
        del state['shadow_rgb']
    else:
        state['shadow_rgb'] = sequence[6]['shadow_rgb']
    with pytest.raises((AssertionError, KeyError)):
        _check(state, frames[12][0], slice(None))


@pytest.mark.parametrize('rows', [7, 129])
def test_mixed_rows(scene, backend, rows):
    sim, frames = scene
    model = sim._model.cast(np.float32)
    data = launcher.bind_batch(model, loader.make_data(model, rows, np.float32))
    ticks = np.arange(rows) % len(frames) if rows > 128 else np.array([6, 12, 28, 48, 0, 20, 12])
    ticks[-1] = 28
    data = data.replace(qpos=np.stack([frames[tick][1] for tick in ticks]))
    state = _run(model, data, backend)
    refs = [frames[tick][0] for tick in ticks]
    check_shadow_boundaries(refs)
    boundary = np.concatenate([ref.boundary[:, np.argsort(ref.light_id)] for ref in refs])
    _compare(state, step_shadow.run(model, data), boundary.transpose(0, 2, 1)[:, None, None])
    for index, tick in enumerate(ticks):
        _check(state, frames[tick][0], slice(index, index + 1))


def test_unchanged_neighbors(scene, backend):
    sim, frames = scene
    model = sim._model.cast(np.float32)
    data = launcher.bind_batch(model, loader.make_data(model, 7, np.float32))
    first = None
    for tick in (2, 3, 4):
        ticks = [tick, 12, 28, 48, 0, 20, 6]
        data = data.replace(qpos=np.stack([frames[index][1] for index in ticks]))
        state = _run(model, data, backend)
        _compare(state, step_shadow.run(model, data))
        _check(state, frames[tick][0], slice(0, 1))
        if first is None:
            first = state
        else:
            for name, value in state.items():
                assert_array_equal(value[1:], first[name][1:])
        data = data.replace(**state)
    assert not np.array_equal(first['shadow_visibility'][0], state['shadow_visibility'][0])


@pytest.mark.simulator
def test_crossed_sources(scene, backend):
    from neuron_sim.render.lighting import shadow_resident

    sim, frames = scene
    reference, qpos = frames[12]
    plan = shadow_resident.build(sim._model, rows=1)
    steps = list(plan.steps)
    left, right = [index for index, step in enumerate(steps) if step.kernel.segment == 'render_shadow_step']
    for index, other in ((left, right), (right, left)):
        ports = dict(steps[index].inputs, source=plan.steps[other].inputs['source'])
        steps[index] = replace(steps[index], inputs=ports)
    state = _run(sim._model, sim._data.replace(qpos=qpos[None]), backend, batch_plan=replace(plan, steps=tuple(steps)))
    with pytest.raises(AssertionError, match='frame=12'):
        _check(state, reference, slice(None))


@pytest.mark.simulator
def test_build_without_host_shader(scene, monkeypatch, backend):
    from neuron_sim.render.lighting import shadow_resident

    sim, _ = scene
    monkeypatch.delattr(step_shadow, '_shader')
    monkeypatch.delattr(step_shadow, '_lights')
    plan = shadow_resident.build(replace(sim._model), rows=1)
    shade, = (step for step in plan.steps if step.kernel.segment == 'shadow_lighting')
    assert shade.outputs['rgb'] == plan.commits['shadow_rgb'][0].value


@pytest.mark.simulator
def test_missing_commit(scene, sequence):
    from neuron_sim.render.lighting import shadow_resident

    sim, _ = scene
    plan = shadow_resident.build(sim._model, rows=1)
    assert plan.commits.keys() == sequence[0].keys()
    with pytest.raises(ValueError, match='incomplete SHADOW commit'):
        replace(plan, commits={name: spans for name, spans in plan.commits.items() if name != 'shadow_rgb'})
    with pytest.raises(ValueError, match='incomplete SHADOW commit'):
        replace(plan, commits=dict(plan.commits, shadow_visibility=()))
