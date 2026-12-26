"""Replay both activation commits from the same entrance, without chaining them."""

import os
import subprocess
from dataclasses import replace
from importlib.util import find_spec
from inspect import signature
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support import compiled
from tests.support import fixtures as testing
from tests.support.cases import general_drive_step_reference as ref
from tests.support.chip_probe import resources

CASES = ['original', 'single', 'tail', 'interleave', 'seed917'] + [
    (axis, index) for axis in ('h', 'tau') for index in range(22, 43) if index != 32]


def _limit_host_threads():
    """Keep compiler thread pools within the container's CPU quota."""
    quota_file = Path('/sys/fs/cgroup/cpu.max')
    if not quota_file.is_file() or not hasattr(os, 'sched_getaffinity'):
        return
    quota, period = quota_file.read_text().split()
    if quota == 'max':
        return
    count = max(1, int(quota) // int(period))
    cpus = sorted(os.sched_getaffinity(0))
    if count < len(cpus):
        start = os.getppid() % len(cpus)
        os.sched_setaffinity(0, (cpus + cpus)[start:start + count])
    for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
                     'BLIS_NUM_THREADS'):
        os.environ.setdefault(variable, '1')


@pytest.fixture(scope='module')
def compiler_threads():
    affinity = os.sched_getaffinity(0)
    with patch.dict(os.environ):
        try:
            _limit_host_threads()
            yield
        finally:
            os.sched_setaffinity(0, affinity)


def schedule_for(case, dtype):
    schedule = ref.workpoint(dtype, {'single': 1, 'tail': 129}.get(case, 7))
    if case == 'seed917':
        rng = np.random.default_rng(917)
        act = rng.uniform(-.5, .5, schedule.initial['act'].shape).astype(dtype)
        ctrl = rng.uniform(-1.5, 1.5, schedule.ctrl.shape).astype(dtype)
        return replace(schedule, initial={**schedule.initial, 'act': act}, ctrl=ctrl)
    base = schedule.xml[0]
    if case == 'interleave':
        other = base.replace('0.015625', '0.0234375')
        return replace(schedule, xml=(base, other, base, other, other, base, other))
    if isinstance(case, tuple):
        axis, index = case
        original = 1 / 128 if axis == 'h' else 1 / 64
        variant = base.replace(str(original), str(original * index / 32))
        return replace(schedule, xml=(variant,) * len(schedule.ctrl))
    return schedule


def _frame(data):
    return {name: getattr(data, name).copy() for name in ref.FIELDS}


def rollout(schedule, execute):
    from neuron_sim.actuation.core.general_drive_step import kernel as general_drive_step
    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler

    models = {xml: loader.put_model(mujoco.MjModel.from_xml_string(xml)).cast(np.float32)
              for xml in dict.fromkeys(schedule.xml)}
    data = loader.make_data(models[schedule.xml[0]], schedule.ctrl.shape[1], np.float32)
    data = data.replace(**{name: value.copy() for name, value in schedule.initial.items()})
    drive_frames, euler_frames = [], []
    for xml, ctrl in zip(schedule.xml, schedule.ctrl, strict=True):
        model = models[xml]
        data = data.replace(ctrl=ctrl.copy())
        for segment in ('kinematics', 'com_pos', 'crb', 'factor_m', 'transmission', 'velocity',
                        'com_vel', 'passive', 'rne'):
            data = launcher.run_segment(model, data, segment, device='reference')
        driven = execute(general_drive_step, model, data)
        inputs = launcher.run_segment(model, driven.replace(act=data.act), 'acceleration', device='reference')
        inputs = inputs.replace(qacc=inputs.qacc_smooth.copy(), qfrc_constraint=np.zeros_like(inputs.qfrc_constraint))
        inputs = launcher.run_segment(model, inputs, 'check_state', device='reference')
        integrated = execute(integrate_euler, model, inputs)
        euler_frames.append(_frame(integrated))
        data = integrated.replace(act=driven.act)
        drive_frames.append(_frame(data))
    return drive_frames, euler_frames


def check_case(case, execute):
    schedule = schedule_for(case, np.float32)
    reference = ref.replay(schedule)
    ref.check_replay(schedule, reference)
    double = schedule_for(case, np.float64)
    ref.check_replay(double, ref.replay(double))
    drive, euler = rollout(schedule, execute)
    for frames in (drive, euler):
        ref.check_replay(schedule, frames)
        for actual, expected in zip(frames, reference, strict=True):
            for segment, names in ref.CHECKS.items():
                testing.assert_fields(actual, {name: expected[name] for name in names}, segment, dtype=np.float32)
    if case == 'original':
        source = mujoco.MjModel.from_xml_string(schedule.xml[0])
        state = mujoco.MjData(source)
        for name, values in schedule.initial.items():
            getattr(state, name)[:] = values[5]
        for ctrl in schedule.ctrl[:2]:
            state.ctrl[:] = ctrl[5]
            mujoco.mj_step(source, state)
        for frames in (drive, euler):
            assert frames[0]['act'][0, 1] == .5 and abs(frames[1]['act'][0, 1]) < .5
            assert [frame['act_dot'][0, 1] for frame in frames[:2]] == [144, -128]
        values = dict(drive=float(drive[1]['act'][5, 1]), euler=float(euler[1]['act'][5, 1]),
                      numpy_ref=float(reference[1]['act'][5, 1]), mujoco=float(state.act[1]))
        return values


def nki_run(module, model, data):
    from tests.support import kernel_contract_checks as _testing

    with _testing.simulator_only():
        return launcher.run_segment(model, data, module.BINDING.segment, device='sim')


def _compile(kernel, args, folder):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled.namespace()
    with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb,hbm_usage'):
        neff, first = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                               simulate_compiled=True)
    assert Path(neff).stat().st_size and '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
    stats = resources(folder)
    assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
    work = folder / 'sg00'
    graph, = work.glob('bir_debug.*after-hbm_usage*.json')
    root = Path(find_spec('neuronxcc').origin).parent
    (folder / 'pwp_jsons').symlink_to(root / 'pwp/pwp_jsons', target_is_directory=True)
    names = tuple(signature(kernel.function).parameters)[:len(args)]
    outputs = [work / f'value_output_{index}-birsim.npy' for index in range(len(first))]

    def replay(*batch):
        for name, array in zip(names, batch, strict=True):
            path = work / f'{name}.npy'
            assert path.exists()
            np.save(path, array)
        for path in outputs:
            path.unlink()
        subprocess.run([root / 'starfish/bin/walrus_driver', '-i', graph, '--pass=bir_sim', '--enable-birsim=true',
                        '--mem-mode=physical', '--enable-check-outputs=false', f'--program-dir={folder}',
                        f'--act-root-json={work / "act_info.json"}'], cwd=work, check=True, timeout=30)
        return tuple(np.load(path) for path in outputs)

    for actual, expected in zip(replay(*args), first, strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)
    return replay


@pytest.mark.simulator
@pytest.mark.parametrize('case', CASES, ids=str)
@pytest.mark.parametrize('level', ['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def test_replay(case, level, tmp_path_factory, compiler_threads):
    programs = {}

    def trn2_run(module, model, data):
        kernel = module.build(model)
        if kernel.build_key not in programs:
            programs[kernel.build_key] = _compile(kernel, next(kernel.batches(data)), tmp_path_factory.mktemp('exact'))
        with patch.object(kernel, 'simulate_batch', programs[kernel.build_key]):
            return kernel.simulate(data)

    check_case(case, nki_run if level == 'nki' else trn2_run)


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['stale', 'ordinary', 'duplicate'])
def test_nki_fault(monkeypatch, fault):
    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler

    advance = integrate_euler._advance_activation

    def broken(cx, rate, groups, step):
        if fault == 'duplicate':
            advance(cx, rate, groups, step)
        advance(cx, rate, groups, step)

    if fault == 'stale':
        monkeypatch.setattr(integrate_euler, 'exp', lambda arg: np.exp(-.5))
    elif fault == 'ordinary':
        monkeypatch.setattr(integrate_euler, 'exp', lambda arg: 1 + arg)
    else:
        monkeypatch.setattr(integrate_euler, '_advance_activation', broken)
    with pytest.raises(AssertionError, match='act'):
        check_case(('tau', 40), nki_run)
