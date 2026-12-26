"""Check public endpoint frames, including actual compiled render pose export outputs."""

from contextlib import nullcontext

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from neuron_sim.render.export import step_pose_export as export
from neuron_sim.sim import Sim
from neuron_sim.render.export.render_pose_export import reference as numpy_ref
from tests.support.cases.pose_export_step_reference import RESET_STEP, initial_state, reference, scene
from tests.sensors.observation.test_orientation_history_view import _compile


def _selection(model, reverse):
    objects = []
    for kind, count in [('body', model.nbody), ('geom', model.ngeom), ('cam', model.ncam)]:
        for index in range(count):
            obj = getattr(model, kind)(index)
            body = index if kind == 'body' else int(obj.bodyid[0])
            objects.append((len(objects), kind, index, obj.name, body, True))
    return objects[1::2] + objects[::2][::-1] if reverse else objects


def _values(model, ids, generation):
    order = np.argsort([model.joint(name).id for name in ('travel', 'turn', 'roll')])
    pos, vel = initial_state(ids, generation)
    return dict(qpos=pos[:, order].astype(np.float32), qvel=vel[:, order].astype(np.float32))


def _check(frame, objects, step, ids, resets, updated=True):
    target = reference(step, ids, resets)
    assert frame.objects == tuple(objects)
    np.testing.assert_array_equal(frame.generation, target.generation)
    np.testing.assert_array_equal(frame.frame, step - target.generation * RESET_STEP)
    np.testing.assert_array_equal(frame.time, target.time)
    np.testing.assert_array_equal(frame.updated, updated)
    maximum = 0.
    for axis, actual in enumerate((frame.xpos, frame.xmat)):
        expected = np.stack([target.poses[kind, name][axis] for _, kind, _, name, _, _ in objects], axis=1)
        assert actual.shape == expected.shape and actual.dtype == np.float32
        ratio = np.abs(actual - expected) / ((np.abs(expected) + 1) * 16 * np.finfo(np.float32).eps)
        assert ratio.max() <= 1, (step, axis, ratio.max())
        maximum = max(maximum, float(ratio.max()))
    return maximum


@pytest.mark.parametrize('level', [pytest.param('reference', marks=pytest.mark.simulator),
                                   pytest.param('nki', marks=pytest.mark.simulator),
                                   pytest.param('trn2', marks=[pytest.mark.simulator, pytest.mark.compiled])])
@pytest.mark.parametrize('nenv,reverse', [(1, False), (7, True), (129, True)])
def test_endpoints(level, nenv, reverse, monkeypatch, tmp_path, record_property):
    from tests.support.kernel_contract_checks import simulator_only
    from neuron_sim.render.export.render_pose_export.kernel import PoseKernel

    model = mujoco.MjModel.from_xml_string(scene(reverse))
    sim = Sim(model, nenv=nenv, device='reference' if level == 'reference' else 'sim')
    replay_model = loader.put_model(model).cast(np.float32)
    objects = _selection(model, reverse)
    keys = [(obj[1], obj[2]) for obj in objects] if reverse else None
    envs = np.arange(nenv)
    resets = envs[::-3]
    sim.reset(**_values(model, envs, 0))
    calls, entries = [], []
    original, simulate = PoseKernel.run, PoseKernel.simulate_batch
    replay = None

    def observe(kernel, entry, launch):
        entries.append(entry)
        return original(kernel, entry, launch)

    def execute(kernel, *args):
        nonlocal replay
        calls.append(kernel.segment)
        if level == 'nki':
            return simulate(kernel, *args)
        assert level == 'trn2'
        if replay is None:
            outputs, replay = _compile(kernel, args, tmp_path)
            return outputs
        return replay(args)

    monkeypatch.setattr(PoseKernel, 'run', observe)
    monkeypatch.setattr(PoseKernel, 'simulate_batch', execute)
    maximum = 0.
    history = []
    for step in range(6):
        ids = np.roll(envs, step)
        with simulator_only() if level == 'nki' else nullcontext():
            if step:
                sim.step()
                records = launcher.last_run()['steps']
                assert [item['segment'] for item in records].count('step_pose_export') == 1
                assert records[-1]['segment'] == 'step_pose_export'
                if level != 'reference':
                    leaves = [leaf['kernel'] for leaf in records[-1]['steps']]
                    assert leaves == ['render_pose_export'] * ((nenv + 127) // 128)
            else:
                export.enable(sim, keys)
        before = export.read(sim, ids)
        maximum = max(maximum, _check(before, objects, step, ids, resets if step > RESET_STEP else ()))
        if step == RESET_STEP:
            export.reset(sim, resets, **_values(model, resets, 1))
        frame = export.read(sim, ids)
        updated = np.isin(ids, resets) if step == RESET_STEP else True
        maximum = max(maximum, _check(frame, objects, step, ids, resets, updated))
        history.append((frame, ids, updated))
        if level != 'reference':
            expected = numpy_ref.run(replay_model, entries[-1])
            for name in ('time', 'xpos', 'xmat'):
                np.testing.assert_array_equal(getattr(frame, name), getattr(expected, 'render_' + name)[ids])
    for step, (frame, ids, updated) in enumerate(history):
        _check(frame, objects, step, ids, resets, updated)
    assert calls == ['render_pose_export'] * (0 if level == 'reference' else 7 * ((nenv + 127) // 128))
    record_property('max_bound_ratio', maximum)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [0, 1])
def test_empty_selection(nenv):
    sim = Sim(mujoco.MjModel.from_xml_string(scene()), nenv=nenv, device='sim')
    export.enable(sim, [])
    sample = export.read(sim)
    assert sample.objects == ()
    assert sample.xpos.shape == (nenv, 0, 3) and sample.xmat.shape == (nenv, 0, 3, 3)
    np.testing.assert_array_equal(sample.frame, np.zeros(nenv, np.int64))


@pytest.mark.simulator
def test_selected_objects():
    model = mujoco.MjModel.from_xml_string(scene())
    sim = Sim(model, device='sim')
    ids = np.arange(1)
    sim.reset(**_values(model, ids, 0))
    objects = _selection(model, False)
    selected = [objects[index] for index in (-1, 3, 5)]
    with pytest.raises(ValueError, match='duplicate'):
        export.enable(sim, [('body', 0)] * 2)
    export.enable(sim, [(obj[1], obj[2]) for obj in selected])
    sim.step()
    _check(export.read(sim), selected, 1, ids, ())


@pytest.mark.parametrize('device', ['reference', pytest.param('sim', marks=pytest.mark.simulator)])
def test_multistep_and_snapshot(device):
    model = mujoco.MjModel.from_xml_string(scene())
    sim = Sim(model, nenv=7, device=device)
    ids = np.arange(7)
    sim.reset(**_values(model, ids, 0))
    export.enable(sim)
    sim.step(2)
    assert sum(item['segment'] == 'step_pose_export' for item in launcher.last_run()['steps']) == 2
    sample = export.read(sim)
    sample.frame[:] = -1
    sample.xpos.fill(0)
    sim.forward()
    assert all(item['segment'] != 'step_pose_export' for item in launcher.last_run()['steps'])
    sim.step(0)
    _check(export.read(sim), _selection(model, False), 2, ids, ())


@pytest.mark.parametrize('fault', ['stale', 'mapping'])
def test_reject_bad_publication(fault):
    model = mujoco.MjModel.from_xml_string(scene(True))
    sim = Sim(model, nenv=7)
    ids = np.arange(7)
    sim.reset(**_values(model, ids, 0))
    export.enable(sim)
    previous = export.read(sim)
    sim.step()
    current = export.read(sim)
    objects = _selection(model, False)
    _check(current, objects, 1, ids, ())
    if fault == 'stale':
        current = current._replace(xmat=previous.xmat)
    else:
        current = current._replace(xpos=current.xpos[:, ::-1])
    with pytest.raises(AssertionError):
        _check(current, objects, 1, ids, ())
