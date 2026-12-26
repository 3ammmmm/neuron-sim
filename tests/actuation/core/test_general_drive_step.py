"""Frame boundaries against MuJoCo and independent two-port pressure balances, then the kernel.

The kernel part runs drive frames from the public simulator entry and as compiled trn2 programs.
"""

import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from neuron_sim.actuation.core.general_drive_step import static as spec
from neuron_sim.actuation.core.general_drive_step import reference as general_drive_step
from neuron_sim.actuation.core.general_drive_step import reference as numpy_ref
from neuron_sim.types import DisableBit
from tests.support import compiled
from tests.support.chip_probe import resources


def _reference_model(drives):
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option timestep="0.125" gravity="0 0 0"/>
      <worldbody><body><joint name="x" type="slide" actuatorfrcrange="-3 3"/>
      <joint name="y" axis="0 1 0"/><geom size="0.5"/></body></worldbody>
      <actuator>{drives}</actuator></mujoco>''')


def _reference_check(actual, expected, dtype, scale=None):
    assert actual.dtype == dtype and actual.shape == expected.shape
    bound = 16 * np.finfo(dtype).eps * (1 + (np.abs(expected) if scale is None else scale))
    ratio = np.max(np.abs(actual.astype(float) - expected) / bound, initial=0.)
    assert ratio <= 1


def _run(model, data):
    before = {name: getattr(data, name).copy() for name in spec.BINDING.reads}
    result = launcher.run_segment(model, data, 'general_drive_step', device='reference')
    for name, snapshot in before.items():
        np.testing.assert_array_equal(getattr(data, name), snapshot)
    for name in vars(data).keys() - set(spec.BINDING.writes):
        assert getattr(result, name) is getattr(data, name)
    return result


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 7])
@pytest.mark.parametrize('clamp', [True, False])
def test_scalar_frames(dtype, nenv, clamp):
    mjm = _reference_model('''
      <general joint="x" gear="2" ctrlrange="-0.5 0.5" gainprm="3" biastype="affine"
               biasprm="-0.75 1 -1" forcerange="-1 1"/>
      <general joint="y" dyntype="filterexact" dynprm="0.5" actearly="true"
               gaintype="affine" gainprm="1 2 -1" biastype="affine" biasprm="0.2 -1 -2"/>
      <motor joint="x" gear="-1"/>
      <general joint="x" dyntype="integrator" actrange="-0.25 0.25" gainprm="2"/>
      <general joint="y" dyntype="filter" dynprm="0.25" ctrlrange="-0.5 0.5"/>''')
    if not clamp:
        mjm.opt.disableflags |= int(DisableBit.CLAMPCTRL)
    model = loader.put_model(mjm)
    sources = [mujoco.MjData(mjm) for _ in range(nenv)]
    for index, source in enumerate(sources):
        source.act[:] = [-0.25 + index / 16, 0.1875, 0.375]
    result = None
    for frame, sign in enumerate([1, 1, -1, -1, 1]):
        for index, source in enumerate(sources):
            source.qpos[:] = [index / 64, -frame / 32]
            source.qvel[:] = [0.125, -0.25]
            source.ctrl[:] = np.array([2, index / 8 + 0.5, -1, 1, -1]) * sign
            mujoco.mj_step1(mjm, source)
        data = loader.put_data(mjm, sources, model, dtype)
        if result is not None:
            data = data.replace(act=result.act, act_dot=result.act_dot)
        result = _run(model, data)
        for source in sources:
            mujoco.mj_step2(mjm, source)
        for name in spec.BINDING.writes:
            expected = np.stack([getattr(source, name) for source in sources])
            _reference_check(getattr(result, name), expected, dtype)
        np.testing.assert_array_equal(result.act[:, 1], [source.act[1] for source in sources])


def _reference_mixed():
    model = loader.put_model(_reference_model('''
      <general joint="x" dyntype="integrator" gainprm="2" group="2"/>
      <motor joint="y" ctrlrange="-0.5 0.5" group="2"/>
      <general joint="x" gainprm="3" biastype="affine" biasprm="-1" forcerange="-1 1"/>
      <motor joint="x"/>
      <general joint="y" dyntype="filter" dynprm="0.5" actearly="true"/>'''))
    return spec.with_chambers(model, [3, 1], area=[[1, 2], [2, 1]], volume0=[[4, 4], [4, 8]],
                              bulk_modulus=[4, 8], valve_coef=[0, 1], leak_coef=[0.5, 0],
                              forcerange=[[-2, 2], [-8, 8]], supply_pressure=9, return_pressure=1, substeps=2)


def _reference(old, ctrl, length, speed, disabled):
    integral, filtered, left, right, cap, rod = old
    command, valve, motor, _, target = ctrl
    filtered += (target - filtered) / 4
    opening = min(0.5, abs(valve))
    active = not disabled and -2 < min(length, length + speed / 8) and max(length, length + speed / 8) < 8
    for offset in (0, 1 / 16):
        leak = (left - right) / 32
        left, right = left - leak, right + leak
        if active:
            position = length + offset * speed
            flow_a = math.sqrt(9 - cap) if valve > 0 else -math.sqrt(cap - 1)
            flow_b = -math.sqrt(rod - 1) if valve > 0 else math.sqrt(9 - rod)
            cap += 0.5 * (opening * flow_a - 2 * speed) / (4 + 2 * position)
            rod += 0.5 * (opening * flow_b + speed) / (8 - position)
    force = np.array([0 if disabled else 2 * integral, np.clip(2 * cap - rod, -8, 8) if active else 0,
                      np.clip(3 * motor - 1, -1, 1), np.clip(left - 2 * right, -2, 2), filtered])
    history = np.array([integral if disabled else integral + command / 8, filtered, left, right, cap, rod])
    rate = (history - old) * 8
    rate[0] = command
    return history, rate, force


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed_restart(dtype, nenv):
    model = _reference_mixed()
    data = loader.make_data(model, nenv, dtype)
    index = np.arange(nenv) % 7
    data.act[:] = [0.25, -0.5, 5, 2, 3, 4]
    data.act[:, 2] += index / 4
    data.actuator_moment[:] = [[1, 0], [-1, 2], [2, 0], [1, -1], [0, 1]]
    data.actuator_length[:, 1] = np.where(index == 6, 7.99, index / 8)
    data.actuator_velocity[:, 1] = 0.25
    old = data.act.astype(float)
    for frame, disabled in enumerate([False, True, False, False]):
        active_model = replace(model, opt=replace(model.opt, disableactuator=4)) if disabled else model
        data.ctrl[:] = np.array([0.5, 2, 0.5, 1, 0.75]) * (-1)**frame
        data.ctrl[:, 1] *= np.where(index % 2, -1, 1)
        expected = [_reference(state, ctrl, length, speed, disabled) for state, ctrl, length, speed in
                    zip(old, data.ctrl.astype(float), data.actuator_length[:, 1].astype(float),
                        data.actuator_velocity[:, 1].astype(float), strict=True)]
        history, rate, force = map(np.stack, zip(*expected, strict=True))
        terms = force[:, :, None] * data.actuator_moment.astype(float)
        load = terms.sum(axis=1)
        load[:, 0] = np.clip(load[:, 0], -3, 3)
        result = _run(active_model, data)
        _reference_check(result.act, history, dtype)
        _reference_check(result.act_dot, rate, dtype, 8 * (np.abs(history) + np.abs(old)))
        _reference_check(result.actuator_force, force, dtype)
        _reference_check(result.qfrc_actuator, load, dtype, np.abs(terms).sum(axis=1))
        held = (index == 6) | disabled
        np.testing.assert_array_equal(result.act[held, 4:], data.act[held, 4:])
        np.testing.assert_array_equal(result.actuator_force[held, 1], 0)
        if disabled:
            np.testing.assert_array_equal(result.act[:, 0], data.act[:, 0])
            np.testing.assert_array_equal(result.actuator_force[:, 0], 0)
        data, old = result, history


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_shared_tendon_limits(dtype):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <worldbody><body><joint name="x" actuatorfrcrange="-3 3"/><geom size="1"/></body></worldbody>
      <tendon><fixed name="link" actuatorfrcrange="-4 4"><joint joint="x" coef="1"/></fixed></tendon>
      <actuator><motor tendon="link" forcerange="-1.5 1.5"/><motor tendon="link"/></actuator>
      </mujoco>''')
    model = spec.with_chambers(loader.put_model(mjm), [0], area=[[1, 1]], volume0=[[1, 1]],
                               bulk_modulus=[1], valve_coef=[0], leak_coef=[0], forcerange=[[-4, 4]],
                               supply_pressure=9, return_pressure=1)
    data = loader.make_data(model, 2, dtype)
    data.act[:] = [[7, 1], [1, 7]]
    data.ctrl[:, 1] = [4, -4]
    data.actuator_moment[:] = 1
    result = _run(model, data)
    np.testing.assert_array_equal(result.actuator_force, [[1.5, 2], [-1.5, -2]])
    np.testing.assert_array_equal(result.qfrc_actuator, [[3], [-3]])
    np.testing.assert_array_equal(result.act, data.act)


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_global_disable_and_replay(dtype):
    model = _reference_mixed()
    data = loader.make_data(model, 3, dtype)
    data.act[:] = [0.25, -0.5, 5, 2, 3, 4]
    data.ctrl[:] = 1
    data.act_dot[:] = 123
    data.actuator_force[:] = data.qfrc_actuator[:] = 99
    paused = _run(replace(model, opt=replace(model.opt, disableflags=int(DisableBit.ACTUATION))), data)
    for name in ('act', 'act_dot'):
        np.testing.assert_array_equal(getattr(paused, name), getattr(data, name))
    for name in ('actuator_force', 'qfrc_actuator'):
        np.testing.assert_array_equal(getattr(paused, name), 0)
    replay, direct = _run(model, paused), _run(model, data)
    for name in spec.BINDING.writes:
        np.testing.assert_array_equal(getattr(replay, name), getattr(direct, name))


@pytest.mark.parametrize('dtype', [np.float64, np.float32])
@pytest.mark.parametrize('drives', ['', '<motor joint="y" gear="-2"/>'])
def test_binding_and_stateless(dtype, drives):
    assert general_drive_step.BINDING is spec.BINDING
    assert spec.STAGES == ('mj_fwdPosition', 'mj_fwdVelocity')
    assert set(spec.BINDING.reads) == {'ctrl', 'act', 'act_dot', 'actuator_length', 'actuator_velocity',
                                      'actuator_moment', 'qfrc_gravcomp'}
    assert set(spec.BINDING.writes) == {'act', 'act_dot', 'actuator_force', 'qfrc_actuator'}
    model = loader.put_model(_reference_model(drives))
    data = loader.make_data(model, 7, dtype)
    data.actuator_moment[:, :, 1] = -2
    data.ctrl[:] = 0.5
    result = _run(model, data)
    assert result.act.shape == (7, 0)
    np.testing.assert_array_equal(result.actuator_force, data.ctrl)
    np.testing.assert_array_equal(result.qfrc_actuator[:, 1], -1 if drives else 0)


def _model(drives, tendon=''):
    source = mujoco.MjModel.from_xml_string(f'''<mujoco><option timestep="0.125"/>
      <worldbody><body><joint name="x" type="slide" actuatorfrcrange="-3 3"/>
      <joint name="y" axis="0 1 0"/><geom size=".3"/></body></worldbody>
      {tendon}<actuator>{drives}</actuator></mujoco>''')
    return loader.put_model(source)


def _mixed(nenv):
    model = _model('''<general joint="x" group="2" dyntype="integrator" gainprm="2"/>
      <motor joint="y" group="2" ctrlrange="-.5 .5"/>
      <general joint="x" gainprm="3" biastype="affine" biasprm="-1 2 -1" forcerange="-1 1"/>
      <motor joint="x"/><general joint="y" dyntype="filter" dynprm=".5" actearly="true"/>''')
    model = spec.with_chambers(model, [3, 1], area=[[1, 2], [2, 1]], volume0=[[4, 4], [4, 8]],
                               bulk_modulus=[4, 8], valve_coef=[.25, 1], leak_coef=[.5, 0],
                               forcerange=[[-2, 2], [-8, 8]], supply_pressure=[10, 9], return_pressure=1, substeps=2)
    data = loader.make_data(model, nenv, np.float32)
    row = np.arange(nenv)
    data.act[:] = [.25, -.5, 5, 2, 3, 4]
    data.act[:, 2] += row / 128
    data.act_dot[:] = np.arange(6) + 17
    data.ctrl[:] = [.5, 2, .5, -.75, .75]
    data.ctrl[1::2, 1] *= -1
    data.actuator_moment[:] = [[1, 0], [-1, 2], [2, 0], [1, -1], [0, 1]]
    data.actuator_length[:, 1] = np.where(row % 7 == 6, 7.99, row / 256)
    data.actuator_velocity[:, 1] = .25
    data.actuator_length[:, 2] = row / 512
    return model, data


def _compiled(kernel, data, tmp_path_factory):
    from nki import _config

    from neuron_sim.runtime import conv as _conv

    compiler = compiled.namespace()
    chunks = {name: [] for name in kernel.output_names}
    for args in kernel.batches(data):
        folder = tmp_path_factory.mktemp('drive')
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            neff, results = compiler['compile_trn2'](kernel.function, *args, artifacts_dir=str(folder),
                                                     simulate_compiled=True)
        stats = resources(folder)
        assert Path(neff).stat().st_size == stats['neff_bytes'] > 0
        assert '--target trn2' in (folder / 'log-neuron-cc.txt').read_text()
        assert 0 < stats['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        for name, array in zip(chunks, results, strict=True):
            assert array.shape == (128, kernel.G, getattr(data, name).shape[1])
            assert array.dtype == np.float32
            chunks[name].append(array.reshape(128 * kernel.G, -1))
    return data.replace(**{name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()})


@pytest.fixture(params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def execute(request, tmp_path_factory):
    def run(model, data):
        from neuron_sim.actuation.core.general_drive_step import kernel as drive
        from neuron_sim.runtime import conv as _conv
        from tests.support import kernel_contract_checks as _testing

        before = {name: getattr(data, name).copy() for name in spec.BINDING.reads}
        with patch.object(numpy_ref, 'run', side_effect=AssertionError('reference fallback')):
            kernel = drive.build(model)
            assert drive.BINDING is spec.BINDING
            assert (kernel.segment, kernel.reads, kernel.writes) == (spec.BINDING.segment, spec.BINDING.reads,
                                                                   spec.BINDING.writes)
            assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
            if request.param == 'nki':
                with _testing.simulator_only():
                    result = launcher.run_segment(model, data, kernel.segment, device='sim')
            else:
                result = _compiled(kernel, data, tmp_path_factory)
        for name, array in before.items():
            np.testing.assert_array_equal(getattr(data, name), array)
        return result

    return run


def _check(model, data, actual, expected):
    scales = {name: np.abs(getattr(expected, name).astype(float)) for name in spec.BINDING.writes}
    terms = expected.actuator_force.astype(float)[:, :, None] * data.actuator_moment
    scales['qfrc_actuator'] = np.abs(terms).sum(axis=1)
    if hasattr(model, 'chamber_id') and not model.opt.disableflags & DisableBit.ACTUATION:
        starts = model.actuator_actadr[model.chamber_id]
        pairs = starts[:, None] + np.arange(2)
        scales['act_dot'][:, pairs] = (scales['act'][:, pairs] + np.abs(data.act[:, pairs])) / model.opt.timestep
        scales['actuator_force'][:, model.actuator_outadr[model.chamber_id]] = (
            scales['act'][:, pairs] * model.chamber_area).sum(axis=2)
    for name, scale in scales.items():
        got, ref = getattr(actual, name), getattr(expected, name)
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        error = np.abs(got.astype(float) - ref)
        ratio = np.max(error / (16 * np.finfo(np.float32).eps * (1 + scale)), initial=0.)
        assert ratio <= 1, (name, ratio)


@pytest.mark.simulator
@pytest.mark.parametrize('nenv', [1, 7, 129])
def test_mixed_frames(execute, nenv):
    model, data = _mixed(nenv)
    reference = data
    control = data.ctrl
    for sign in (1, -1, 1):
        inputs = data.replace(ctrl=sign * control)
        reference = reference.replace(ctrl=inputs.ctrl)
        actual = execute(model, inputs)
        expected = numpy_ref.run(model, reference)
        _check(model, reference, actual, expected)
        np.testing.assert_array_equal(actual.act[6::7, 4:], inputs.act[6::7, 4:])
        np.testing.assert_array_equal(actual.actuator_force[6::7, 1], 0)
        data, reference = actual, expected


@pytest.mark.simulator
@pytest.mark.parametrize('global_pause', [False, True])
def test_restore(execute, global_pause):
    model, data = _mixed(7)
    flags = dict(disableflags=int(DisableBit.ACTUATION)) if global_pause else dict(disableactuator=4)
    paused = replace(model, opt=replace(model.opt, **flags))
    data.actuator_force[:] = data.qfrc_actuator[:] = 99
    actual = execute(paused, data)
    expected = numpy_ref.run(paused, data)
    _check(paused, data, actual, expected)
    if global_pause:
        for name in ('act', 'act_dot'):
            np.testing.assert_array_equal(getattr(actual, name).view('I'), getattr(data, name).view('I'))
        for name in ('actuator_force', 'qfrc_actuator'):
            np.testing.assert_array_equal(getattr(actual, name), 0)
    else:
        np.testing.assert_array_equal(actual.act[:, [0, 4, 5]], data.act[:, [0, 4, 5]])
        np.testing.assert_array_equal(actual.actuator_force[:, :2], 0)
        np.testing.assert_array_equal(actual.act_dot[:, 0], data.ctrl[:, 0])
    _check(model, expected, execute(model, actual), numpy_ref.run(model, expected))


@pytest.mark.simulator
@pytest.mark.parametrize('kind', ['filter', 'filterexact', 'integrator'])
def test_scalar(execute, kind):
    model = _model(f'''<motor joint="x"/><general joint="y" dyntype="{kind}" dynprm=".5" actearly="true"
       actrange="-.4 .4" ctrlrange="-.75 .75" gaintype="affine" gainprm="2 1 -1" biastype="affine"
       biasprm=".25 -1 2"/><general joint="x" dyntype="integrator"/>''')
    data = loader.make_data(model, 7, np.float32)
    data.act[:] = [.375, -.25]
    data.ctrl[:] = [.5, 2, -.75]
    data.ctrl[1::2] *= -1
    data.ctrl[3, 0] = np.nan
    data.actuator_length[:] = .5
    data.actuator_velocity[:] = -.125
    data.actuator_moment[:] = [[1, 0], [0, 2], [-1, 0]]
    actual = execute(model, data)
    _check(model, data, actual, numpy_ref.run(model, data))
    np.testing.assert_array_equal(actual.act[:, 1], data.act[:, 1] + .125 * actual.act_dot[:, 1])
    np.testing.assert_array_equal(actual.actuator_force[:, 2], data.act[:, 1])


@pytest.mark.simulator
@pytest.mark.parametrize('drives', ['', '<motor joint="y"/>', '<muscle joint="x" lengthrange="-1 1"/>'])
def test_basic(execute, drives):
    model = _model(drives)
    data = loader.make_data(model, 7, np.float32)
    data.ctrl[:] = .5
    data.act[:] = .25
    data.actuator_moment[:, :, 1] = -2
    _check(model, data, execute(model, data), numpy_ref.run(model, data))


@pytest.mark.simulator
def test_fixed_site(execute):
    source = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><site name="s"/></worldbody>
        <actuator><motor site="s"/></actuator></mujoco>''')
    model = spec.with_chambers(loader.put_model(source), [0], area=[[1, 1]], volume0=[[1, 1]], bulk_modulus=[1],
                               valve_coef=[1], leak_coef=[0], forcerange=[[-5, 5]],
                               supply_pressure=9, return_pressure=1)
    data = loader.make_data(model, 1, np.float32)
    data.act[:] = [3, 2]
    data.ctrl[:] = .5
    _check(model, data, execute(model, data), numpy_ref.run(model, data))


@pytest.mark.simulator
def test_shared_limit(execute):
    model = _model('<motor tendon="t" forcerange="-1.5 1.5"/><motor tendon="t"/>',
                   '<tendon><fixed name="t" actuatorfrcrange="-4 4"><joint joint="x" coef="1"/></fixed></tendon>')
    model = spec.with_chambers(model, [0], area=[[1, 1]], volume0=[[1, 1]], bulk_modulus=[1], valve_coef=[0],
                               leak_coef=[0], forcerange=[[-4, 4]], supply_pressure=9, return_pressure=1)
    data = loader.make_data(model, 2, np.float32)
    data.act[:] = [[7, 1], [1, 7]]
    data.ctrl[:, 1] = [4, -4]
    data.actuator_moment[:, :, 0] = 1
    actual = execute(model, data)
    expected = numpy_ref.run(model, data)
    np.testing.assert_array_equal(expected.actuator_force, [[1.5, 2], [-1.5, -2]])
    _check(model, data, actual, expected)
    np.testing.assert_array_equal(actual.actuator_force[:, 0], [1.5, -1.5])
    np.testing.assert_array_equal(actual.qfrc_actuator[:, 0], [3, -3])


@pytest.mark.simulator
@pytest.mark.parametrize('fault', ['channel', 'duplicate'])
def test_detect_fault(execute, monkeypatch, fault):
    from neuron_sim.rigid.integrators.integrate_euler import kernel as integrate_euler

    model, data = _mixed(7)
    expected = numpy_ref.run(model, data)
    if fault == 'channel':
        pack = integrate_euler._packed
        monkeypatch.setattr(integrate_euler, '_packed', lambda cx, field, pairs: pack(cx, field, pairs[::-1]))
    else:
        advance = integrate_euler._advance_activation

        def twice(*args):
            advance(*args)
            advance(*args)

        monkeypatch.setattr(integrate_euler, '_advance_activation', twice)
    actual = execute(model, data)
    with pytest.raises(AssertionError, match='act'):
        _check(model, data, actual, expected)
