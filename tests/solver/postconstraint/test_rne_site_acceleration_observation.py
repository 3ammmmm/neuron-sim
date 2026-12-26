"""Observe post-constraint acceleration at offset sites, in world and local axes."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.launcher import run_segment
from tests.sensors.core.test_postconstraint_sensor_acc_frame_chain import _execute
from tests.runtime.test_layout_constraint_cases import kernel_compare, runner

POST = 'rne_postconstraint'
FRAME = 'sensor_acc_frame'
TOLS = kernel_compare.metrics.CaseTolerances(kernel_compare.metrics.Tolerances.load(), {})


def _model(fixed):
    mount = '''<inertial pos=".05 -.07 .09" mass=".6" diaginertia=".03 .04 .05"/>
        <site name="tip" pos=".43 -.28 .16" euler="31 -24 58"/>
        <site name="other" pos="-.18 .26 .35" euler="31 -24 58"/>'''
    if fixed:
        mount = f'''<inertial pos="-.1 .02 .04" mass="1" diaginertia=".1 .12 .15"/>
          <body name="fixed" pos=".22 .1 -.15" euler="-21 13 34">{mount}</body>'''
    target = 'fixed' if fixed else 'rotor'
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option gravity="0 0 0"/>
      <worldbody><body name="base" euler="17 -28 9"><freejoint/>
        <inertial pos=".1 .2 -.03" mass="2" diaginertia=".2 .3 .4"/>
        <body name="rotor" pos=".3 -.1 .2"><joint axis="1 -2 3"/>{mount}</body>
      </body></worldbody>
      <sensor>
        <framelinacc name="world" objtype="site" objname="tip"/>
        <accelerometer name="local" site="tip"/>
        <clock name="guard"/>
        <frameangacc name="angular" objtype="site" objname="tip"/>
        <framelinacc name="shifted" objtype="site" objname="other"/>
        <framelinacc name="com" objtype="body" objname="{target}"/>
      </sensor></mujoco>''')


def _source(mjm, index, change_tail):
    data = mujoco.MjData(mjm)
    mode = index % 7
    data.qpos[-1] = .47 + .003 * (index // 7)
    if mode in (0, 1, 5):
        data.qvel[-1] = -1.75 if mode == 1 else 1.75
    if mode == 5:
        data.qvel[:6] = (.25, -.5, .1, -.75, .5, .25)
    mujoco.mj_forward(mjm, data)
    data.qacc[:] = 0
    if mode in (2, 3, 5):
        data.qacc[-1] = -2.25 if mode == 3 else 2.25
    if mode in (4, 5):
        data.qacc[:3] = (.75, -1.5, 2.)
    if mode == 5:
        data.qacc[3:6] = (.5, -.25, .75)
    if change_tail:
        data.qacc[-1] += 3.5
    data.sensordata[:] = np.nan
    mujoco.mj_rnePostConstraint(mjm, data)
    mujoco.mj_sensorAcc(mjm, data)
    assert data.flg_rnepost and not data.warning.number.any()
    return data


def _case(mjm, sources, segment):
    seg = runner.seglib.get(segment)
    expected = [{'dense': {name: getattr(source, name) for name in seg.writes}} for source in sources]
    return runner.Case(seg, segment, 'offset_site_acceleration', 'site.xml', None, len(sources), 0, 0, 1,
                       mjm, mjm, [], expected, {})


def _compare(mjm, sources, segment, actual, numpy_ref, record_property):
    case = _case(mjm, sources, segment)
    seg = case.seg
    got = {name: getattr(actual, name) for name in seg.writes}
    replay = {name: getattr(numpy_ref, name) for name in seg.writes}
    checks = runner.compare(case, got, TOLS, 'float32', 'float32')
    checks += kernel_compare.kernel_vs_reference(case, got, replay, TOLS)
    assert len(checks) == 2 * len(seg.writes)
    for check in checks:
        assert check.ok, check.line()
    for name, value in got.items():
        assert value.dtype == np.float32 and np.isfinite(value).all()
        answer = np.stack([row['dense'][name] for row in case.expected])
        if seg.index:
            indices = seg.index(mjm)[name]
            value, answer = value[:, indices], answer[:, indices]
            replay[name] = replay[name][:, indices]
        record_property(name + '_ratio', _close(value, answer))
        record_property(name + '_C', float(np.max(abs(value - answer))))
        record_property(name + '_numpy_ref', float(np.max(abs(value - replay[name]))))


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def backend(request):
    return request.param


@pytest.fixture(scope='module', params=[False, True], ids=['rotor', 'fixed'])
def scene(request, backend, tmp_path_factory, record_testsuite_property):
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint
    from neuron_sim.sensors.core.sensor_acc_frame import kernel as sensor_acc_frame

    mjm = _model(request.param)
    model = loader.put_model(mjm).cast(np.float32)

    def observe(nenv, change_tail=False):
        folder = tmp_path_factory.mktemp('site')
        sources = [_source(mjm, index, change_tail and index == nenv - 1) for index in range(nenv)]
        entry = loader.put_data(mjm, sources, model, np.float32)
        for name in (*rne_postconstraint.BINDING.writes, 'sensordata'):
            getattr(entry, name).fill(np.nan)
        guard = mjm.sensor('guard').adr[0]
        entry.sensordata[:, guard] = -1 - np.arange(nenv)
        post = _execute(rne_postconstraint, model, entry, backend, folder, record_testsuite_property)
        result = _execute(sensor_acc_frame, model, post, backend, folder, record_testsuite_property)
        np.testing.assert_array_equal(result.sensordata[:, guard], -1 - np.arange(nenv))
        _compare(mjm, sources, POST, post, run_segment(model, entry, POST, device='reference'),
                 record_testsuite_property)
        _compare(mjm, sources, FRAME, result, run_segment(model, post, FRAME, device='reference'),
                 record_testsuite_property)
        return result, sources

    return mjm, observe


@pytest.fixture(scope='module')
def mixed(scene):
    return scene[1](7)


def _read(mjm, result, name):
    start = mjm.sensor(name).adr[0]
    return result.sensordata[:, start:start + 3]


def _close(actual, expected):
    ratio = np.max(kernel_compare.metrics.scaled(actual, expected, 1.)) / (16 * np.finfo(np.float32).eps)
    assert ratio <= 1, ratio
    return float(ratio)


def test_single(scene):
    scene[1](1)


def test_direction_and_offset(scene, mixed):
    mjm, _ = scene
    result, _ = mixed
    world = _read(mjm, result, 'world')
    angular = _read(mjm, result, 'angular')
    delta = world - _read(mjm, result, 'shifted')
    _close(delta[0], delta[1])
    _close(delta[2], -delta[3])
    _close(angular[2], -angular[3])
    assert angular[2].any() and np.all(np.linalg.norm(delta[[0, 2, 5]], axis=1) > 0)
    _close(world[4], np.array([.75, -1.5, 2.]))
    np.testing.assert_array_equal(world[6], 0)


def test_local_axes(scene, mixed):
    mjm, _ = scene
    result, sources = mixed
    rotation = np.stack([source.site('tip').xmat for source in sources]).reshape(-1, 3, 3)
    local = _read(mjm, result, 'local')
    world = _read(mjm, result, 'world')
    _close(np.einsum('eij,ej->ei', rotation, local), world)
    assert not np.array_equal(local[4], world[4])


@pytest.mark.parametrize('fault', ['radial', 'tangential', 'com'])
def test_reject_wrong_origin(scene, mixed, fault):
    mjm, _ = scene
    result, sources = mixed
    index = {'radial': 0, 'tangential': 2, 'com': 5}[fault]
    source = sources[index]
    wrong = result.sensordata[index:index + 1].copy()
    start = mjm.sensor('world').adr[0]
    if fault == 'com':
        wrong[0, start:start + 3] = source.sensor('com').data
    else:
        body = mjm.site('tip').bodyid[0]
        offset = source.site('tip').xpos - source.xipos[body]
        omega = source.cvel[body, :3]
        radial = np.cross(omega, np.cross(omega, offset))
        tangent = np.cross(source.cacc[body, :3], offset)
        wrong[0, start:start + 3] -= radial if fault == 'radial' else tangent
    case = _case(mjm, [source], FRAME)
    check, = runner.compare(case, {'sensordata': wrong}, TOLS, 'float32', 'float32')
    assert not check.ok and check.err > check.tol, check.line()


def test_tail_and_repeat(scene):
    from neuron_sim.solver.postconstraint.rne_postconstraint import kernel as rne_postconstraint

    _, observe = scene
    baseline, _ = observe(129)
    changed, _ = observe(129, change_tail=True)
    repeat, _ = observe(129)
    for name in (*rne_postconstraint.BINDING.writes, 'sensordata'):
        value = getattr(baseline, name)
        np.testing.assert_array_equal(value, getattr(repeat, name))
        np.testing.assert_array_equal(value[:-1], getattr(changed, name)[:-1])
    for name in ('cacc', 'sensordata'):
        assert not np.array_equal(getattr(baseline, name)[-1], getattr(changed, name)[-1])
