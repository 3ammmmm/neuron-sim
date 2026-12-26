from time import perf_counter

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from tests.support.segment_chip_measure import metrics

pytestmark = pytest.mark.chip

RULES = metrics.Tolerances.load()
FIELDS = {'rne': 'qfrc_bias', 'passive_gravcomp': 'qfrc_gravcomp'}
VERTICAL = (0, 0, -9.75)
OBLIQUE = (4, -6, -3)
PARTIAL = (.5, 0, .875)
ZERO = (0, 0, 0)
CONFIG = {'vertical': (VERTICAL, PARTIAL), 'oblique': (OBLIQUE, PARTIAL), 'zero': (ZERO, PARTIAL),
          'off': (OBLIQUE, ZERO), 'shifted': (OBLIQUE, (0, .5, .875)), 'reload': (VERTICAL, PARTIAL)}
ORDER = ('vertical', 'oblique', 'zero', 'vertical', 'oblique', 'off', 'shifted', 'oblique', 'reload')
XML = """
<mujoco>
  <default><geom type="sphere" size=".08" contype="0" conaffinity="0"/></default>
  <worldbody>
    <body gravcomp="{}">
      <joint axis="0 1 0"/><geom mass="2" pos=".3 .1 .2"/>
      <body pos=".6 .15 .25" gravcomp="{}">
        <joint axis="1 0 0"/><geom mass="1.5" pos=".1 .25 .15"/>
        <body pos=".2 .5 .3" gravcomp="{}">
          <joint axis="0 0 1"/><geom mass="1" pos=".3 .2 .1"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def _frames(source, qpos, qvel):
    rows = []
    for position, velocity in zip(qpos, qvel, strict=True):
        row = mujoco.MjData(source)
        row.qpos[:] = position
        row.qvel[:] = velocity
        mujoco.mj_fwdPosition(source, row)
        mujoco.mj_comVel(source, row)
        mujoco.mj_rne(source, row, 0, row.qfrc_bias)
        mujoco.mj_passive(source, row)
        rows.append(row)
    return rows


def _check(segment, actual, expected):
    field = FIELDS[segment]
    floor, tol = RULES.lookup(segment, field, 'chip')
    result = metrics.check_array(field, actual, expected, floor, tol, 'float32')
    assert result.ok, result.line()
    return float(result.err)


def _launch(model, state, segment, expected):
    from neuron_sim.runtime import device as _device
    started = perf_counter()
    result = launcher.run_segment(model, state, segment, device='trn')
    elapsed = perf_counter() - started
    assert result is state
    record = launcher.last_run()
    assert record['device'] == 'trn' and record['execution'] == 'chip'
    events = record['launches']
    sizes = [min(128, state.nenv - start) for start in range(0, state.nenv, 128)]
    assert [event['nenv'] for event in events] == sizes
    kernel = model.cache((_device.__name__, segment, 'build'), lambda: pytest.fail('missing resident build'))
    executable, _, targets = model.cache((_device.__name__, segment, state.nenv, 1),
                                         lambda: pytest.fail('missing resident executable'))
    field = FIELDS[segment]
    assert list(targets.values()) == [field] and field in state.written
    actual = _device.read_field(state, field)
    error = _check(segment, actual, expected)
    batches = []
    for index, event in enumerate(events):
        assert event['kernel'] == segment and event['executed'] == 'chip' and event['seconds'] > 0
        assert event['instructions'] == kernel.instructions and event['sbuf_peak'] == kernel.sbuf_peak
        start = index * 128
        stop = start + event['nenv']
        batches.append(dict(start=start, nenv=event['nenv'], executed=event['executed'], seconds=event['seconds'],
                            error=_check(segment, actual[start:stop], expected[start:stop]),
                            chip=actual[start].tolist(), mujoco=expected[start].tolist()))
    info = dict(segment=segment, field=field, wall_seconds=elapsed, max_scaled_error=error, batches=batches)
    return actual, kernel, executable, info


def _sequence(nenv):
    from neuron_sim.runtime import device as _device
    from neuron_sim.rigid.core.passive_gravcomp import kernel as passive_gravcomp
    from neuron_sim.rigid.core.rne import kernel as rne
    phase = np.linspace(0, 1, nenv)[:, None]
    qpos = np.float32([.2, -.4, .3] + phase * [.6, .5, -.7])
    qvel = np.float32([1.7, -1.2, .9] + phase * [-.5, .4, .8])
    models, references, builds, history = {}, {}, {}, []
    inputs = set(rne.BINDING.reads + passive_gravcomp.BINDING.reads + ('qpos',))
    for label in ORDER:
        if label not in models:
            gravity, weights = CONFIG[label]
            source = mujoco.MjModel.from_xml_string(XML.format(*weights))
            source.opt.gravity[:] = gravity
            model = models[label] = loader.put_model(source).cast(np.float32)
            np.testing.assert_array_equal(model.opt.gravity, gravity)
            np.testing.assert_array_equal(model.body_gravcomp[1:], weights)
            rows = _frames(source, qpos, qvel)
            references[label] = {name: np.stack([getattr(row, name) for row in rows]) for name in FIELDS.values()}
            if label in ('vertical', 'oblique'):
                stationary = _frames(source, qpos, np.zeros_like(qvel))
                references[label]['static'] = np.stack([row.qfrc_bias for row in stationary])
            if label == 'vertical':
                data = loader.put_data(source, rows, model, np.float32)
                state = _device.upload(model, data.replace(qfrc_bias=np.full_like(qvel, 71),
                                                          qfrc_gravcomp=np.full_like(qvel, -73)))
            for name in ('body_parentid', 'body_mass', 'body_inertia', 'body_ipos', 'jnt_axis', 'dof_bodyid'):
                np.testing.assert_array_equal(getattr(model, name), getattr(models['vertical'], name))
            for name in inputs:
                values = np.stack([getattr(row, name) for row in rows]).astype(np.float32)
                np.testing.assert_array_equal(values, getattr(data, name), err_msg=name)
        model = models[label]
        outputs, calls = {}, []
        for segment, field in FIELDS.items():
            actual, kernel, executable, info = _launch(model, state, segment, references[label][field])
            key = (label, segment)
            if key in builds:
                old_kernel, old_executable = builds[key]
                assert kernel is old_kernel and executable is old_executable
            else:
                assert all(kernel is not other and executable is not loaded for other, loaded in builds.values())
                builds[key] = kernel, executable
            outputs[field] = actual
            calls.append(info)
        for name in inputs:
            np.testing.assert_array_equal(_device.read_field(state, name), getattr(data, name), err_msg=name)
        history.append((outputs, references[label], dict(model=label, calls=calls)))
    metadata = [dict(model=label, segment=segment, G=kernel.G, shapes=kernel.shapes,
                     emitted=kernel.instructions, sbuf_bytes_per_partition=kernel.sbuf_peak)
                for (label, segment), (kernel, _) in builds.items()]
    report = dict(nenv=nenv, builds=metadata, switches=[entry for _, _, entry in history])
    return history, report


@pytest.fixture(scope='module')
def runs():
    return _sequence(257)[0]


@pytest.mark.parametrize('nenv', [1, 7])
def test_small_batches(nenv):
    _sequence(nenv)


def test_motion_without_gravity(runs):
    motion = runs[2][0]['qfrc_bias']
    assert np.all(np.any(motion != 0, axis=1))
    np.testing.assert_array_equal(runs[2][0]['qfrc_gravcomp'], 0)
    for index in (0, 1):
        actual, reference, _ = runs[index]
        _check('rne', actual['qfrc_bias'] - motion, reference['static'])
        _check('rne', actual['qfrc_bias'] - reference['static'].astype(np.float32), runs[2][1]['qfrc_bias'])
        assert np.all(np.any(actual['qfrc_gravcomp'] != 0, axis=1))


def test_body_switch_preserves_bias(runs):
    for index in (5, 6):
        np.testing.assert_array_equal(runs[index][0]['qfrc_bias'], runs[4][0]['qfrc_bias'])
    np.testing.assert_array_equal(runs[5][0]['qfrc_gravcomp'], 0)


@pytest.mark.parametrize('first,repeat', [(0, 3), (1, 4), (1, 7), (0, 8)])
def test_cached_and_reloaded(runs, first, repeat):
    for field in FIELDS.values():
        np.testing.assert_array_equal(runs[first][0][field], runs[repeat][0][field])


@pytest.mark.parametrize('segment', FIELDS)
def test_reject_previous_gravity(runs, segment):
    field = FIELDS[segment]
    for index in (1, 2, 3, 4, 8):
        with pytest.raises(AssertionError):
            _check(segment, runs[index - 1][0][field], runs[index][1][field])


@pytest.mark.parametrize('index', [5, 6, 7])
def test_reject_previous_weights(runs, index):
    with pytest.raises(AssertionError):
        _check('passive_gravcomp', runs[index - 1][0]['qfrc_gravcomp'], runs[index][1]['qfrc_gravcomp'])
