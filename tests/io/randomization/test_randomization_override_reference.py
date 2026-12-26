"""Recompile each effective model from XML, independently of the override loader."""

import json

import mujoco
import numpy as np
import pytest

from neuron_sim.io.randomization.randomize_step.reference import randomize_step
from tests.support.cases.randomization_override_reference import randomization_override_step
from tests.io.randomization.test_randomize_step import _case, _word
from tests.support.fixtures import _TEST_ASSETS

TABLE = json.loads((_TEST_ASSETS / 'tolerances.json').read_text())['segments']
PARAMS = ('body_mass', 'body_ipos', 'body_inertia', 'geom_friction', 'geom_solref', 'geom_solimp')
STEP = ('qpos', 'qvel', 'time')
FORWARD = ('qacc', 'qacc_smooth', 'qfrc_bias', 'qfrc_passive', 'qfrc_actuator', 'qfrc_smooth', 'qfrc_constraint')
equal = np.testing.assert_array_equal


@pytest.fixture(params=[np.float32, np.float64])
def dtype(request):
    return request.param


def _text(values):
    return ' '.join(str(float(value)) for value in values)


def _model(params, row):
    def material(geom):
        return ' '.join(f'{name[5:]}="{_text(params[name][row, geom])}"' for name in PARAMS[3:])

    mass = float(params['body_mass'][row, 1])
    center = _text(params['body_ipos'][row, 1])
    tensor = params['body_inertia'][row, 1].astype(float)
    moments = tensor.diagonal().copy()
    angle = 0
    if tensor[0, 1]:
        assert moments[0] == moments[1]
        moments[:2] += [tensor[0, 1], -tensor[0, 1]]
        angle = 45
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option timestep=".01" integrator="Euler" cone="elliptic"/>
      <worldbody>
        <geom type="plane" size="2 2 .1" {material(0)}/>
        <body simple="false"><joint name="root" type="free" damping=".2"/>
          <inertial mass="{mass}" pos="{center}" diaginertia="{_text(moments)}" euler="0 0 {angle}"/>
          <geom type="sphere" size=".5" {material(1)}/>
          <geom type="sphere" size=".1" pos="0 0 1" {material(2)}/>
        </body>
      </worldbody>
      <actuator><motor joint="root" gear="0 1 0 0 0 0"/></actuator>
    </mujoco>''')


def _initial(case, dtype):
    ids = case['env_ids']
    size = len(ids)
    rows = np.arange(size)
    case['inertia']['body_ipos'][:] = 0
    shared = {**case['material'], **case['inertia']}
    batch = {name: np.repeat(shared[name][None], size, axis=0) for name in PARAMS}
    qpos = np.tile(np.array([0, 0, .46, 1, 0, 0, 0], dtype), (size, 1))
    qpos[1::3, 2] = 1
    qvel = np.tile(np.array([1, -.3, -.8, .4, -.5, .7], dtype), (size, 1))
    qvel[:, 0] += rows / 64
    return dict(**batch, env_ids=ids, counts=case['counts'], qpos=qpos, qvel=qvel,
                time=rows.astype(dtype) / 8, qacc_warmstart=np.full_like(qvel, .25),
                ctrl=(rows[:, None] + 1).astype(dtype),
                qfrc_applied=np.tile(np.array([25, 4, -10, 30, -40, 5], dtype), (size, 1)))


def _analytic(initial):
    params = {name: initial[name].copy() for name in PARAMS}
    scale = 1 + (initial['env_ids'] % 11).astype(float) / 8
    params['body_mass'][:, 1] = 3 * scale
    params['body_ipos'][:, 1] = scale[:, None] * [.125, -.25, .0625]
    params['body_inertia'][:, 1] = scale[:, None, None] * np.array([[2, .75, 0], [.75, 2, 0], [0, 0, 3]])
    params['geom_friction'][:, :, 0] = scale[:, None] / 8
    params['geom_solref'][:, :, 0] = scale[:, None] / 32
    params['geom_solimp'][:, :, :3] = [.7, .95, .05]
    return dict(**params, env_ids=initial['env_ids'], counts=initial['counts'] + np.uint64(53))


def _take(batch, rows):
    return {name: value[rows] for name, value in batch.items()}


def _rebuild(previous, overrides, ids, selected):
    expected = {name: [] for name in (*PARAMS, 'counts', *STEP, 'qacc_warmstart', *FORWARD)}
    for identity, update in zip(ids, selected, strict=True):
        before = np.flatnonzero(previous['env_ids'] == identity).item()
        source = overrides if update else previous
        row = np.flatnonzero(source['env_ids'] == identity).item()
        for name in (*PARAMS, 'counts'):
            expected[name].append(source[name][row])
        model = _model(source, row)
        data = mujoco.MjData(model)
        data.time = previous['time'][before]
        for name in ('qpos', 'qvel', 'qacc_warmstart', 'ctrl', 'qfrc_applied'):
            getattr(data, name)[:] = previous[name][before]
        mujoco.mj_step(model, data)
        for name in (*STEP, 'qacc_warmstart', *FORWARD):
            expected[name].append(np.copy(getattr(data, name)))
    return {name: np.asarray(values) for name, values in expected.items()}


def _physics(actual, expected):
    maximum = 0
    for name in (*STEP, 'qacc_warmstart', *FORWARD):
        value, reference = actual[name], expected[name]
        segment = 'step' if name in STEP else 'forward'
        entry = TABLE[segment]['*']['qacc' if name == 'qacc_warmstart' else name]
        bound = entry[value.dtype.name] * (np.abs(reference) + entry['floor'])
        ratio = np.max(np.abs(value.astype(float) - reference) / bound)
        assert ratio <= 1, (name, ratio)
        maximum = max(maximum, ratio)


def _check(model, previous, overrides, ids, selected):
    expected = _rebuild(previous, overrides, ids, selected)
    actual = randomization_override_step(model, ids, selected, previous, overrides)
    equal(actual['env_ids'], ids, strict=True)
    for name in (*PARAMS, 'counts'):
        equal(actual[name], expected[name], strict=True, err_msg=name)
    for name in (*STEP, 'qacc_warmstart', *FORWARD):
        assert actual[name].dtype == previous['qpos'].dtype
        assert actual[name].shape == expected[name].shape
    _physics(actual, expected)
    return actual


@pytest.mark.parametrize('size', [1, 7, 129])
def test_analytic_same_frame_and_hold(dtype, size):
    initial = _initial(_case(dtype, size), dtype)
    model = _model(initial, 0)
    ids = initial['env_ids'][::-1]
    selected = np.arange(size) % 2 == 0
    overrides = _take(_analytic(initial), np.flatnonzero(selected[::-1]))
    first = _check(model, initial, overrides, ids, selected)
    assert np.any(first['qfrc_constraint'])
    if size > 1:
        equal(first['qfrc_constraint'][::-1][1::3], 0)
    second = _check(model, first, initial, ids[::-1], np.zeros(size, bool))
    assert np.all(second['time'] > first['time'][::-1])
    for name in ('body_mass', 'body_ipos', *PARAMS[3:]):
        equal(getattr(model, name), initial[name][0])


@pytest.mark.parametrize('size', [1, 7, 129])
def test_partial_redraw(dtype, size):
    case = _case(dtype, size)
    previous = _initial(case, dtype)
    model = _model(previous, 0)
    for frame in range(2):
        draw = randomize_step(**case)
        selected = case['selected']
        expected_counts = case['counts'] + selected.astype(np.uint64) * 34
        equal(draw['counts'], expected_counts, strict=True)
        equal(draw['applied'], case['apply'])
        maximum = 0
        for row in np.flatnonzero(selected):
            words = np.array([_word(case, row, index) for index in range(34)], np.uint32)
            equal(draw['words'][row], words, strict=True)
            if not case['apply'][row]:
                continue
            unit = (words >> 8) / 2**24 if dtype == np.float32 else words / 2**32
            offset = unit[:20].reshape(2, 10)[[1, 0, 1]] / 4
            expected = np.r_[2 * (1 + unit[21]), unit[31:34] / 2,
                             (case['material']['geom_friction'] + offset[:, :3]).ravel()]
            actual = np.r_[draw['body_mass'][row, 1], draw['body_ipos'][row, 1], draw['geom_friction'][row].ravel()]
            ratio = np.abs(actual - expected) / (16 * np.finfo(dtype).eps * (1 + np.abs(expected)))
            assert np.max(ratio) <= 1
            maximum = max(maximum, np.max(ratio))
        previous = _check(model, previous, draw, case['env_ids'], selected)
        equal(previous['counts'], expected_counts, strict=True)
        if not frame:
            order = np.arange(size)[::-1]
            redraw = np.arange(size) % 3 != 2
            case.update(env_ids=case['env_ids'][order], episodes=case['episodes'][order],
                        counts=expected_counts[order], current=_take(draw, order), selected=redraw, apply=redraw)


@pytest.mark.parametrize('fault', ['late', 'identity', 'material', 'inertia'])
def test_reject_wrong_physics(fault):
    initial = _initial(_case(np.float64), np.float64)
    overrides = _analytic(initial)
    ids, selected = initial['env_ids'], np.ones(7, bool)
    expected = _rebuild(initial, overrides, ids, selected)
    if fault == 'late':
        overrides = initial
    elif fault == 'identity':
        overrides['env_ids'] = ids[::-1]
    else:
        for name in PARAMS[3:] if fault == 'material' else ('body_inertia',):
            overrides[name] = initial[name]
    wrong = randomization_override_step(_model(initial, 0), ids, selected, initial, overrides)
    with pytest.raises(AssertionError):
        _physics(wrong, expected)


def test_empty_batch_and_id_checks():
    initial = _initial(_case(np.float64), np.float64)
    model = _model(initial, 0)
    ids = initial['env_ids']
    empty = randomization_override_step(model, ids[:0], np.zeros(0, bool), initial, initial)
    assert empty['qacc'].shape == (0, model.nv)
    with pytest.raises(ValueError, match='unique'):
        randomization_override_step(model, ids[[0, 0]], np.ones(2, bool), initial, initial)
    with pytest.raises(ValueError, match='missing'):
        randomization_override_step(model, ids, np.ones(7, bool), initial, _take(initial, slice(1, None)))
