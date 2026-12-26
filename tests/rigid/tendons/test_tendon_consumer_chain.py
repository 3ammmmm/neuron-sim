"""Hand the current spatial path to both formal consumers."""

from dataclasses import dataclass

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.rigid.tendons.tendon.static import BINDING, PATH_WRITES
from neuron_sim.rigid.tendons.tendon import reference as reference_tendon
from neuron_sim.actuation.core.transmission import reference as reference_transmission
from neuron_sim.rigid.core.velocity import reference as reference_velocity
from neuron_sim.types import Data
from tests.constraint.core.test_efc_jac import compile_program

FRAMES = {'wrap': 1, 'exit': 1, 'mixed': 7, 'tail': 129}


def _source():
    return mujoco.MjModel.from_xml_string('''
    <mujoco>
      <option jacobian="sparse"><flag constraint="disable"/></option>
      <worldbody>
        <geom name="ball" size=".5"/>
        <site name="bottom" pos="-1 -1 0"/><site name="top" pos="1 2 0"/>
        <body pos="-1 0 0"><joint type="slide" axis="0 1 0"/>
          <geom size=".1" mass="1"/><site name="left"/></body>
        <body pos="1 0 0"><joint type="slide" axis="0 1 0"/>
          <geom size=".1" mass="1"/><site name="right"/></body>
      </worldbody>
      <tendon>
        <spatial name="split"><site site="bottom"/><site site="left"/><pulley divisor="2"/>
          <site site="right"/><site site="top"/></spatial>
        <spatial name="route"><site site="left"/><geom geom="ball"/><site site="right"/></spatial>
      </tendon>
      <actuator>
        <motor tendon="route" gear="-1.5"/><motor tendon="split" gear=".75"/>
        <motor tendon="route" gear="2"/>
      </actuator>
    </mujoco>''')


@pytest.fixture(scope='module')
def reference():
    with pytest.MonkeyPatch.context():
        from tests.support.mujoco_reference import kernel_compare

        yield kernel_compare


def _inputs(source, model, frame):
    poses = [[.25, .125], [.75, .875], [.125, .375], [.875, .625], [.2, .3], [.625, .625], [.375, .25]]
    rates = [[.75, -.5], [.75, -.5], [-.75, .5], [0, 0], [.3, .7], [1, 1], [0, -.5]]
    rows = np.arange(FRAMES[frame]) % len(poses)
    if frame == 'exit':
        rows[0] = 1
    states = []
    for index in rows:
        state = mujoco.MjData(source)
        state.qpos[:] = np.asarray(poses[index], model.dtype)
        state.qvel[:] = np.asarray(rates[index], model.dtype)
        states.append(state)
    if frame == 'tail':
        states[63].qpos[:] = .5
        states[-1].qpos[:] = [.875, .75]
    for state in states:
        mujoco.mj_kinematics(source, state)
        mujoco.mj_comPos(source, state)
    data = loader.put_data(source, states, model, model.dtype)
    for row, state in enumerate(states):
        for name in (*BINDING.reads, 'qvel'):
            target = getattr(state, name)
            target[:] = getattr(data, name)[row].reshape(target.shape)
        mujoco.mj_tendon(source, state)
        mujoco.mj_transmission(source, state)
        mujoco.mj_fwdVelocity(source, state)
    return data, states


def _launch(kernel, data, folder):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    assert kernel.sbuf_peak <= _conv.CAPACITY
    if folder is None:
        with _testing.simulator_only():
            return kernel.simulate(data)
    chunks = {name: [] for name in kernel.writes}
    for batch, args in enumerate(kernel.batches(data)):
        directory = folder / kernel.segment / str(batch)
        directory.mkdir(parents=True)
        outputs, seconds, counts = compile_program(kernel, args, directory)
        for name, tile in zip(kernel.output_names, outputs, strict=True):
            host = getattr(data, name)
            assert tile.dtype == host.dtype
            chunks[name].append(tile.reshape(128, *host.shape[1:]))
    return data.replace(**{name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()})


@dataclass
class Frame:
    source: mujoco.MjModel
    states: list
    actual: Data
    numpy_ref: Data


@pytest.fixture(scope='module', params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def chain(request, reference, tmp_path_factory):
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from neuron_sim.actuation.core.transmission import kernel as transmission
    from neuron_sim.rigid.core.velocity import kernel as velocity

    SEGMENTS = (tendon, transmission, velocity)
    folder = tmp_path_factory.mktemp('chain') if request.param == 'trn2' else None
    source = reference.runner.mjref.round_model_f32(_source())
    model = loader.put_model(source).cast(np.float32)
    frames = {}
    for frame in FRAMES:
        data, states = _inputs(source, model, frame)
        numpy_ref = reference_velocity.run(model, reference_transmission.run(model, reference_tendon.run(model, data)))
        if frame == 'exit':
            prior = frames['wrap'].actual
            outputs = [name for segment in SEGMENTS for name in segment.BINDING.writes]
            data = data.replace(**{name: getattr(prior, name) for name in outputs})
        for segment in SEGMENTS:
            data = _launch(segment.build(model), data, folder / frame if folder else None)
        frames[frame] = Frame(source, states, data, numpy_ref)
    return model, frames, folder


def _path_reference(source, state, actual, row, expected):
    """At exact grazing only, select between two analytic representations of the same line."""
    if actual.dtype != np.float32 or not np.all(state.qpos == .5):
        return
    count = actual.ten_wrapnum[row, 1]
    assert count in (2, 4)
    start = state.ten_wrapadr[1]
    points = [[-1, .5, 0], [1, .5, 0]]
    objects = [-1, -1]
    if count == 4:
        points[1:1] = [[0, .5, 0]] * 2
        objects[1:1] = [source.geom('ball').id] * 2
    expected['ten_wrapnum'][1] = count
    expected['wrap_obj'].reshape(-1)[start:start + count] = objects
    expected['wrap_xpos'].reshape(-1, 3)[start:start + count] = points


def _compare(reference, source, states, segment, data):
    from neuron_sim.rigid.tendons.tendon import kernel as tendon

    runner = reference.runner
    name = segment.BINDING.segment
    spec = reference.seglib.get(name)
    records = [runner.snapshot(spec, source, state, {}) for state in states]
    got = {field: getattr(data, field) for field in spec.writes}
    if segment is tendon:
        for row, state in enumerate(states):
            _path_reference(source, state, data, row, records[row]['dense'])
    case = runner.Case(spec, name, '*', 'inline', '', data.nenv, 1233, 0, 1, source, source, states, records, {})
    table = reference.metrics.CaseTolerances(reference.metrics.Tolerances.load(), {})
    checks = runner.compare(case, got, table, data.dtype.name, data.dtype)
    assert {check.field for check in checks} == set(spec.writes)
    for check in checks:
        assert check.ok, f'{check.field}: {check.line()}'


@pytest.mark.simulator
@pytest.mark.parametrize('frame', FRAMES)
@pytest.mark.parametrize('segment', [0, 1, 2], ids=['path', 'transmission', 'velocity'])
def test_chain(chain, reference, frame, segment):
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from neuron_sim.actuation.core.transmission import kernel as transmission
    from neuron_sim.rigid.core.velocity import kernel as velocity

    SEGMENTS = (tendon, transmission, velocity)
    segment = SEGMENTS[segment]
    record = chain[1][frame]
    _compare(reference, record.source, record.states, segment, record.actual)
    _compare(reference, record.source, record.states, segment, record.numpy_ref)
    fields = segment.BINDING.writes
    got = {name: getattr(record.actual, name) for name in fields}
    want = {name: getattr(record.numpy_ref, name).copy() for name in fields}
    if segment is tendon:
        for name in ('wrap_obj', 'wrap_xpos'):
            got[name] = got[name].copy()
        for row, state in enumerate(record.states):
            expected = {name: want[name][row] for name in PATH_WRITES}
            _path_reference(record.source, state, record.actual, row, expected)
            end = expected['ten_wrapadr'][-1] + expected['ten_wrapnum'][-1]
            for name in ('wrap_obj', 'wrap_xpos'):
                for values in (got, want):
                    values[name][row].reshape(2 * record.source.nwrap, -1)[end:] = 0
    _testing.assert_kernel_fields(segment.BINDING.segment, '*', got, want)


def _geometry(data):
    """For endpoints (±1, y), differentiate tangent legs plus the upper circular arc."""
    heights = data.qpos.astype(np.float64)
    left, right = heights.T
    distance2 = 1 + heights**2
    radius = .5
    legs = np.sqrt(distance2 - radius**2)
    angle = np.pi - (np.arctan(heights) + np.arccos(radius / np.sqrt(distance2))).sum(axis=1)
    chord = np.hypot(2, right - left)
    wrapped = (left + right)**2 < radius**2 * chord**2
    tied = (left == radius) & (right == radius)
    counts = data.ten_wrapnum[:, 1]
    np.testing.assert_array_equal(counts[~tied], np.where(wrapped, 4, 2)[~tied])
    split = 1 + left + (2 - right) / 2
    route = np.where(wrapped, legs.sum(axis=1) + radius * angle, chord)
    gradient = np.empty((data.nenv, 2, 2))
    gradient[:, 0] = [1, -.5]
    slope = (right - left) / chord
    gradient[:, 1] = np.where(wrapped[:, None], (heights * legs - radius) / distance2,
                              np.column_stack((-slope, slope)))
    return np.column_stack((split, route)), gradient


def _virtual_work(data):
    lengths, gradient = _geometry(data)
    gears = np.array([-1.5, .75, 2.])
    routes = [1, 0, 1]
    forces = np.array([.625, -1.25, .875])
    moment = gears[None, :, None] * gradient[:, routes]
    rates = data.qvel.astype(np.float64)[:, None, :]
    work = forces[None, :, None] * moment * rates
    ratios = {}

    def check(name, actual, terms):
        bound = 16 * np.finfo(data.dtype).eps * (1 + np.abs(terms).sum(axis=-1))
        ratios[name] = float(np.max(np.abs(actual - terms.sum(axis=-1)) / bound))

    check('length', data.ten_length, lengths[..., None])
    check('gradient', data.ten_J, gradient[..., None])
    check('speed', data.ten_velocity, gradient * rates)
    check('motor length', data.actuator_length, (lengths[:, routes] * gears)[..., None])
    check('moment', data.actuator_moment, moment[..., None])
    check('motor power', data.actuator_velocity * forces, work)
    joint_power = (forces @ data.actuator_moment) * data.qvel
    check('joint power', joint_power, work.transpose(0, 2, 1))
    check('total power', joint_power.sum(axis=1), work.reshape(data.nenv, -1))
    assert all(value <= 1 for value in ratios.values()), ratios


@pytest.mark.simulator
@pytest.mark.parametrize('frame', FRAMES)
def test_virtual_work(chain, reference, frame):
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from neuron_sim.actuation.core.transmission import kernel as transmission
    from neuron_sim.rigid.core.velocity import kernel as velocity

    SEGMENTS = (tendon, transmission, velocity)
    _virtual_work(chain[1][frame].actual)
    source = _source()
    model = loader.put_model(source).cast(np.float64)
    data, states = _inputs(source, model, frame)
    result = reference_velocity.run(model, reference_transmission.run(model, reference_tendon.run(model, data)))
    for segment in SEGMENTS:
        _compare(reference, source, states, segment, result)
    _virtual_work(result)


@pytest.mark.simulator
def test_reject_stale_jacobian(chain, reference):
    from neuron_sim.rigid.tendons.tendon import kernel as tendon
    from neuron_sim.actuation.core.transmission import kernel as transmission
    from neuron_sim.rigid.core.velocity import kernel as velocity

    model, frames, folder = chain
    prior = frames['wrap'].actual
    current = frames['exit']
    assert prior.ten_wrapnum[0, 1] == 4 and current.actual.ten_wrapnum[0, 1] == 2
    stale = current.actual.replace(ten_J=prior.ten_J)
    for segment in (transmission, velocity):
        stale = _launch(segment.build(model), stale, folder / 'stale' if folder else None)
    for segment, field in ((tendon, 'ten_J'), (transmission, 'actuator_moment'), (velocity, 'ten_velocity')):
        with pytest.raises(AssertionError, match=f'^{field}:'):
            _compare(reference, current.source, current.states, segment, stale)


@pytest.mark.simulator
def test_reject_wrong_velocity_row(chain, reference):
    from neuron_sim.rigid.core.velocity import kernel as velocity

    model, frames, folder = chain
    current = frames['mixed']
    swapped = current.actual.replace(ten_J=current.actual.ten_J[:, ::-1].copy())
    wrong = _launch(velocity.build(model), swapped, folder / 'swapped' if folder else None)
    np.testing.assert_array_equal(wrong.actuator_velocity, current.actual.actuator_velocity)
    with pytest.raises(AssertionError, match='^ten_velocity:'):
        _compare(reference, current.source, current.states, velocity, wrong)
