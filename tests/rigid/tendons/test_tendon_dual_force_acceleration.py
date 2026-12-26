"""Two force paths from one changing spatial tendon."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.rigid.core.acceleration import reference as reference_acceleration
from neuron_sim.actuation.core.actuation import reference as reference_actuation
from neuron_sim.rigid.core.passive import reference as reference_passive
from neuron_sim.rigid.tendons.tendon import reference as reference_tendon
from neuron_sim.actuation.core.transmission import reference as reference_transmission
from neuron_sim.rigid.core.velocity import reference as reference_velocity
from tests.constraint.core.test_efc_jac import compile_program

XML = '''<mujoco>
  <option gravity="0 0 0" jacobian="sparse"><flag constraint="disable"/></option>
  <worldbody>
    <geom name="sphere" size=".5"/>
    <body pos="-1 0 0"><joint type="slide" axis="0 1 0"/>
      <geom size=".1" mass="2"/><site name="left"/></body>
    <body pos="1 0 0"><joint type="slide" axis="0 1 0"/>
      <geom size=".1" mass="4"/><site name="right"/></body>
  </worldbody>
  <tendon><spatial name="route" stiffness="3" springlength="2 2.015625" damping=".5">
    <site site="left"/><geom geom="sphere"/><site site="right"/>
  </spatial></tendon>
  <actuator><motor tendon="route" gear="-2" ctrllimited="true" ctrlrange="-1 1"/></actuator>
</mujoco>'''


def __getattr__(name):
    if name == 'STAGES':
        from neuron_sim.rigid.core.acceleration import kernel as acceleration
        from neuron_sim.actuation.core.actuation import kernel as actuation
        from neuron_sim.rigid.core.passive import kernel as passive
        from neuron_sim.rigid.tendons.tendon import kernel as tendon
        from neuron_sim.actuation.core.transmission import kernel as transmission
        from neuron_sim.rigid.core.velocity import kernel as velocity

        return ((tendon, reference_tendon), (transmission, reference_transmission), (velocity, reference_velocity),
                (passive, reference_passive), (actuation, reference_actuation), (acceleration, reference_acceleration))
    raise AttributeError(name)


FRAMES = {'clear': 1, 'enter': 1, 'stay': 1, 'exit': 1, 'mixed': 9, 'tail': 129}


def _geometry(positions):
    """Differentiate the straight chord or two tangent legs plus the upper arc."""
    left, right = positions.T
    chord = np.hypot(2, right - left)
    distance = (left + right) / chord
    assert np.all(abs(distance - .5) > .05)
    wrapped = distance < .5
    squared = 1 + positions**2
    legs = np.sqrt(squared - .25)
    arc = np.pi - (np.arctan(positions) + np.arccos(.5 / np.sqrt(squared))).sum(axis=1)
    length = np.where(wrapped, legs.sum(axis=1) + .5 * arc, chord)
    slope = (right - left) / chord
    gradient = np.where(wrapped[:, None], (positions * legs - .5) / squared, np.column_stack((-slope, slope)))
    return wrapped, length, gradient


def _inputs(source, model, frame):
    rows = np.arange(FRAMES[frame]) % 9
    if rows.size == 1:
        rows[0] = list(FRAMES).index(frame)
    if frame == 'tail':
        rows[-1] = 7
    deep = [.125, .25]
    positions = np.array([[.625, .8125], [.25, .375], deep, [.875, .6875],
                          deep, [.75, .625], deep, deep, deep])[rows]
    rates = np.tile([-.75, .25], (rows.size, 1))
    rates[rows == 5] = .5
    controls = np.array([.625, .625, .625, .625, 0, .75, -.625, 0, 1.5])[rows]
    _, length, gradient = _geometry(positions)
    passive_scalar = -3 * np.maximum(length - 2.015625, 0) - .5 * (gradient * rates).sum(axis=1)
    controls[rows == 7] = passive_scalar[rows == 7] / 2
    states = []
    for position, rate, control in zip(positions, rates, controls.astype(np.float32), strict=True):
        state = mujoco.MjData(source)
        state.qpos[:], state.qvel[:], state.ctrl[:] = position, rate, control
        mujoco.mj_forward(source, state)
        states.append(state)
    data = loader.put_data(source, states, model, np.float32)
    return data, states


def _launch(kernel, data, folder):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    assert kernel.sbuf_peak <= _conv.CAPACITY
    if folder is None:
        with _testing.simulator_only():
            return kernel.simulate(data)
    names = kernel.output_names if kernel.output_names is not None else kernel.writes
    assert all(getattr(data, name).size == 0 for name in set(kernel.writes) - set(names))
    chunks = {name: [] for name in names}
    for batch, args in enumerate(kernel.batches(data)):
        directory = folder / kernel.segment / str(batch)
        directory.mkdir(parents=True)
        outputs, _, counts = compile_program(kernel, args, directory)
        for name, tile in zip(names, outputs, strict=True):
            target = getattr(data, name)
            assert tile.dtype == target.dtype
            chunks[name].append(tile.reshape(128 * kernel.G, *target.shape[1:]))
    return data.replace(**{name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()})


def _compare(kernel_compare, source, states, kernel, actual, local, reference):
    runner = kernel_compare.runner
    spec = kernel_compare.seglib.get(kernel.segment)
    records = [runner.snapshot(spec, source, state, {}) for state in states]
    case = runner.Case(spec, kernel.segment, '*', 'inline', '', actual.nenv, 1315, 0, 1,
                       source, source, states, records, {})
    bounds = kernel_compare.metrics.CaseTolerances(kernel_compare.metrics.Tolerances.load(), {})

    def fields(data):
        return {name: getattr(data, name) for name in spec.writes}

    checks = kernel_compare.kernel_vs_reference(case, fields(actual), fields(local), bounds)
    for data in (actual, reference):
        checks += runner.compare(case, fields(data), bounds, 'float32', np.float32)
    assert len(checks) == 3 * len(spec.writes)
    assert all(item.ok for item in checks), [item.line() for item in checks if not item.ok]


@pytest.fixture(scope='module', params=['nki', pytest.param('trn2', marks=pytest.mark.compiled)])
def chain(request, tmp_path_factory):
    from neuron_sim.rigid.core.acceleration import kernel as acceleration
    STAGES = __getattr__('STAGES')

    with pytest.MonkeyPatch.context():
        from tests.support.mujoco_reference import kernel_compare

    folder = tmp_path_factory.mktemp('dual') if request.param == 'trn2' else None
    source = kernel_compare.runner.mjref.round_model_f32(mujoco.MjModel.from_xml_string(XML))
    model = loader.put_model(source).cast(np.float32)
    kernels = [(module.build(model), numpy_ref) for module, numpy_ref in STAGES]
    outputs = [name for kernel, _ in kernels for name in kernel.writes]
    frames = {}
    previous = None
    for frame, size in FRAMES.items():
        data, states = _inputs(source, model, frame)
        if frame == 'mixed':
            golden = {name: np.stack([getattr(state, name) for state in states])
                      for name in acceleration.BINDING.writes}
        raw = data.ctrl.copy()
        data = data.replace(**{name: getattr(previous, name).copy() if previous is not None and size == 1 else
                               np.full_like(getattr(data, name), 17) for name in outputs})
        reference = data
        for kernel, numpy_ref in kernels:
            local = numpy_ref.run(model, data)
            reference = numpy_ref.run(model, reference)
            data = _launch(kernel, data, folder / frame if folder else None)
            np.testing.assert_array_equal(data.ctrl, raw)
            _compare(kernel_compare, source, states, kernel, data, local, reference)
        frames[frame] = data
        previous = data
    return frames, kernels, folder, golden


@pytest.mark.simulator
@pytest.mark.parametrize('frame', FRAMES)
def test_current_projection(chain, frame):
    data = chain[0][frame]
    wrapped, length, gradient = _geometry(data.qpos.astype(np.float64))
    np.testing.assert_array_equal(data.ten_wrapnum[:, 0], np.where(wrapped, 4, 2))
    speed = gradient * data.qvel
    spring = -3 * np.maximum(length - 2.015625, 0)[:, None] * gradient
    damper = -.5 * speed.sum(axis=1, keepdims=True) * gradient
    drive = -2 * data.ctrl.astype(np.float64).clip(-1, 1) * gradient
    ratios = {}

    def check(name, *terms):
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(terms).sum(axis=0))
        ratios[name] = float(np.max(abs(getattr(data, name) - sum(terms)) / bound))

    check('ten_J', gradient[:, None, :])
    check('ten_velocity', speed[:, :1], speed[:, 1:])
    check('actuator_moment', -2 * gradient[:, None, :])
    check('qfrc_spring', spring)
    check('qfrc_damper', damper)
    check('qfrc_passive', spring, damper)
    check('qfrc_actuator', drive)
    check('qfrc_smooth', spring, damper, drive)
    masses = np.array([2., 4.])
    check('qacc_smooth', spring / masses, damper / masses, drive / masses)
    assert all(value <= 1 for value in ratios.values()), ratios


@pytest.mark.simulator
@pytest.mark.parametrize('frame', ['mixed', 'tail'])
def test_force_isolation(chain, frame):
    data = chain[0][frame]
    np.testing.assert_array_equal(data.ten_wrapnum[:4, 0], [2, 4, 4, 2])
    np.testing.assert_array_equal(data.qfrc_actuator[4], 0)
    np.testing.assert_array_equal(data.qfrc_passive[5], 0)
    np.testing.assert_array_equal(data.qfrc_actuator[6], -data.qfrc_actuator[2])
    np.testing.assert_array_equal(data.qfrc_passive[6], data.qfrc_passive[2])
    assert data.ctrl[8, 0] == 1.5 and data.actuator_force[8, 0] == 1
    assert np.all(data.qfrc_passive[[4, 7]] != 0) and np.all(data.qfrc_actuator[[5, 7]] != 0)
    for name in ('qfrc_smooth', 'qacc_smooth'):
        values = getattr(data, name)
        assert np.all(values[[4, 5]] != 0)
        cancelled = values[[7, -1] if frame == 'tail' else [7]]
        testing.assert_fields({name: cancelled}, {name: np.zeros_like(cancelled)}, 'acceleration', '*', np.float32)


@pytest.fixture(scope='module')
def replay(chain):
    frames, kernels, folder, golden = chain
    clean = frames['mixed']
    stale = clean.ten_J.copy()
    stale[1] = frames['clear'].ten_J[0]
    data = clean.replace(ten_J=stale)
    for kernel, _ in kernels[1:-1]:
        data = _launch(kernel, data, folder / 'fault' if folder else None)
    passive_force = data.qfrc_passive.copy()
    actuator_force = data.qfrc_actuator.copy()
    passive_force[2] = 0
    actuator_force[6] = 0
    passive_force[7] *= 2
    actuator_force[8] *= 2
    data = data.replace(qfrc_passive=passive_force, qfrc_actuator=actuator_force)
    broken = _launch(kernels[-1][0], data, folder / 'fault' if folder else None)
    healthy = [0, 3, 4, 5]
    testing.assert_fields({name: getattr(broken, name)[healthy] for name in golden},
                          {name: values[healthy] for name, values in golden.items()}, 'acceleration', '*', np.float32)
    return broken, golden


@pytest.mark.simulator
@pytest.mark.parametrize('row', [1, 2, 6, 7, 8],
                         ids=['old-J', 'omit-passive', 'omit-drive', 'twice-passive', 'twice-drive'])
def test_fault_rejected(replay, row):
    broken, golden = replay
    for name, expected in golden.items():
        with pytest.raises(AssertionError, match=f'^{name}:'):
            testing.assert_fields({name: getattr(broken, name)[[row]]}, {name: expected[[row]]},
                                  'acceleration', '*', np.float32)
