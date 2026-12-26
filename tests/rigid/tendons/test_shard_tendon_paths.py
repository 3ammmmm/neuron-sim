"""Preserve local spatial paths and their consumers across environment permutations."""

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import layout, loader
from neuron_sim.rigid.tendons.tendon import reference as tendon
from neuron_sim.actuation.core.transmission import reference as transmission
from neuron_sim.rigid.core.velocity import reference as velocity
from tests.constraint.core.test_efc_jac import compile_program

SEGMENTS = tendon, transmission, velocity
WRITES = tuple(name for segment in SEGMENTS for name in segment.BINDING.writes)
IDS = np.arange(129)
SHARDS = ((IDS[::2][::-1], IDS[1::2]), (IDS[1:128:19], IDS[-1:], IDS[:128][IDS[:128] % 19 != 1][::-1]))
XML = '''<mujoco>
  <option jacobian="sparse"><flag constraint="disable"/></option>
  <worldbody>
    <geom name="lower" size=".5"/><geom name="upper" size=".5" pos="0 0 2"/>
    <site name="a" pos="-1 .25 0"/><site name="b" pos="-1 .25 2"/>
    <body pos="1 0 0"><joint type="slide" axis="0 1 0"/><geom size=".1" mass="1"/><site name="c"/></body>
    <body pos="1 0 2"><joint type="slide" axis="0 1 0"/><geom size=".1" mass="1"/><site name="d"/></body>
  </worldbody>
  <tendon>
    <spatial name="first"><site site="a"/><geom geom="lower"/><site site="c"/></spatial>
    <spatial name="second"><site site="b"/><geom geom="upper"/><site site="d"/></spatial>
  </tendon>
  <actuator><motor tendon="second" gear="-1.5"/><motor tendon="first" gear=".75"/></actuator>
</mujoco>'''


def _inputs(source, model, frame):
    codes = (IDS % 4) ^ (3 if frame else 0)
    wrapped = (codes[:, None] & [1, 2]) != 0
    heights = np.where(wrapped, .125, 1.375) + IDS[:, None] / 2048
    distance = (.25 + heights) / np.hypot(2, heights - .25)
    assert np.all(np.abs(distance - .5) > .15)
    np.testing.assert_array_equal(distance < .5, wrapped)
    states = []
    for env, pose in enumerate(heights):
        state = mujoco.MjData(source)
        state.qpos[:] = pose
        state.qvel[:] = [.75 + env / 512, -.5 - env / 256]
        mujoco.mj_kinematics(source, state)
        mujoco.mj_comPos(source, state)
        states.append(state)
    data = loader.put_data(source, states, model, np.float32)
    for state in states:
        mujoco.mj_tendon(source, state)
        mujoco.mj_transmission(source, state)
        mujoco.mj_fwdVelocity(source, state)
    return data, states


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=pytest.mark.compiled)])
def backend(request, tmp_path_factory):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('NEURON_PLATFORM_TARGET_OVERRIDE', 'trn2')
        patch.setenv('NEURON_LOGICAL_NC_CONFIG', '1')
        from tests.support.mujoco_reference import kernel_compare

        def launch(kernel, data):
            assert kernel.sbuf_peak <= _conv.CAPACITY
            chunks = {name: [] for name in kernel.writes}
            for args in kernel.batches(data):
                if request.param == 'nki':
                    with _testing.simulator_only():
                        outputs = kernel.simulate_batch(*args)
                else:
                    folder = tmp_path_factory.mktemp(kernel.segment)
                    outputs, _, _ = compile_program(kernel, args, folder)
                for name, tile in zip(kernel.output_names or kernel.writes, outputs, strict=True):
                    chunks[name].append(tile.reshape(128, *tile.shape[2:]))
            return {name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()}

        source = kernel_compare.runner.mjref.round_model_f32(mujoco.MjModel.from_xml_string(XML))
        straight = XML.replace('<geom geom="lower"/>', '').replace('<geom geom="upper"/>', '')
        legs = loader.put_model(mujoco.MjModel.from_xml_string(straight)).cast(np.float32)
        yield kernel_compare, source, loader.put_model(source).cast(np.float32), legs, launch


def _run(launch, kernel, data):
    fields = launch(kernel, data)
    for name, value in fields.items():
        host = getattr(data, name)
        assert value.dtype == host.dtype, name
        fields[name] = value.reshape(host.shape)
    return data.replace(**fields)


def _from_intervals(backend, data):
    """Only the last endpoint moves: each path's final leg gives its full length derivative."""
    from neuron_sim.rigid.tendons.tendon_path_slice import kernel as _tendon_path_slice
    from neuron_sim.rigid.tendons.tendon import kernel as tendon

    _, _, model, legs, launch = backend
    sites = np.empty_like(data.site_xpos)
    rows = np.arange(data.nenv)
    offsets = np.arange(2 * model.nwrap)
    for index in range(model.ntendon):
        path = launch(_tendon_path_slice.build(model, tendon=index), data)
        count = data.ten_wrapnum[:, index]
        valid = offsets < count[:, None]
        np.testing.assert_array_equal(path['valid'][..., 0], valid.astype(np.int32), strict=True)
        slots = data.ten_wrapadr[:, index, None] + offsets
        for key, name in [('obj', 'wrap_obj'), ('xpos', 'wrap_xpos')]:
            table = getattr(data, name).reshape(data.nenv, len(offsets), -1)
            expected = table[rows[:, None], np.where(valid, slots, 0)]
            expected[~valid] = 0
            np.testing.assert_array_equal(path[key], expected, strict=True, err_msg=key)
        sites[:, index] = path['xpos'][rows, count - 2]
        sites[:, index + 2] = path['xpos'][rows, count - 1]
    local = loader.make_data(legs, data.nenv, np.float32).replace(
        site_xpos=sites, cdof=data.cdof, subtree_com=data.subtree_com)
    result = _run(launch, tendon.build(legs), local)
    return data.replace(ten_J=result.ten_J)


def _consume(backend, data):
    from neuron_sim.actuation.core.transmission import kernel as transmission
    from neuron_sim.rigid.core.velocity import kernel as velocity

    _, _, model, _, launch = backend
    data = _run(launch, transmission.build(model), data)
    return _run(launch, velocity.build(model), data)


def _execute(backend, inputs):
    from neuron_sim.rigid.tendons.tendon import kernel as tendon

    _, _, model, _, launch = backend
    padded, valid = layout.pad(inputs, 1)
    physical = np.arange(128 * ((inputs.nenv + 127) // 128))
    np.testing.assert_array_equal(valid, physical < inputs.nenv, strict=True)
    data = _run(launch, tendon.build(model), padded)
    replay = _from_intervals(backend, data)
    np.testing.assert_array_equal(replay.ten_J, data.ten_J, strict=True)
    actual = _consume(backend, replay)
    result = {}
    for name in WRITES:
        values = getattr(actual, name)
        if name in ('wrap_obj', 'wrap_xpos'):
            values = values.copy()
            points = values.reshape(padded.nenv, 2 * model.nwrap, -1)
            points[np.arange(2 * model.nwrap) >= actual.ten_wrapnum.sum(axis=1)[:, None]] = 0
        np.testing.assert_array_equal(values, values[np.where(valid, physical, 0)], strict=True, err_msg=name)
        result[name] = values[valid]
    return result


def _identity(data, result):
    counts = result['ten_wrapnum']
    heights = data.qpos
    wrapped = (.25 + heights) < .5 * np.hypot(2, heights - .25)
    np.testing.assert_array_equal(counts, (2 + 2 * wrapped).astype(np.int32), strict=True, err_msg='ten_wrapnum')
    starts = result['ten_wrapadr']
    expected = np.column_stack((np.zeros_like(counts[:, 0]), counts[:, 0]))
    np.testing.assert_array_equal(starts, expected, strict=True, err_msg='ten_wrapadr')
    points = result['wrap_xpos'].reshape(data.nenv, -1, 3)
    rows = np.arange(data.nenv)[:, None]
    np.testing.assert_array_equal(points[rows, starts], data.site_xpos[:, :2], strict=True)
    np.testing.assert_array_equal(points[rows, starts + counts - 1], data.site_xpos[:, 2:], strict=True,
                                  err_msg='endpoint identity')


@pytest.fixture(scope='module')
def history(backend):
    _, source, model, _, _ = backend
    frames = []
    for frame, groups in enumerate(SHARDS):
        data, states = _inputs(source, model, frame)
        if frame:
            data = data.replace(**frames[-1][2])
        whole = _execute(backend, data)
        _identity(data, whole)
        order = np.concatenate(groups)
        np.testing.assert_array_equal(np.sort(order), IDS, strict=True)
        inverse = np.empty_like(order)
        inverse[order] = IDS
        parts = []
        for group in groups:
            local = layout._select(data, group, len(group))
            part = _execute(backend, local)
            _identity(local, part)
            parts.append(part)
        restored = {name: np.concatenate([part[name] for part in parts])[inverse] for name in WRITES}
        _identity(data, restored)
        frames.append((data, states, whole, restored))
    return frames


def _reports(backend, states, segment, result, numpy_ref=None):
    kernel_compare, source, _, _, _ = backend
    runner = kernel_compare.runner
    name = segment.BINDING.segment
    spec = kernel_compare.seglib.get(name)
    records = [runner.snapshot(spec, source, state, {}) for state in states]
    case = runner.Case(spec, name, '*', 'inline', '', len(states), 1614, 0, 1, source, source, states, records, {})
    table = kernel_compare.metrics.CaseTolerances(kernel_compare.metrics.Tolerances.load(), {})
    got = {field: result[field] for field in spec.writes}
    checks = runner.compare(case, got, table, 'float32', 'float32')
    assert {check.field for check in checks} == set(spec.writes)
    if numpy_ref is not None:
        want = {field: getattr(numpy_ref, field) for field in spec.writes}
        checks += kernel_compare.kernel_vs_reference(case, got, want, table)
    return checks


@pytest.mark.parametrize('frame', [0, 1])
@pytest.mark.parametrize('layout_index', [2, 3], ids=['whole', 'inverse'])
def test_path_and_consumers(backend, history, frame, layout_index):
    record = history[frame]
    numpy_ref, states = record[:2]
    for segment in SEGMENTS:
        numpy_ref = ops.locate(segment.BINDING.segment, 'reference').run(backend[2], numpy_ref)
        checks = _reports(backend, states, segment, record[layout_index], numpy_ref)
        for check in checks:
            assert check.ok and check.n, check.line()


@pytest.mark.parametrize('frame', [0, 1])
def test_inverse(history, frame):
    _, _, whole, restored = history[frame]
    for name in WRITES:
        np.testing.assert_array_equal(restored[name], whole[name], strict=True, err_msg=name)


def test_exit(history):
    before, after = (record[3]['ten_wrapnum'] for record in history)
    for counts in (before, after):
        assert set(map(tuple, counts)) == {(2, 2), (2, 4), (4, 2), (4, 4)}
    np.testing.assert_array_equal(after, 6 - before)


def test_reject_same_topology_neighbor(history):
    data, _, _, restored = history[0]
    points = restored['wrap_xpos'].copy()
    np.testing.assert_array_equal(restored['ten_wrapnum'][0], restored['ten_wrapnum'][4])
    points[[0, 4]] = points[[4, 0]]
    with pytest.raises(AssertionError, match='endpoint identity'):
        _identity(data, dict(restored, wrap_xpos=points))


def test_neighbor_intervals(backend, history):
    data, states, _, restored = history[0]
    current = data.replace(**restored)
    local = layout._select(current, np.array([1, 2]), 2)
    np.testing.assert_array_equal(local.ten_wrapnum, [[4, 2], [2, 4]])
    wrong = local.replace(ten_wrapadr=local.ten_wrapadr[::-1].copy(), ten_wrapnum=local.ten_wrapnum[::-1].copy())
    broken = _consume(backend, _from_intervals(backend, wrong))
    result = {name: getattr(broken, name) for name in WRITES}
    for segment, fields in ((tendon, {'ten_wrapadr', 'ten_wrapnum', 'ten_J'}),
                            (transmission, {'actuator_moment'}), (velocity, {'ten_velocity', 'actuator_velocity'})):
        checks = _reports(backend, states[1:3], segment, result)
        assert {check.field for check in checks if not check.ok} == fields
