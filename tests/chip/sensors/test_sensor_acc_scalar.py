"""Resident transmission, staged force limits and scalar sensor writes."""

from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from neuron_sim.runtime.accounting import Recorder
from neuron_sim.types import SensorType
from tests.support.segment_chip_measure import metrics

pytestmark = pytest.mark.chip

RULES = metrics.Tolerances.load().for_model('*')
SIZES = (1, 7, 128, 131)
STAGES = {
    'transmission': ('actuator_length', 'actuator_moment'),
    'actuation': ('actuator_force', 'qfrc_actuator'),
    'sensor_acc_scalar': ('sensordata',),
}
COMMANDS = {
    'zero': (0, 0),
    'first_only_clipped': (3, .5),
    'joint_upper_only': (.875, -.5),
    'joint_lower_only': (-.25, .75),
    'both_levels': (-2, 2),
    'cancel': (.75, .5),
    'withdraw_second': (.75, 0),
    'second_only_clipped': (-.375, -2),
    'upper_boundary': (1, -.125),
    'lower_boundary': (-.5, .25),
    'release': (0, 0),
}
SENSORS = (
    '<jointpos name="pos" joint="shared"/>',
    '<actuatorfrc name="second_raw" actuator="second"/>',
    '<jointactuatorfrc name="independent_total" joint="independent"/>',
    '<jointvel name="vel" joint="independent"/>',
    '<jointactuatorfrc name="total" joint="shared"/>',
    '<actuatorfrc name="first_raw" actuator="first"/>',
    '<actuatorfrc name="first_cut" actuator="first" cutoff=".75"/>',
    '<actuatorfrc name="independent_raw" actuator="ref"/>',
    '<jointactuatorfrc name="total_cut" joint="shared" cutoff="2"/>',
    '<jointpos name="guard" joint="independent"/>',
)


def make_model(reverse):
    sensors = ''.join(SENSORS[::-1] if reverse else SENSORS)
    return mujoco.MjModel.from_xml_string(f'''
      <mujoco><option gravity="0 0 0"/><worldbody>
        <body><joint name="independent" type="slide"/><geom size=".1"/></body>
        <body pos="2 0 0"><joint name="shared" type="{'hinge' if reverse else 'slide'}"
          actuatorfrcrange="-4 5"/><geom size=".1"/></body>
      </worldbody><actuator>
        <general name="first" joint="shared" gear="2" gainprm="2" forcerange="-1 2"/>
        <motor name="ref" joint="independent" gear="-4"/>
        <general name="second" joint="shared" gear="-3" gainprm="2" forcerange="-2 3"/>
      </actuator><sensor>{sensors}</sensor></mujoco>''')


def reference(source, inputs):
    rows = []
    moment = np.empty((len(inputs['ctrl']), source.nout, source.nv))
    for index, matrix in enumerate(moment):
        row = mujoco.MjData(source)
        for name, values in inputs.items():
            getattr(row, name)[:] = values[index]
        mujoco.mj_fwdPosition(source, row)
        mujoco.mj_fwdVelocity(source, row)
        mujoco.mj_fwdActuation(source, row)
        mujoco.mj_sensorAcc(source, row)
        mujoco.mju_sparse2dense(matrix, row.actuator_moment, row.moment_rownnz, row.moment_rowadr, row.moment_colind)
        assert not row.warning.number.any()
        rows.append(row)
    return {name: moment if name == 'actuator_moment' else np.stack([getattr(row, name) for row in rows])
            for fields in STAGES.values() for name in fields}


def launch(model, state, segment, batches, kernels):
    from neuron_sim.runtime import device as _device
    _, session = _device._runtime()
    with patch.object(type(session), 'execute', wraps=session.execute) as execute:
        assert launcher.run_segment(model, state, segment, device='trn') is state
        assert execute.call_count == len(batches)
    info = launcher.last_run()
    assert info['device'] == 'trn' and info['execution'] == 'chip' and info['uploads'] == 0
    events = info['launches']
    assert [event['nenv'] for event in events] == batches
    for event in events:
        assert event['kernel'] == segment and event['executed'] == 'chip' and event['seconds'] > 0
        stats = {key: event[key] for key in ('instructions', 'sbuf_peak')}
        assert kernels.setdefault(segment, stats) == stats
    return [event['seconds'] for event in events]


def compare(segment, name, value, expected):
    assert value.dtype == np.float32 and value.shape == expected.shape
    ratios = []
    for level in ('float32', 'chip'):
        floor, tolerance = RULES.lookup(segment, name, level)
        result = metrics.check_array(name, value, expected, floor, tolerance, 'float32')
        assert result.ok, f'{segment}.{name}: {result.line()}'
        ratios.append(float(result.err / tolerance))
    return max(ratios)


def replay(nenv, reverse):
    from neuron_sim.runtime import device as _device
    source = make_model(reverse)
    model = loader.put_model(source).cast(np.float32)
    state = _device.upload(model, loader.make_data(model, nenv, np.float32))
    ids = np.arange(nenv)
    batches = [min(128, nenv - start) for start in range(0, nenv, 128)]
    commands = np.array(list(COMMANDS.values()), np.float32)
    written = source.sensor_needstage == mujoco.mjtStage.mjSTAGE_ACC
    assert written.sum() == 7 and np.all(source.sensor_dim == 1)
    spans = {source.sensor(index).name: [int(start), int(start + dim)]
             for index, (start, dim) in enumerate(zip(source.sensor_adr, source.sensor_dim, strict=True))}
    mask = np.zeros(source.nsensordata, dtype=bool)
    mask[source.sensor_adr[written]] = True
    kernels, frames, ratios, errors = {}, [], {}, {}
    for frame, label in enumerate(COMMANDS):
        shared = commands[(ids + frame) % len(commands)]
        ctrl = np.column_stack((shared[:, 0], 2 + ids / 256, shared[:, 1])).astype(np.float32)
        qpos = np.column_stack((ids / 512 + .25, -.125 - frame / 64 - ids / 512)).astype(np.float32)
        sentinel = np.arange(nenv * source.nsensordata, dtype=np.float32).reshape(nenv, -1) + 4096 * (frame + 1)
        inputs = dict(ctrl=ctrl, qpos=qpos, sensordata=sentinel)
        expected = reference(source, inputs)
        for name, values in inputs.items():
            _device.write(state, name, ids, values, Recorder())
        actual, seconds = {}, {}
        for segment, fields in STAGES.items():
            seconds[segment] = launch(model, state, segment, batches, kernels)
            for name in fields:
                value = actual[name] = _device.read_field(state, name)
                ratio = compare(segment, name, value, expected[name])
                ratios[name] = max(ratios.get(name, 0.), ratio)
                errors[name] = max(errors.get(name, 0.), float(np.max(np.abs(value - expected[name]))))
            for name, original in (inputs | actual).items():
                if name not in fields:
                    np.testing.assert_array_equal(_device.read_field(state, name).view(np.uint32),
                                                  original.view(np.uint32), err_msg=f'{segment} changed {name}')
        changed = actual['sensordata'] != sentinel
        np.testing.assert_array_equal(changed, np.broadcast_to(mask, changed.shape))
        np.testing.assert_array_equal(actual['sensordata'][:, ~mask], sentinel[:, ~mask])
        frames.append(dict(case_env0=label, ctrl=ctrl[0].tolist(), seconds=seconds,
                           changed_slots=np.flatnonzero(changed[0]).tolist(),
                           chip={key: value[0].tolist() for key, value in actual.items()},
                           mujoco={key: value[0].tolist() for key, value in expected.items()}))
    return dict(nenv=nenv, reverse=reverse, batches=batches, sensor_ranges=spans, kernels=kernels,
                gear=source.actuator_gear[:, 0].tolist(), gain=source.actuator_gainprm[:, 0].tolist(),
                actuator_ranges=source.actuator_forcerange.tolist(), joint_ranges=source.jnt_actfrcrange.tolist(),
                max_abs_error=errors, max_error_over_bound=ratios, frames=frames)


@pytest.mark.parametrize('nenv', SIZES)
@pytest.mark.parametrize('reverse', (False, True))
def test_force_sensors(nenv, reverse):
    replay(nenv, reverse)


@pytest.mark.parametrize('fault,field', [('backfill', 'sensor_acc_scalar.sensordata'),
                                         ('unit_gear', 'actuation.qfrc_actuator'),
                                         ('before_joint_clip', 'actuation.qfrc_actuator'),
                                         ('before_clip', 'actuation.actuator_force')])
def test_reject_fault(monkeypatch, fault, field):
    from neuron_sim.actuation.core.actuation import kernel as actuation
    from neuron_sim.sensors.core.sensor_acc_scalar import kernel as sensor_acc_scalar
    groups = sensor_acc_scalar._groups
    limit = actuation._limit_forces

    def wrong_sources(model):
        for kind, name, layout, indices, destination in groups(model):
            if kind == SensorType.ACTUATORFRC:
                name = 'qfrc_actuator'
                indices = model.jnt_dofadr[model.actuator_trnid[indices, 0]]
            yield kind, name, layout, indices, destination

    def wrong_limits(context, model, tables, force):
        if fault == 'unit_gear':
            limit(context, model, tables, force)
            entry = context.fields['actuator_moment'].rows(0, 1).cols(1)
            context.issue('fill', entry, entry, 1.)

    if fault == 'backfill':
        monkeypatch.setattr(sensor_acc_scalar, '_groups', wrong_sources)
    elif fault == 'before_joint_clip':
        tables = actuation.tables
        monkeypatch.setattr(actuation, 'tables', lambda model: dict(tables(model), joint_limit=()))
    else:
        monkeypatch.setattr(actuation, '_limit_forces', wrong_limits)
    with pytest.raises(AssertionError, match=field):
        replay(7, False)
