"""Post-integration views of a two-link slider moving over a plane."""

import mujoco
import numpy as np

from neuron_sim.io.state import step_batch_views as views
from neuron_sim.sim import Sim
from neuron_sim.io.state.batch_view_step.static import BODY_FIELDS, CONTACT_FIELDS, VIEW_AXES
from tests.support import extension_case_runner as gate
from tests.support.segment_chip_measure import harness_path, metrics, mjref

MJCF = '''<mujoco>
  <option gravity="0 0 0" timestep=".00390625" iterations="4" ls_iterations="5">
    <flag island="disable"/>
  </option>
  <default><geom size=".125" mass="1" condim="1"/></default>
  <worldbody>
    <geom type="plane" size="2 2 .125"/>
    <body pos="0 0 .1171875"><joint type="slide" axis="1 0 0"/><geom/>
      <body pos=".5 0 0"><joint type="slide" axis="0 0 1"/><geom/></body>
    </body>
  </worldbody>
</mujoco>'''
NENV = 129
SELECT = dict(env_ids=tuple(reversed(range(NENV))), joint_ids=(1, 0), body_ids=(2, 1), slot_ids=(1, 0))
TABLE = metrics.Tolerances.load()
STATE = ('qpos', 'qvel', 'time', 'qacc_warmstart')


def initial(dtype):
    rows = np.arange(NENV, dtype=dtype)
    return dict(qpos=np.column_stack((rows / 256, (rows % 2) / 32)),
                qvel=np.column_stack((1 + rows / 256, np.zeros_like(rows))))


def reference(model, entry, state):
    expected = {name: [] for name in (*STATE[:3], *BODY_FIELDS)}
    contacts, replay = [], []
    for env in SELECT['env_ids']:
        data = mujoco.MjData(model)
        for name in STATE:
            setattr(data, name, entry[name][env])
        mujoco.mj_step(model, data)
        for name in STATE[:3]:
            expected[name].append(np.copy(getattr(data, name)))
            setattr(data, name, state[name][env])
        mujoco.mj_forward(model, data)
        for name in BODY_FIELDS:
            expected[name].append(getattr(data, name)[list(SELECT['body_ids'])])
        contacts.append(mjref.contacts(model, data))
        replay.append(metrics.replay32_source(model, data.geom_xpos, data.geom_xmat, contacts[-1]))
    return {name: np.asarray(values) for name, values in expected.items()}, contacts, replay


def trajectory(model, dtype):
    inputs = initial(dtype)
    rows = []
    for env in range(NENV):
        data = mujoco.MjData(model)
        data.qpos[:] = inputs['qpos'][env]
        data.qvel[:] = inputs['qvel'][env]
        rows.append(data)
    while True:
        for data in rows:
            mujoco.mj_step(model, data)
        yield {name: np.asarray([getattr(data, name) for data in rows]) for name in STATE[:3]}


def check(model, view, frame, state, reference_values):
    expected, contacts, replay = reference_values
    dtype = state['time'].dtype
    assert view.keys() == VIEW_AXES.keys()
    for name, ids in SELECT.items():
        np.testing.assert_array_equal(view[name], ids, err_msg=name)
    for name, value in (('generation', 0), ('frame', frame), ('ready', True), ('committed', True)):
        np.testing.assert_array_equal(view[name], np.full(NENV, value), strict=True, err_msg=name)
    np.testing.assert_array_equal(view['body_valid'], np.ones((NENV, 2), bool), strict=True)
    results = []
    for name, want in expected.items():
        actual = view[name]
        if name in ('qpos', 'qvel'):
            addresses = getattr(model, 'jnt_' + ('qposadr' if name == 'qpos' else 'dofadr'))[list(SELECT['joint_ids'])]
            shape = (NENV, len(addresses), 1)
            np.testing.assert_array_equal(view[name + '_adr'], np.broadcast_to(addresses[None, :, None], shape))
            np.testing.assert_array_equal(view[name + '_valid'], np.ones(shape, bool), strict=True)
            actual = actual[:, :, 0][:, np.argsort(addresses)]
        if name in STATE:
            np.testing.assert_array_equal(actual, state[name][list(SELECT['env_ids'])], strict=True, err_msg=name)
        segment = 'step' if name in STATE else 'com_vel' if name == 'cvel' else 'kinematics'
        results.append(metrics.check_array(name, actual, want, *TABLE.lookup(segment, name, dtype.name), dtype))

    valid = view['contact_valid']
    assert valid.dtype == bool and valid.shape == (NENV, 2) and valid.any() and not valid.all()
    for name in CONTACT_FIELDS:
        np.testing.assert_array_equal(view[name][~valid], -1 if name in CONTACT_FIELDS[:2] else 0, err_msg=name)
    np.testing.assert_array_equal(view['contact_includemargin'], 0)
    with harness_path():
        match = metrics.match_contacts(model, contacts, view, 'contact_assemble', TABLE, dtype.name, dtype,
                                       pointwise=dtype == np.float64, replay=replay)
    results.extend(match.results)
    for result in results:
        assert result.ok, result.line()
    assert not match.dropped and not match.boundary
    for row, mapping in enumerate(match.slot_to_mj):
        assert set(mapping) == set(np.flatnonzero(valid[row])) and len(mapping) == len(contacts[row]['geom'])
        for column, index in mapping.items():
            pair = contacts[row]['geom'][index]
            np.testing.assert_array_equal(view['contact_geom'][row, column], pair)
            assert view['contact_cand'][row, column] == SELECT['slot_ids'][column] == pair[1] - 1
    return {result.field: float(result.err / result.tol) for result in results if result.tol > 0}


def prepare():
    sim = Sim(MJCF, NENV, device='trn')
    extensions, _ = views.device_extensions(sim._model, NENV)
    views.enable(sim)
    sim.step()
    physics = ['kinematics', 'contact_assemble', 'constraint_assemble', 'solve_newton', 'integrate_euler']
    return sim, physics + [item.binding.segment for item in extensions]


def run(sim, required, level):
    dtype = np.float32 if required else np.float64
    model = mujoco.MjModel.from_xml_string(MJCF)
    if required:
        model = mjref.round_model_f32(model)
    sim.reset(**initial(dtype))
    if required:
        views.publish(sim)
    else:
        views.enable(sim)
    samples, retained = [], []
    independent = trajectory(model, dtype)
    state = sim.read(*STATE)
    for step, frame in enumerate((1, 3, 5), 1):
        entry = state
        if required:
            sample = gate.measure(sim, NENV, required)
            gate.check_step(sample, NENV, required)
            assert sample['accounting']['host_copies'] == 0
        else:
            sim.step()
            sample = {}
        state = sim.read(*STATE)
        before = sim.accounting()
        np.testing.assert_array_equal(state['time'], np.full(NENV, step * model.opt.timestep, dtype))
        snapshot = views.snapshot(sim)
        view = snapshot.read(**SELECT)
        views.publish(sim)
        published = views.snapshot(sim).read(**SELECT)
        for name, value in view.items():
            np.testing.assert_array_equal(published[name], value + 1 if name == 'frame' else value, strict=True)
        after = sim.accounting()
        if required:
            totals = {key: after['totals'][key] - before['totals'][key]
                      for key in ('calls', 'seconds', 'bytes_in', 'bytes_out')}
            copies = {key: after['copies'][key] - before['copies'][key] for key in ('in', 'out')}
            batches = (NENV * len(SELECT['slot_ids']) + 127) // 128
            assert copies == {'in': 4 * batches, 'out': 4 * batches}
            assert after['host_segments'] == 0 and min(totals.values()) > 0
            assert before['copies']['in'] == 0 and before['copies']['out'] > 0
            sample['state_read'] = dict(copies=before['copies'], bytes_out=before['totals']['bytes_out'])
            sample['read_publish_read'] = dict(copies=copies, version=frame + 1, **totals)
        np.testing.assert_array_equal(sim.read('time')['time'], state['time'])
        reference_values = reference(model, entry, state)
        ratios = check(model, view, frame, state, reference_values)
        free = {}
        for name, want in next(independent).items():
            floor, tolerance = TABLE.lookup('step', name, np.dtype(dtype).name, steps=step)
            free[name] = float(metrics.scaled(state[name], want, floor).max() / tolerance)
        if retained:
            previous = retained[-1][1]
            assert np.all(view['contact_pos'][:, 1, 0] != previous['contact_pos'][:, 1, 0])
        retained.append((snapshot, view, state, reference_values))
        sample.update(step=step, frame=frame, time=float(view['time'][0]), max_ratios=ratios,
                      trajectory_ratios=free, valid_contacts=int(view['contact_valid'].sum()),
                      entry_sha256={name: gate.digest(value) for name, value in entry.items()},
                      state_sha256={name: gate.digest(value) for name, value in state.items()},
                      view_sha256={name: gate.digest(value) for name, value in view.items()},
                      contact_pos=view['contact_pos'][0].tolist(), contact_geom=view['contact_geom'][0].tolist())
        samples.append(sample)
    for snapshot, original, _, _ in retained:
        for name, value in snapshot.read(**SELECT).items():
            np.testing.assert_array_equal(value, original[name], strict=True)
    report = dict(level=level, device='trn' if required else 'reference', nenv=NENV, selection=SELECT,
                  required_segments=required, resident_steps=samples)
    return report, model, retained
