"""Loaded plane/sphere contact: opposite spins about the normal and a tangent."""

import json

import mujoco
import numpy as np

from tests.support import fixtures as testing
from neuron_sim.solver.core.step_friction_cone import EXTENSION
from neuron_sim.contact.core.contact_assemble.static import BINDING
from tests.support.cases import cone_sequence as cone
from tests.support import extension_case_runner as gate

REQUIRED = ('contact_assemble', 'constraint_assemble', 'row_owners', 'cone_step', 'integrate_euler')
OUTPUTS = (*cone.STATE, *cone.SOLVE, *BINDING.writes, 'efc_J', 'efc_active')
MODES = {'torsion': (slice(0, 2), 1, 3), 'rolling': (slice(2, 4), 2, 5)}


def case(dtype):
    model = mujoco.MjModel.from_xml_string('''<mujoco>
      <option gravity="0 0 -16" timestep=".001953125" cone="elliptic" jacobian="dense"
              solver="Newton" iterations="4" ls_iterations="20"><flag island="disable"/></option>
      <default><geom condim="6" friction=".5 .125 .125"/></default>
      <worldbody>
        <geom type="plane" size="2 2 .1"/>
        <body>
          <joint type="slide" axis="0 0 1"/>
          <joint type="hinge" axis="0 0 1"/>
          <joint type="hinge" axis="1 0 0"/>
          <geom type="sphere" size=".125" mass="1"/>
        </body>
      </worldbody></mujoco>''')
    if dtype == np.float32:
        model = cone.mjref.round_model_f32(model)
    qvel = np.array([[0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype)
    qpos = np.zeros_like(qvel)
    qpos[:, 0] = .12109375
    return dict(source=model, nenv=len(qvel), inputs=dict(qpos=qpos, qvel=qvel), extensions=(EXTENSION,))


def check_response(entry, actual, mode):
    envs, joint, row = MODES[mode]
    omega = entry['qvel'][envs, joint]
    torque = actual['efc_force'][envs, row] * actual['efc_J'][envs, row, joint]
    assert np.all(actual['efc_force'][envs, 0] > 0)
    assert np.all(omega * torque < 0), mode
    contributions = actual['efc_J'][envs, :, joint] * actual['efc_force'][envs]
    np.testing.assert_array_equal(actual['qfrc_constraint'][envs, joint], contributions.sum(axis=1), err_msg=mode)
    assert np.all(omega * actual['qfrc_constraint'][envs, joint] < 0)
    assert np.all(omega * actual['qacc'][envs, joint] < 0)
    assert np.all(np.abs(actual['qvel'][envs, joint]) < np.abs(omega))
    assert np.all((actual['qpos'][envs, joint] - entry['qpos'][envs, joint]) * omega > 0)


def check_frame(model, entry, actual):
    dtype = entry['qvel'].dtype
    sources = [cone.collision(model, entry, env) for env in range(len(entry['time']))]
    records = [cone.mjref.contacts(model, source) for source in sources]
    replay = [cone.metrics.replay32_source(model, source.geom_xpos, source.geom_xmat, record)
              for source, record in zip(sources, records, strict=True)]
    match = cone.metrics.match_contacts(model, records, actual, 'contact_assemble', cone.TABLE,
                                        dtype.name, dtype, params=True, pointwise=dtype == np.float64, replay=replay)
    for result in match.results:
        assert result.ok, result.line()
    assert not match.dropped and not actual['flags'].any() and not actual['overflow_count'].any()
    assert np.all(actual['ncon'] == 1) and np.all(actual['contact_dim'] == 6)
    assert np.all(actual['contact_friction'][:, :, 2:] > 0)
    ratios = []
    for env, source in enumerate(sources):
        assert match.slot_to_mj[env] == {0: 0}
        cone._assemble(model, source, dtype)
        assert source.nefc == 6 and source.contact[0].efc_address == 0
        assert np.all(source.efc_type == mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC)
        order = np.flatnonzero(actual['efc_active'][env])
        np.testing.assert_array_equal(order, np.arange(6))
        testing.assert_fields({'efc_J': actual['efc_J'][env, order]},
                              {'efc_J': source.efc_J.reshape(6, model.nv)}, 'constraint_assemble', dtype=dtype)
        ratios.append(cone.check_solve(model, source, order, actual, env))
        source.qacc[:] = actual['qacc'][env]
        mujoco.mj_Euler(model, source)
        testing.assert_fields({name: actual[name][env] for name in cone.STATE},
                              {name: getattr(source, name) for name in cone.STATE}, 'integrate_euler', dtype=dtype)
    for mode in MODES:
        check_response(entry, actual, mode)
    return float(max(ratios))


def independent(model, states, actual):
    for state in states:
        mujoco.mj_step(model, state)
        assert not state.warning.number.any()
    ratios = {}
    for name in (*cone.STATE, 'qacc', 'qfrc_constraint'):
        segment = 'step' if name in ('qpos', 'qvel', 'time') else 'forward'
        field = 'qacc' if name == 'qacc_warmstart' else name
        floor, tol = cone.TABLE.lookup(segment, field, actual[name].dtype.name)
        expected = np.array([getattr(state, name) for state in states])
        ratios[name] = float(np.max(abs(actual[name] - expected) / ((abs(expected) + floor) * tol)))
        assert np.isfinite(ratios[name])
    return ratios


def collect(level, folder):
    config = case(np.float32)
    model, nenv = config['source'], config['nenv']
    sim, allocations = gate.warm_up(config)
    sim.reset(**config['inputs'])
    previous = dict(**config['inputs'], time=np.zeros(nenv, np.float32),
                    qacc_warmstart=np.zeros_like(config['inputs']['qvel']))
    states = [mujoco.MjData(model) for _ in range(nenv)]
    for env, state in enumerate(states):
        state.qpos[:] = previous['qpos'][env]
        state.qvel[:] = previous['qvel'][env]
    frames = []
    for _ in range(4):
        entry = sim.read(*cone.STATE)
        for name in cone.STATE:
            np.testing.assert_array_equal(entry[name], previous[name])
        with cone.mjref.blocked() as blocked:
            sample = gate.measure(sim, nenv, REQUIRED)
        assert not blocked
        actual = sim.read(*OUTPUTS)
        sample['max_solve_ratio'] = check_frame(model, entry, actual)
        sample['independent_ratios'] = independent(model, states, actual)
        sample['entry'] = {name: value.tolist() for name, value in entry.items()}
        sample['outputs'] = {name: value.tolist() for name, value in actual.items() if not name.startswith('cand_')}
        frames.append(sample)
        previous = actual
    report = dict(level=level, device='trn', nenv=nenv, required_segments=REQUIRED, warmup_allocations=allocations,
                  modes={name: dict(envs=list(range(envs.start, envs.stop)), joint=joint, row=row)
                         for name, (envs, joint, row) in MODES.items()}, frames=frames)
    (folder / f'friction_l{level}.json').write_text(json.dumps(report, allow_nan=False) + '\n')
    return report
