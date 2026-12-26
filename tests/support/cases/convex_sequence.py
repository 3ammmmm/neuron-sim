"""Public-step collision of a moving octahedral hull with a fixed sphere."""

import mujoco
import numpy as np

from neuron_sim.contact.core.contact_assemble.static import BINDING
from tests.support.cases.cone_sequence import SOLVE, STATE, TABLE, _assemble, check_solve, collision, metrics, mjref
from tests.support import extension_case_runner

SEGMENTS = ('contact_assemble', 'constraint_assemble', 'solve_newton', 'integrate_euler')
OUTPUTS = (*BINDING.writes, 'efc_active', 'efc_J', *SOLVE, *STATE)


def scene(dtype):
    model = mujoco.MjModel.from_xml_string('''<mujoco>
      <option timestep=".00390625" gravity="0 0 -8" solver="Newton" iterations="4" ls_iterations="5"
              cone="elliptic" jacobian="dense"><flag island="disable"/></option>
      <asset><mesh name="hull" vertex=".125 0 0  -.125 0 0  0 .1875 0  0 -.1875 0  0 0 .25  0 0 -.25"/></asset>
      <default><geom condim="1"/></default>
      <worldbody><geom type="sphere" size=".25"/>
        <body><joint type="slide" axis="0 0 1"/><geom type="mesh" mesh="hull" mass="1"/></body>
      </worldbody></mujoco>''')
    return mjref.round_model_f32(model) if dtype == np.float32 else model


def initial(dtype):
    return dict(qpos=.5 + (np.arange(-3, 4, dtype=dtype)[:, None] + .25) / 1024,
                qvel=np.full((7, 1), -.375, dtype))


def ratio(segment, field, got, want):
    limits = TABLE.lookup(segment, field, got.dtype.name)
    result = metrics.check_array(field, got, np.asarray(want), *limits, got.dtype)
    assert result.ok, result.line()
    return float(result.err / result.tol)


def check_frame(model, entry, actual):
    dtype = entry['qpos'].dtype
    sources = [collision(model, entry, env) for env in range(len(entry['time']))]
    records = [mjref.contacts(model, source) for source in sources]
    replay = [metrics.replay32_source(model, source.geom_xpos, source.geom_xmat, record)
              for source, record in zip(sources, records, strict=True)]
    match = metrics.match_contacts(model, records, actual, 'narrowphase_sphere_mesh', TABLE, dtype.name, dtype,
                                   pointwise=dtype == np.float64, replay=replay)
    for result in match.results:
        assert result.ok, result.line()
    assert not match.dropped and not actual['flags'].any() and not actual['overflow_count'].any()
    active = np.array([source.ncon == 1 for source in sources])
    np.testing.assert_array_equal(actual['ncon'], active.astype(int))
    np.testing.assert_array_equal(actual['efc_active'], active[:, None], err_msg='active mesh constraint')
    np.testing.assert_array_equal(actual['contact_cand'][:, 0], np.where(active, 0, -1))
    assert actual['pair_hit'][active].all()
    for name in ('contact_geom', 'broadphase_geom'):
        np.testing.assert_array_equal(actual[name][active, 0], np.tile([0, 1], (active.sum(), 1)))
    for field in ('dist', 'pos', 'frame'):
        np.testing.assert_array_equal(actual['cand_' + field][active], actual['contact_' + field][active])
    ratios = dict(contact=max(float(item.err / item.tol) for item in match.results if item.tol), solve=0.)
    for env, source in enumerate(sources):
        assert match.slot_to_mj[env] == ({0: 0} if active[env] else {})
        _assemble(model, source, dtype)
        assert source.nefc == source.ncon == int(active[env])
        if active[env]:
            assert source.contact[0].efc_address == 0 and actual['contact_dim'][env, 0] == 1
            assert actual['efc_force'][env, 0] > 0 and actual['qfrc_constraint'][env, 0] > 0
            for field in ('includemargin', 'friction', 'solref', 'solreffriction', 'solimp'):
                name = 'contact_' + field
                value = ratio('contact_assemble', name, actual[name][env], records[env][field])
                ratios[name] = max(ratios.get(name, 0.), value)
            value = ratio('constraint_assemble', 'efc_J', actual['efc_J'][env], source.efc_J.reshape(1, 1))
            ratios['efc_J'] = max(ratios.get('efc_J', 0.), value)
        ratios['solve'] = max(ratios['solve'], check_solve(model, source, np.arange(source.nefc), actual, env))
        source.qacc[:] = actual['qacc'][env]
        mujoco.mj_Euler(model, source)
    for name in STATE:
        ratios[name] = ratio('integrate_euler', name, actual[name], [getattr(source, name) for source in sources])
    np.testing.assert_array_equal(actual['qacc_warmstart'], actual['qacc'])
    return ratios


def independent(model, states, actual):
    for state in states:
        mujoco.mj_step(model, state)
        assert not state.warning.number.any()
    ratios = {}
    for name in STATE:
        segment, field = ('forward', 'qacc') if name == 'qacc_warmstart' else ('step', name)
        floor, tol = TABLE.lookup(segment, field, actual[name].dtype.name)
        expected = np.asarray([getattr(state, name) for state in states])
        ratios[name] = float(metrics.scaled(actual[name], expected, floor).max() / tol)
        assert np.isfinite(ratios[name])
    return ratios


def sequence(sim, model, dtype):
    inputs = initial(dtype)
    sim.reset(**inputs)
    previous = dict(**inputs, time=np.zeros(7, dtype), qacc_warmstart=np.zeros_like(inputs['qvel']))
    states = [mujoco.MjData(model) for _ in range(7)]
    for env, state in enumerate(states):
        state.qpos[:], state.qvel[:] = inputs['qpos'][env], inputs['qvel'][env]
    for index in range(4):
        entry = sim.read(*STATE)
        for name in STATE:
            np.testing.assert_array_equal(entry[name], previous[name], err_msg=f'frame {index}: {name}')
        with mjref.blocked() as blocked:
            if dtype == np.float32:
                sample = extension_case_runner.measure(sim, len(states), SEGMENTS)
            else:
                sim.step(1)
                sample = {}
        assert not blocked
        actual = sim.read(*OUTPUTS)
        sample.update(frame=index, entry_sha256={name: extension_case_runner.digest(value) for name, value in entry.items()},
                      actual_sha256={name: extension_case_runner.digest(value) for name, value in actual.items()},
                      max_ratios=check_frame(model, entry, actual), independent=independent(model, states, actual),
                      values={name: actual[name].tolist() for name in (*STATE, *SOLVE, 'efc_active', 'ncon',
                                                                       'contact_geom', 'contact_dist', 'contact_cand')})
        yield sample, entry, actual
        previous = actual
