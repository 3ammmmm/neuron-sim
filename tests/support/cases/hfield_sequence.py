"""Public resident terrain steps with one vertical degree of freedom."""

from copy import copy

import mujoco
import numpy as np

from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support.frame_scoring import CONTACT, SOLVE, STATE, FrameKey, Replay, Sample, mjref, score_frames
from tests.support.extension_case_runner import measure, warm_up

SHAPES = {'sphere': ('sphere', '.125', .125), 'capsule': ('capsule', '.125 .125', .25),
          'convex': ('box', '.0625 .0625 .125', .125)}
REQUIRED = ('contact_assemble', 'constraint_assemble', 'solve_newton', 'integrate_euler')
OUTPUT = (*STATE, *CONTACT, *SOLVE, 'ncon', 'pair_hit', 'cand_dist', 'contact_cand', 'efc_active',
          'flags', 'overflow_count')
NENV = 7
FRAMES = 3


def scene(family, nenv):
    kind, size, bottom = SHAPES[family]
    side = 2 if family == 'convex' else 5
    half = 1 if side == 2 else 2
    model = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option timestep=".002" solver="Newton" iterations="3" ls_iterations="4"><flag island="disable"/></option>
      <default><geom condim="1"/></default>
      <asset><hfield name="hill" nrow="{side}" ncol="{side}" size="{half} {half} .25 .5"/></asset>
      <worldbody><geom type="hfield" hfield="hill"/>
        <body pos=".6875 .25 {bottom}"><joint type="slide" axis="0 0 1"/>
          <geom type="{kind}" size="{size}" mass="1"/></body></worldbody></mujoco>''')
    axis = np.linspace(-half, half, side)
    heights = .5 + axis[None, :] / 16 + axis[:, None] / 8
    heights[-1, 0] += .125
    model.hfield_data[:] = heights.ravel()
    inputs = dict(qpos=np.linspace(.125, .13, nenv, dtype=np.float32)[:, None],
                  qvel=np.linspace(-.25, -.125, nenv, dtype=np.float32)[:, None])
    return mjref.round_model_f32(model), inputs


def values(data, names):
    return {name: np.array(getattr(data, name)) for name in names}


def replay(model, key, entry, acceleration):
    data = mujoco.MjData(model)
    for name, value in entry.items():
        setattr(data, name, value)
    mujoco.mj_step1(model, data)
    mujoco.mj_fwdActuation(model, data)
    mujoco.mj_fwdAcceleration(model, data)
    assert data.ncon == data.nefc == 1 and data.contact.dist[0] < 0
    mjref.round_data_f32(data)
    commit = copy(data)
    commit.qacc[:] = acceleration
    mujoco.mj_Euler(model, commit)
    return Replay(key, values(commit, STATE), data)


def score(model, family, level, trajectory):
    independent = [mujoco.MjData(model) for _ in range(NENV)]
    entries, outputs, references, replays = [], [], [], []
    for index, (entry, got) in enumerate(trajectory):
        for env, data in enumerate(independent):
            key = FrameKey('hfield', level, family, env, index)
            start = {name: entry[name][env] for name in STATE}
            if not index:
                for name, value in start.items():
                    setattr(data, name, value)
            mujoco.mj_step(model, data)
            references.append(Sample(key, values(data, STATE + SOLVE)))
            actual = {name: got[name][env] for name in STATE + SOLVE + CONTACT}
            actual['efc_force'] = actual['efc_force'][got['efc_active'][env]]
            entries.append(Sample(key, start))
            outputs.append(Sample(key, actual))
            replays.append(replay(model, key, start, actual['qacc']))
    return score_frames(capability='hfield', level=level, model=family, mjm=model, nenv=NENV,
                        nframe=FRAMES, fields=dict.fromkeys(STATE, 'integrate_euler'), contact=True, solve=True,
                        entries=entries, outputs=outputs, independent=references, replays=replays)


def record(model, family, trajectory, samples, checks):
    layout = make_contact_layout(loader.put_model(model))
    assert [item.name for item in layout.families] == ['hfield_' + family]
    assert model.geom_type.tolist() == [mujoco.mjtGeom.mjGEOM_HFIELD,
                                       getattr(mujoco.mjtGeom, 'mjGEOM_' + SHAPES[family][0].upper())]
    assert np.ptp(model.hfield_data) > 0
    if family != 'convex':
        assert layout.ncand < 2 * (model.hfield_nrow[0] - 1) * (model.hfield_ncol[0] - 1)
    frames = []
    for index, ((entry, got), sample) in enumerate(zip(trajectory, samples, strict=True)):
        assert not got['flags'].any() and not got['overflow_count'].any()
        assert got['pair_hit'].all() and np.all(got['ncon'] == 1)
        active = got['contact_dist'] < 0
        np.testing.assert_array_equal(active.sum(axis=1), 1)
        np.testing.assert_array_equal(got['efc_active'], active)
        assert got['cand_dist'].shape == (NENV, layout.ncand)
        candidates = got['contact_cand'][active]
        assert np.all((0 <= candidates) & (candidates < layout.ncand))
        np.testing.assert_array_equal(got['cand_dist'][np.arange(NENV), candidates], got['contact_dist'][active])
        np.testing.assert_array_equal(got['contact_geom'][active], np.repeat(layout.pair_geom, NENV, axis=0))
        assert np.all(got['efc_force'][active] > 0) and np.all(got['qfrc_constraint'] > 0)
        assert np.all(got['qvel'] > entry['qvel']) and np.all(got['qpos'] != entry['qpos'])
        peaks = {}
        for key, paths in checks.items():
            if key.frame == index:
                for path, results in paths.items():
                    ratios = peaks.setdefault(path, {})
                    for result in results:
                        if result.tol:
                            ratios[result.field] = max(ratios.get(result.field, 0.), float(result.err / result.tol))
        frames.append(dict(index=index, sample=sample, ratios=peaks,
                           entry={name: entry[name].tolist() for name in STATE},
                           commit={name: got[name].tolist() for name in STATE},
                           contact={name: got[name][active].tolist() for name in CONTACT},
                           candidate=candidates.tolist(), efc_force=got['efc_force'][active].tolist(),
                           qacc=got['qacc'].tolist(), qfrc_constraint=got['qfrc_constraint'].tolist()))
    return dict(geom_type=model.geom_type.tolist(), pair=layout.pair_geom.tolist(), ncand=layout.ncand,
                elevation=model.hfield_data.reshape(model.hfield_nrow[0], -1).tolist(), frames=frames)


def run(family):
    model, inputs = scene(family, NENV)
    sim, allocations = warm_up(dict(source=model, nenv=NENV, inputs=inputs))
    for level in ('3', '4'):
        sim.reset()
        sim.write(**inputs)
        trajectory, samples = [], []
        for index in range(FRAMES):
            entry = sim.read(*STATE)
            if not index:
                for name, value in inputs.items():
                    np.testing.assert_array_equal(entry[name], value)
            samples.append(measure(sim, NENV, REQUIRED))
            trajectory.append((entry, sim.read(*OUTPUT)))
        checks = score(model, family, level, trajectory)
        case = record(model, family, trajectory, samples, checks)
        yield level, dict(case, warmup_allocations=allocations)
