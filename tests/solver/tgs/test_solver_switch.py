"""Cross model-local solver boundaries through public motion snapshots only."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, loader
from neuron_sim.solver.pgs import step_pgs
from neuron_sim.solver.tgs import step_tgs
from neuron_sim.sim import Sim
from neuron_sim.solver.pgs.pgs_solve.static import HISTORY
from neuron_sim.solver.pgs.pgs_solve import reference as pgs_solve
from neuron_sim.solver.tgs.tgs_integrated_solve import reference as tgs_integrated_solve
from tests.support import compiled
from tests.support.chip_probe import resources
from tests.support.cases.solver_transition_reference import ARMS, DT, FRAMES, SUBSTEPS, replay
from tests.solver.pgs.test_step_pgs_behaviour import _compare
from tests.solver.tgs.test_tgs_integrated_solve import compare

equal = np.testing.assert_array_equal
OPTIONS = dict(substeps=SUBSTEPS, iterations=1, restitution=.25)
MOTION = ('qpos', 'qvel', 'time')
# the TGS segment of a step also reads qacc_smooth: its sweeps start from the free velocity
SOLVERS = {'P': pgs_solve.BINDING, 'T': step_tgs.tgs(**OPTIONS).binding}


def _tgs(model, entry):
    """The TGS frame of a step: the free velocity is the entry velocity plus timestep * qacc_smooth."""
    free = entry.dtype.type(model.opt.timestep) * entry.qacc_smooth
    return tgs_integrated_solve.run(model, entry, **OPTIONS, free=free)


def _scene():
    planes = ''.join(f'<body mocap="true"><geom name="floor{key}" type="plane" size="2 2 .125"/></body>'
                     for key in range(len(ARMS)))
    balls = ''.join(f'<geom name="ball{key}" pos="{arm} 0 .123046875" size=".125"/>'
                    for key, arm in enumerate(ARMS))
    pairs = ''.join(f'<pair geom1="floor{key}" geom2="ball{key}" condim="1"/>' for key in range(len(ARMS)))
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option timestep="{DT}" iterations="1" gravity="0 0 0" cone="elliptic"/>
      <custom><numeric name="max_contact_points" data="2"/></custom>
      <default><geom contype="0" conaffinity="0"/></default>
      <worldbody>{planes}<body><freejoint/>
        <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>{balls}</body></worldbody>
      <contact>{pairs}</contact></mujoco>''')


def _contacts(source, sim, before):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    expected, rounded = [], []
    data = sim._data
    for env in range(data.nenv):
        state = mujoco.MjData(source)
        state.time = before['time'][env]
        for name in ('qpos', 'qvel', 'mocap_pos'):
            getattr(state, name)[:] = before[name][env]
        mujoco.mj_forward(source, state)
        contact = mjref.contacts(source, state)
        expected.append(contact)
        rounded.append(metrics.replay32_source(source, data.geom_xpos[env], data.geom_xmat[env], contact))
    match = metrics.match_contacts(source, expected, loader.get_data(sim._model, data), 'contact_assemble',
                                   metrics.Tolerances.load(), 'float32', data.dtype, params=True,
                                   pointwise=True, replay=rounded)
    for result in match.results:
        assert result.ok, result.line()


def _observe(patch, level, folders):
    from nki import _config

    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    simulate, dispatch = _conv.Kernel.simulate_batch, launcher.run_segment
    bindings = {binding.segment: binding for binding in SOLVERS.values()}
    batches, ports = [], []
    if level == 'trn2':
        compile_trn2 = compiled.namespace()['compile_trn2']

    def launch(kernel, *args):
        if kernel.segment not in bindings:
            return simulate(kernel, *args)
        binding = bindings[kernel.segment]
        assert (kernel.reads, kernel.writes) == (binding.reads, binding.writes)
        assert 0 < kernel.sbuf_peak <= _conv.CAPACITY
        batches.append(kernel.segment)
        if level == 'nki':
            with _testing.simulator_only():
                return simulate(kernel, *args)
        folder = folders.mktemp(kernel.segment)
        with _config.neuron_cc_flags('--internal-print-after=coloring_allocator_sb'):
            _, output = compile_trn2(kernel.function, *args, artifacts_dir=str(folder), simulate_compiled=True)
        report = resources(folder)
        assert report['neff_bytes'] > 0 and 0 < report['sbuf_bytes_per_partition'] <= _conv.CAPACITY
        return output

    def observe(model, data, segment, *, device):
        result = dispatch(model, data, segment, device=device)
        if segment in bindings:
            assert device == 'sim'
            ports.append((data, result))
        return result

    patch.setattr(_conv.Kernel, 'simulate_batch', launch)
    patch.setattr(launcher, 'run_segment', observe)

    def advance(sim, branch):
        batches.clear()
        ports.clear()
        with _testing.simulator_only():
            sim.step()
        route = [step['segment'] for step in launcher.last_run()['steps']]
        segment = SOLVERS[branch].segment
        tail = ['integrate_euler'] if branch == 'P' else []
        assert route[route.index('acceleration') + 1:] == [segment, 'check_state', *tail]
        assert batches == [segment] * ((sim._data.nenv + 127) // 128)
        pair, = ports
        return pair

    return advance


def _floors(position, candidates):
    planes = np.zeros((len(position), len(ARMS), 3), np.float32)
    planes[..., 2] = -4
    scalar, turn = position[:, 3], position[:, 5]
    for slot, key in enumerate(candidates):
        if key >= 0:
            center = position[:, 2] - 2 * scalar * turn * ARMS[key] + (1 - 2 * turn**2) * .123046875
            planes[:, key, 2] = center - .125 + 1 / 256 - slot / 1024
    return planes


def _planar(branch, entry, before, previous):
    """The one-sweep response with actual sphere arms and signed gaps in x-z."""
    pose = before['qpos'].astype(float)
    speed, spin = before['qvel'][:, [2, 4]].astype(float).T
    spin = -spin
    valid = entry.contact_cand >= 0
    arm = entry.contact_pos[:, :, 0].astype(float) - pose[:, :1]
    rise = entry.contact_pos[:, :, 2].astype(float) - pose[:, 2:3]
    temporal = branch == 'T'
    gap = np.where(valid, entry.contact_dist, 0.).astype(float) if temporal else np.zeros_like(arm)
    steps = SUBSTEPS if temporal else 1
    duration = DT / steps
    closed = np.zeros_like(valid)
    displacement = np.zeros_like(speed)
    turn = np.zeros_like(speed)
    for _ in range(steps):
        cosine, sine = np.cos(turn[:, None]), np.sin(turn[:, None])
        lever = arm * cosine - rise * sine
        separation = gap + displacement[:, None] + arm * sine + rise * (cosine - 1)
        incoming = speed[:, None] + lever * spin[:, None]
        impact = valid & ~closed & (incoming < 0) & (separation + duration * incoming <= 0)
        closed |= impact
        bound = -separation / duration
        target = np.where(impact, np.maximum(bound, -incoming / 4), bound) * temporal
        load = np.zeros_like(gap)
        if not temporal and previous is not None:
            match = entry.contact_cand[:, :, None] == previous['pgs_contact_id'][:, None, :]
            match &= valid[:, :, None] & previous['pgs_contact_valid'][:, None, :]
            load[:] = (match * previous['pgs_contact_impulse'][:, None, :, 0]).sum(axis=2)
        cross = 1 + lever[:, 0] * lever[:, 1]
        for slot in (0, 1):
            rhs = target[:, slot] - incoming[:, slot] - cross * load[:, 1 - slot]
            load[:, slot] = valid[:, slot] * np.maximum(0, rhs / (1 + lever[:, slot] ** 2))
        speed += load.sum(axis=1)
        spin += (lever * load).sum(axis=1)
        displacement += duration * speed
        turn += duration * spin
    angle = np.arctan2(-pose[:, 5], pose[:, 3]) + turn / 2
    pose[:, 2] += displacement
    pose[:, 3], pose[:, 5] = np.cos(angle), -np.sin(angle)
    return pose, np.column_stack((speed, -spin)), load


@pytest.fixture(scope='module', params=[pytest.param('nki', marks=pytest.mark.simulator),
                                        pytest.param('trn2', marks=[pytest.mark.simulator, pytest.mark.compiled])])
def level(request):
    return request.param


@pytest.fixture(scope='module', params=[('PTPTPT', 7), ('TPTPTP', 1), ('PPT', 129), ('TTP', 7)],
                ids=lambda case: f'{case[0]}-{case[1]}')
def trajectory(request, level, tmp_path_factory):
    sequence, count = request.param
    source = _scene()
    scale = 1 + np.arange(count, dtype=np.float32) / 256
    motion = dict(qpos=np.zeros((count, 7), np.float32), qvel=np.zeros((count, 6), np.float32), time=scale.copy())
    motion['qpos'][:, 2] = scale / 8
    motion['qpos'][:, 3] = 1
    motion['qvel'][:, 4] = -scale / 8
    records = []
    temporal = Sim(source, count, 'sim')
    step_tgs.enable(temporal, **OPTIONS)
    with pytest.MonkeyPatch.context() as patch:
        advance = _observe(patch, level, tmp_path_factory)
        for index, branch in enumerate(sequence):
            if not index or branch != sequence[index - 1]:
                if branch == 'P':
                    sim = Sim(source, count, 'sim')
                    step_pgs.enable(sim)
                else:
                    sim = temporal
                sim.write(**motion)
            velocity = motion['qvel'].copy()
            velocity[:, 2] -= scale * (1 + index / 16)
            velocity[:, 4] -= scale / 16
            if branch == 'T' and index == 1:
                velocity[1::2, 4] -= 2 * scale[1::2]
            candidates = FRAMES[index][0]
            planes = _floors(motion['qpos'], candidates)
            sim.write(qvel=velocity, mocap_pos=planes)
            before = dict(motion, qvel=velocity, mocap_pos=planes)
            for name, value in sim.read(*before).items():
                equal(value, before[name], err_msg=name)
            entry, result = advance(sim, branch)
            for name in set(before).intersection(SOLVERS[branch].reads):
                equal(getattr(entry, name), before[name], err_msg=name)
            _contacts(source, sim, before)
            equal(entry.contact_cand, np.broadcast_to(candidates, (count, 2)))
            motion = sim.read(*MOTION)
            history = step_pgs.read_state(sim) if branch == 'P' else None
            records.append((branch, sim._model.cast(np.float32), entry, result, before, motion, history))
    return records


def test_motion(trajectory):
    for index, (branch, model, entry, result, before, motion, _) in enumerate(trajectory):
        if branch == 'T':
            expected = _tgs(model, entry)
            compare(result, expected, entry, DT)
            position, velocity = expected.qpos, expected.qvel
        else:
            expected = pgs_solve.run(model, entry)
            velocity = entry.qvel + DT * expected.qacc
            position = before['qpos'].astype(float)
            for pose, speed in zip(position, velocity.astype(float), strict=True):
                mujoco.mju_quatIntegrate(pose[3:], speed[3:], DT)
                pose[:3] += DT * speed[:3]
        equal(motion['time'], before['time'] + DT)
        _compare(motion['qpos'], position, 'qpos')
        _compare(motion['qvel'], velocity, 'qvel')
        if not index:
            xyz, quat, cvel = next(replay(branch, entry.nenv, 1)).exit
            _compare(motion['qpos'][:, 2], xyz[:, 1, 1], 'height')
            _compare(motion['qpos'][:, [3, 5]], quat[:, 1, [0, 3]] * [1, -1], 'rotation')
            _compare(motion['qvel'][:, [2, 4]], cvel[:, 1, [4, 2]] * [1, -1], 'velocity')


def test_row_boundary(trajectory):
    previous = None
    for branch, model, entry, result, before, motion, history in trajectory:
        pose, velocity, load = _planar(branch, entry, before, previous)
        _compare(motion['qpos'], pose, 'planar pose')
        _compare(motion['qvel'][:, [2, 4]], velocity, 'planar speed')
        if branch == 'P':
            for name in HISTORY:
                equal(getattr(entry, name), 0 if previous is None else previous[name])
                equal(history[name], getattr(result, name))
            expected = pgs_solve.run(model, entry)
            max(_compare(getattr(result, name), getattr(expected, name), name)
                for name in SOLVERS[branch].writes)
            equal(history['pgs_contact_valid'], entry.contact_cand >= 0)
            _compare(history['pgs_contact_impulse'][..., 0], load, 'normal impulse')
        else:
            assert not any(hasattr(entry, name) for name in HISTORY)
            expected = _tgs(model, entry)
            _compare(result.efc_force, expected.efc_force, 'row forces')
            equal(result.qvel, motion['qvel'])
            equal(result.qpos, motion['qpos'])
        if (entry.contact_cand < 0).all():
            equal(result.qfrc_constraint, 0)
            _compare(motion['qvel'], entry.qvel, 'free velocity')
        previous = history
