"""Same-frame C reference and host-side checks for contact_assemble outputs."""

from dataclasses import dataclass

import mujoco
import numpy as np

from neuron_sim.runtime import flags, loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.types import Data, Model

from tests.support.mujoco_reference import metrics
from tests.support.mujoco_reference import mjref

SEGMENT = 'contact_assemble'


@dataclass(frozen=True)
class AssemblyReference:
    mjm: mujoco.MjModel
    model: Model
    entry: Data
    contacts: list
    replay: list | None

    @property
    def ncon(self):
        return np.array([record['active'].sum() for record in self.contacts])


def build_reference(mjm, states, dtype, *, nvalid=None):
    """Stage qpos/mocap inputs; only the first nvalid lanes are live, including for C."""
    dtype = np.dtype(dtype)
    nvalid = len(states) if nvalid is None else nvalid
    if not 0 < nvalid <= len(states) or dtype not in (np.float32, np.float64):
        raise ValueError((nvalid, len(states), dtype))
    if dtype == np.float32:
        mjm = mjref.round_model_f32(mjm)
    model = loader.put_model(mjm).cast(dtype)
    entry = loader.make_data(model, len(states), dtype)
    contacts = []
    replay = []
    for env, source in enumerate(states[:nvalid]):
        state = mujoco.MjData(mjm)
        for name in ('qpos', 'mocap_pos', 'mocap_quat'):
            getattr(state, name)[:] = getattr(source, name).astype(dtype)
        mujoco.mj_kinematics(mjm, state)
        entry.geom_xpos[env] = state.geom_xpos
        entry.geom_xmat[env] = state.geom_xmat.reshape(-1, 3, 3)
        state.geom_xpos[:] = entry.geom_xpos[env]
        state.geom_xmat[:] = entry.geom_xmat[env].reshape(-1, 9)
        mujoco.mj_collision(mjm, state)
        record = mjref.contacts(mjm, state)
        contacts.append(record)
        if dtype == np.float32:
            replay.append(metrics.replay32_source(mjm, state.geom_xpos.copy(), state.geom_xmat.copy(), record))
    entry.geom_xpos[nvalid:] = entry.geom_xpos[0]
    entry.geom_xmat[nvalid:] = entry.geom_xmat[0]
    return AssemblyReference(mjm, model, entry, contacts, replay or None)


def _check_records(ref, got, table):
    dtype = ref.entry.dtype
    match = metrics.match_contacts(ref.mjm, ref.contacts, got, SEGMENT, table, dtype.name, dtype,
                                   pointwise=dtype == np.float64, replay=ref.replay)
    errors = [result.line() for result in match.results if not result.ok]
    assert match.results and not errors, errors
    return match


def check_assembly(ref, output, *, model_name='*'):
    """Validate host Data or downloaded fields. Return the public ContactMatch for diagnostics."""
    layout = make_contact_layout(ref.model)
    params = make_contact_params(ref.model)
    table = metrics.Tolerances.load().for_model(model_name)
    nvalid = len(ref.contacts)

    def field(name):
        values = output[name] if isinstance(output, dict) else getattr(output, name)
        expected = getattr(ref.entry, name)
        assert values.shape == expected.shape and values.dtype == expected.dtype, name
        return values[:nvalid]

    got = {'contact_' + name: field('contact_' + name) for name in
           ('geom', 'dist', 'pos', 'frame', 'includemargin', 'dim')}
    source = field('contact_cand')
    active = source >= 0
    assert np.all((source >= -1) & (source < layout.ncand)), 'contact_cand range'
    np.testing.assert_array_equal(field('ncon'), active.sum(axis=1), err_msg='ncon')
    np.testing.assert_array_equal(active, got['contact_dist'] < got['contact_includemargin'], err_msg='active')
    envs = np.nonzero(active)[0]
    indices = source[active]
    for name in ('geom', 'dim', 'includemargin'):
        expected = getattr(params, name)[indices].astype(got['contact_' + name].dtype)
        np.testing.assert_array_equal(got['contact_' + name][active], expected, err_msg=name)
    for name in ('dist', 'pos', 'frame'):
        values = got['contact_' + name][active]
        assert np.isfinite(values).all(), name
        np.testing.assert_array_equal(values, field('cand_' + name)[envs, indices], err_msg=name)

    frames = got['contact_frame'][active].astype(np.float64)
    floor, tol = table.lookup(SEGMENT, 'contact_frame', ref.entry.dtype.name)
    gram = frames @ frames.transpose(0, 2, 1)
    check = metrics.check_pairs('contact_frame', gram, np.broadcast_to(np.eye(3), gram.shape),
                                envs, floor, tol, nvalid)
    assert check.ok and np.all(np.linalg.det(frames) > 0), 'invalid contact_frame'

    owner = np.empty(layout.ncand, dtype=int)
    for entries in layout.candidates.values():
        for pair, start, width in entries:
            owner[start:start + width] = pair
    dist = field('cand_dist')
    margin = params.includemargin.astype(ref.entry.dtype)
    valid = field('pair_hit')[:, owner] & (dist < margin)
    for env in range(nvalid):
        kept = source[env, active[env]]
        assert len(np.unique(kept)) == len(kept) and valid[env, kept].all(), 'invalid candidate selection'
        records = np.column_stack((got['contact_geom'][env, active[env]], got['contact_pos'][env, active[env]],
                                   got['contact_dist'][env, active[env]]))
        assert len(np.unique(records, axis=0)) == len(kept), 'duplicate contact'
        for dim in np.unique(params.dim):
            capacity = np.count_nonzero(layout.contact_dim == dim)
            depths = dist[env, valid[env] & (params.dim == dim)]
            selected = kept[params.dim[kept] == dim]
            np.testing.assert_array_equal(np.sort(dist[env, selected]), np.sort(depths)[:capacity],
                                          err_msg=f'env {env} condim {dim}: compaction')

    dropped = valid.sum(axis=1) - field('ncon')
    np.testing.assert_array_equal(field('overflow_count')[:, flags.counter_index('contact_overflow')], dropped)
    np.testing.assert_array_equal(field('flags') & (1 << flags.bit('CONTACT_OVERFLOW')) != 0, dropped > 0)
    match = _check_records(ref, got, table)
    raw = dict(geom=np.broadcast_to(params.geom, (*dist.shape, 2)), dist=np.where(valid, dist, margin),
               pos=field('cand_pos'), frame=field('cand_frame'), includemargin=np.broadcast_to(margin, dist.shape),
               dim=np.broadcast_to(params.dim, dist.shape))
    if layout.ncand > layout.ncon_max:
        match_raw = _check_records(ref, {'contact_' + key: value for key, value in raw.items()}, table)
    else:
        match_raw = match
    for env, record in enumerate(ref.contacts):
        candidates = {key: value[env] for key, value in raw.items()}
        for row, pair in match_raw.replay:
            if row == env:
                alt = ref.replay[env](*pair)
                keep = np.any(record['geom'] != pair, axis=1)
                record = {key: np.concatenate((record[key][keep], alt[key]))
                          for key in ('geom', 'dist', 'pos', 'includemargin')}
        counts, problems = metrics.boundary_counts(ref.mjm, record, candidates, ref.entry.dtype.name)
        assert not problems, (env, problems)
        if ref.entry.dtype == np.float64:
            assert not counts['excused'], (env, counts)
    return match
