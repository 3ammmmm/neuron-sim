"""Follow detected plane/sphere records through compaction and pyramidal row assembly."""

from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.constraint.core.constraint_assemble import reference as reference_rows
from neuron_sim.contact.core.contact_assemble import reference as reference_contacts
from tests.constraint.core.test_efc_jac import compile_program

PAIRS = np.array([[0, 1], [0, 2]])
STAGES = ('outside', 'detected', 'first', 'both', 'second', 'released', 'exit', 'reentry')
INPUTS = ('qpos', 'qvel', 'geom_xpos', 'geom_xmat', 'xpos', 'xmat', 'xquat', 'cdof', 'subtree_com',
          'cvel', 'cdof_dot')


def _scene():
    return mujoco.MjModel.from_xml_string('''<mujoco>
      <option jacobian="dense" cone="pyramidal"><flag island="disable"/></option>
      <default><geom solref="-4096 -32" solimp="0.875 0.875 0.125"/></default>
      <worldbody>
        <geom type="plane" size="1 1 .1" contype="1" conaffinity="2" margin=".00390625" gap=".00390625"/>
        <body pos="-1 0 0"><joint type="slide" axis="0 0 1"/>
          <geom type="sphere" size=".125" mass="1" contype="2" conaffinity="1" margin=".01171875" gap=".00390625"/>
        </body>
        <body pos="1 0 0"><joint type="slide" axis="0 0 1"/>
          <geom type="sphere" size=".1875" mass="2" contype="2" conaffinity="1" margin=".00390625" gap=".01171875"/>
        </body>
      </worldbody></mujoco>''')


def _distances(mjm, nenv):
    margin = mjm.geom_margin[PAIRS].sum(axis=1)
    gap = mjm.geom_gap[PAIRS].sum(axis=1)
    levels = np.array([[2, 2], [.5, .5], [-1, .5], [-3, -2], [.5, -1], [.5, .5], [2, 2], [-2, -3]])
    lanes = np.arange(nenv)[:, None]
    frames = []
    for stage in range(len(STAGES)):
        distances = margin + gap * levels[(stage + lanes[:, 0]) % len(STAGES)] + (lanes % 16) / 8192
        if nenv == 129:
            offsets = (np.arange(-30, 31)[:, None] + np.roll([0., .5], stage % 2)) / 65536
            distances[6:67] = margin + np.roll(offsets, stage, axis=0)
            distances[67:128] = margin + gap + np.roll(offsets, -stage, axis=0)
            distances[128] = margin + gap * levels[(stage + 3) % len(STAGES)]
        frames.append(distances)
    if nenv >= 7:
        for column in np.concatenate(frames).T:
            assert np.unique(column).size >= 24
    return frames


def _frame(mjm, data, distances):
    states = []
    for env, heights in enumerate((distances + mjm.geom_size[1:, 0]).astype(data.dtype)):
        state = mujoco.MjData(mjm)
        state.qpos[:] = heights
        state.qvel[:] = np.array([-.125, .25]) * (env % 4)
        mujoco.mj_fwdPosition(mjm, state)
        mujoco.mj_comVel(mjm, state)
        mujoco.mj_referenceConstraint(mjm, state)
        states.append(state)
    fields = {name: np.array([getattr(state, name) for state in states], dtype=data.dtype)
              .reshape(getattr(data, name).shape) for name in INPUTS}
    return data.replace(**fields), states


def _execute(plan, data, backend, folder):
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble

    if backend == 'nki':
        with _testing.simulator_only():
            return plan.simulate(data)
    launches = []

    def compiled(leaf, *args):
        path = folder / str(len(launches))
        path.mkdir(parents=True)
        outputs, _, counts = compile_program(leaf, args, path)
        assert counts
        launches.append(leaf.function)
        return outputs

    with patch.object(_conv.Kernel, 'simulate_batch', compiled):
        result = plan.simulate(data)
    leaves = plan.steps if isinstance(plan, contact_assemble.Assembly) else (plan,)
    assert launches == [leaf.function for leaf in leaves] * ((data.nenv + 127) // 128)
    return result


def _kernel_fields(data, reference, segment, names):
    from tests.support import kernel_contract_checks as _testing

    got = {name: getattr(data, name) for name in names}
    want = {name: getattr(reference, name) for name in names}
    _testing.assert_kernel_fields(segment, '*', got, want)


def _contact_fields(data, reference, plan):
    decisions = {'pair_hit', 'broadphase_geom', 'contact_cand', 'ncon', 'contact_dist', 'contact_pos', 'contact_frame'}
    _kernel_fields(data, reference, plan.segment, set(plan.writes) - decisions)
    active = data.contact_cand >= 0
    for field in ('dist', 'pos', 'frame'):
        compact = getattr(data, 'contact_' + field)
        candidate = getattr(data, 'cand_' + field)
        np.testing.assert_array_equal(compact[active], candidate[active])
        np.testing.assert_array_equal(compact[~active], CONTACT_INACTIVE_DIST if field == 'dist' else 0)


def _check(mjm, model, table, states, data):
    from tests.support.mujoco_reference import metrics

    dtype = data.dtype
    records = [metrics.mjref.contacts(mjm, state) for state in states]
    replay = [metrics.replay32_source(mjm, state.geom_xpos, state.geom_xmat, record)
              for state, record in zip(states, records, strict=True)]
    got = loader.get_data(model, data)
    match = metrics.match_contacts(mjm, records, got, 'contact_assemble', table, dtype.name, dtype.type,
                                   params=True, pointwise=dtype == np.float64, replay=replay)
    rows = metrics.match_rows(mjm, [metrics.mjref.efc(mjm, state) for state in states], records, got, match,
                              'constraint_assemble', table, dtype.name, dtype.type,
                              fields=metrics.seglib.get('constraint_assemble').row_fields)
    for result in [*match.results, *rows]:
        assert result.ok, result.line()

    assert not data.flags.any() and not data.overflow_count.any()
    active = data.contact_cand >= 0
    np.testing.assert_array_equal(active, data.contact_dist < data.contact_includemargin)
    np.testing.assert_array_equal(data.ncon, active.sum(axis=1))
    np.testing.assert_array_equal(data.contact_cand, np.where(active, np.arange(2), -1))
    np.testing.assert_array_equal(data.broadphase_geom, np.where(data.pair_hit[..., None], PAIRS, -1))
    np.testing.assert_array_equal(data.contact_geom, np.broadcast_to(PAIRS, data.contact_geom.shape))
    np.testing.assert_array_equal(data.contact_dist[~active], CONTACT_INACTIVE_DIST)
    assert not (active & ~data.pair_hit).any()
    margin = mjm.geom_margin[PAIRS].sum(axis=1)
    limit = margin + mjm.geom_gap[PAIRS].sum(axis=1)
    distances = data.qpos.astype(np.float64) - mjm.geom_size[1:, 0]
    eps = 16 * np.finfo(np.float32).eps if dtype == np.float32 else 0
    detection_tie = abs(distances - limit) < eps * (abs(limit) + 1)
    activation_tie = abs(distances - margin) < eps * (abs(margin) + 1)
    ties = (detection_tie | activation_tie).sum()
    if dtype == np.float32:
        assert 100 * ties <= distances.size
    samples = []
    for env, state in enumerate(states):
        contacts = {tuple(contact.geom): index for index, contact in enumerate(state.contact)}
        assert len(contacts) == state.ncon and contacts.keys() <= set(map(tuple, PAIRS))
        for slot, pair in enumerate(PAIRS):
            index = contacts.get(tuple(pair))
            contact = state.contact[index] if index is not None else None
            assert data.pair_hit[env, slot] == (contact is not None) or detection_tie[env, slot]
            if contact is not None:
                samples.append((env, slot, contact))
                assert contact.exclude == int(contact.efc_address < 0)
            enabled = active[env, slot]
            c_enabled = contact is not None and contact.efc_address >= 0
            assert enabled == c_enabled or activation_tie[env, slot]
            fixed = slice(slot * 4, slot * 4 + 4)
            np.testing.assert_array_equal(data.efc_id[env, fixed], slot)
            np.testing.assert_array_equal(data.efc_active[env, fixed], enabled)
            if enabled and c_enabled:
                assert match.slot_to_mj[env][slot] == index
                address = contact.efc_address
                np.testing.assert_array_equal(state.efc_id[address:address + 4], index)
                np.testing.assert_array_equal(data.efc_type[env, fixed], state.efc_type[address:address + 4])
        if not activation_tie[env].any():
            assert data.efc_active[env].sum() == state.nefc
    if samples:
        for field in ('dist', 'pos', 'frame'):
            name = 'cand_' + field
            actual = np.stack([getattr(data, name)[env, slot] for env, slot, _ in samples])
            expected = np.stack([getattr(contact, field) for _, _, contact in samples]).reshape(actual.shape)
            testing.assert_fields({name: actual}, {name: expected}, 'contact_assemble', dtype=dtype)
    for name in reference_rows.BINDING.writes:
        if name != 'efc_D':
            assert not getattr(data, name)[~data.efc_active].any(), name
    assert np.isfinite(data.efc_D).all()
    inactive = data.efc_D[~data.efc_active]
    testing.assert_fields({'efc_D': inactive}, {'efc_D': np.full(inactive.shape, 1 / mujoco.mjMINVAL)},
                          'constraint_assemble', dtype=dtype)


@pytest.fixture(scope='module', params=['nki', 'trn2'])
def backend(request):
    yield request.param


@pytest.fixture(scope='module', params=[1, 7, 129])
def trace(request, backend, tmp_path_factory):
    from neuron_sim.constraint.core.constraint_assemble import kernel as constraint_assemble
    from neuron_sim.contact.core.contact_assemble import kernel as contact_assemble
    from tests.support.mujoco_reference import metrics

    table = metrics.Tolerances.load()
    folder = tmp_path_factory.mktemp('gap')
    frames = []
    for dtype in (np.float64, np.float32):
        mjm = _scene() if dtype == np.float64 else metrics.mjref.round_model_f32(_scene())
        model = loader.put_model(mjm).cast(dtype)
        np.testing.assert_array_equal(make_contact_layout(model).pair_geom, PAIRS)
        data = loader.put_data(mjm, [mujoco.MjData(mjm)] * request.param, model, dtype)
        if dtype == np.float32:
            contacts = contact_assemble.build(model)
            constraints = constraint_assemble.build(model)
        for stage, distances in enumerate(_distances(mjm, data.nenv)):
            entry, states = _frame(mjm, data, distances)
            with metrics.mjref.blocked() as blocked:
                reference = reference_contacts.run(model, entry)
                if dtype == np.float64:
                    data = reference_rows.run(model, reference)
                else:
                    path = folder / str(stage)
                    assembled = _execute(contacts, entry, backend, path / 'contacts')
                    data = _execute(constraints, assembled, backend, path / 'rows')
                    _contact_fields(assembled, reference, contacts)
                    expected = reference_rows.run(model, assembled)
                    internal = ('efc_pos_imp', 'efc_invweight', 'efc_solref', 'efc_solimp')
                    _kernel_fields(data, expected, 'constraint_contact_pyramidal', internal)
                    _kernel_fields(data, expected, constraints.segment, set(constraints.writes) - set(internal))
                    frames.append((mjm, model, table, states, data))
            assert not blocked
            if dtype == np.float64:
                _check(mjm, model, table, states, data)
    return frames


@pytest.mark.simulator
@pytest.mark.compiled
@pytest.mark.parametrize('stage', range(len(STAGES)), ids=STAGES)
def test_gap_activation(trace, stage):
    _check(*trace[stage])
    state = trace[stage][3][0]
    assert state.ncon == (0 if STAGES[stage] in ('outside', 'exit') else 2)
    assert state.nefc == (0, 0, 4, 8, 4, 0, 0, 8)[stage]
    if 2 <= stage <= 5:
        previous, current = trace[stage - 1], trace[stage]
        assert previous[3][0].ncon == current[3][0].ncon == 2
        assert previous[3][0].nefc != current[3][0].nefc
        assert previous[4].efc_active[0].sum() != current[4].efc_active[0].sum()
