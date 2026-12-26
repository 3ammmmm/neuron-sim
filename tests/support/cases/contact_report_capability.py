"""Resident contact reports and independent replay of the pre-integration frame."""

import mujoco
import numpy as np

from neuron_sim.runtime import layout_constraint, loader
from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.runtime.layout_contact import slot_of_contact
from neuron_sim.runtime.step_extension import StepExtension
from neuron_sim.sensors.contact.contact_report.static import BINDING, ContactReport, outputs, query
from tests.support.frame_scoring import CONTACT, SOLVE
from tests.support.extension_case_runner import require
from tests.support.score_merge import MATCH, SOLVER, SpecialtyResult
from tests.support.segment_chip_measure import harness_path, metrics, mjref, segments

XML = '''<mujoco><option solver="CG" iterations="2" gravity="0 0 0" timestep=".00390625">
<flag island="disable"/></option>
<default><geom condim="1" conaffinity="0" solimp=".5 .5 .01" solref="-1024 -32"/></default>
<worldbody><geom type="plane" conaffinity="1" size="1 1 .1"/>
<body pos="-.5 0 0"><joint type="slide"/><geom size=".125" mass="1"/></body>
<body pos=".5 0 0"><joint type="slide"/><geom size=".125" mass="1"/></body>
</worldbody></mujoco>'''
ENTRY = ('qpos', 'qvel', 'qacc_warmstart', 'time')
FIELDS = (*CONTACT, *SOLVE, 'efc_active', *BINDING.writes)


def inputs(seed, dtype=np.float32):
    position = np.array([[4, 6], [-2, 3], [-12, -6], [-4, -4], [8, -2], [6, 7], [-6, -14], [-1, -8]], dtype)
    velocity = np.array([[-2, -1], [2, -2], [-1, -2], [-1, -1], [-1, 2], [1, 2], [-2, -1], [2, -1]], dtype)
    order = np.random.default_rng(seed).permutation(len(position))
    return dict(qpos=.125 + position[order] / 1024, qvel=velocity[order] / 4)


def replay(entry):
    source = mujoco.MjModel.from_xml_string(XML)
    states = []
    for env in range(len(entry['qpos'])):
        state = mujoco.MjData(source)
        for name in ENTRY:
            setattr(state, name, entry[name][env])
        mujoco.mj_forward(source, state)
        states.append(state)
    return source, states


def records(source, model, states, dtype):
    result = []
    for state in states:
        frame = {}
        slots = slot_of_contact(source, state, model)
        require(len(set(slots)) == state.ncon and -1 not in slots, 'invalid C slot mapping')
        for index, slot in enumerate(slots):
            contact = state.contact[index]
            if contact.dist >= contact.includemargin:
                continue
            local = np.empty(6)
            mujoco.mj_contactForce(source, state, index, local)
            basis = contact.frame.reshape(3, 3)
            terms = basis * local[:3, None]
            frame[slot] = (contact.geom.copy(), contact.pos.astype(dtype), basis[0].astype(dtype), terms.sum(0),
                           abs(terms).sum(0), dtype(contact.dist))
        result.append(frame)
    return result


def reference(entry):
    source, states = replay(entry)
    model = loader.put_model(source)
    ids, limit = query(model, None, None)
    specs = outputs(limit, ids, np.float32)
    expected = {name: np.zeros((len(states), *tail), dtype) for name, (tail, dtype) in specs.items()}
    report = ContactReport(**expected)
    report.geom.fill(-1)
    report.slot.fill(-1)
    terms = np.zeros((limit, *report.net_force.shape))
    for env, frame in enumerate(records(source, model, states, np.float32)):
        report.count[env] = report.total_count[env] = len(frame)
        for rank, slot in enumerate(sorted(frame)):
            pair, point, normal, force, _, _ = frame[slot]
            report.slot[env, rank] = slot
            report.geom[env, rank] = pair
            report.pos[env, rank] = point
            report.normal[env, rank] = normal
            report.force[env, rank] = force
            terms[rank, env, pair] = (-force, force)
    report.net_force[:] = terms.sum(0)
    expected['efc_active'] = loader.put_data(source, states, model, np.float32).efc_active
    rules = {name: dict(kind='float' if value.dtype.kind == 'f' else 'exact') for name, value in expected.items()}
    rules['net_force'] = dict(kind='sum', terms=terms, rounds=1)
    return expected, rules


def match(source, states, actual, dtype):
    contacts = [mjref.contacts(source, state) for state in states]
    replay32 = [metrics.replay32_source(source, state.geom_xpos, state.geom_xmat, contact)
                for state, contact in zip(states, contacts, strict=True)]
    with harness_path():
        return metrics.match_contacts(source, contacts, actual, 'contact_assemble', metrics.Tolerances.load(),
                                      np.dtype(dtype).name, dtype, params=True, pointwise=dtype == np.float64,
                                      replay=replay32 if dtype == np.float32 else None)


def score(*, level, frame, entry, actual):
    source, states = replay(entry)
    model = loader.put_model(source)
    layout = layout_constraint.make_constraint_layout(model)
    matched = match(source, states, actual, np.float32)
    yield SpecialtyResult(level, frame, MATCH, matched)
    with harness_path():
        table = metrics.Tolerances.load()
        for env, state in enumerate(states):
            slots = slot_of_contact(source, state, model)
            active = slots[state.contact.efc_address >= 0]
            for rank, slot in enumerate(sorted(active)):
                require(matched.slot_to_mj[env][slot] == list(slots).index(slot), 'contact mapping')
                row = layout.contact_efc_address[slot]
                require(actual['efc_active'][env, row] and actual['slot'][env, rank] == slot, 'wrong solved slot')
                force = actual['efc_force'][env, row] * actual['contact_frame'][env, slot, 0]
                np.testing.assert_array_equal(actual['force'][env, rank], force)
            rows = layout_constraint._destinations(source, state, model, layout)
            mjref.scrub(state, segments.get('solve_cg').scrub)
            checks = metrics.check_solve(source, state, 'solve_cg@validation', table, qacc=actual['qacc'][env],
                                         qfrc_constraint=actual['qfrc_constraint'][env],
                                         efc_force=actual['efc_force'][env, rows])
            yield SpecialtyResult(level, frame, SOLVER, checks, env)


def cases(capability, seed):
    require(capability == BINDING.segment, 'expected contact_report')
    model = loader.put_model(mujoco.MjModel.from_xml_string(XML))
    ids, limit = query(model, None, None)
    state = tuple(FieldSpec(name, tail, 'int' if dtype.kind == 'i' else 'real', 'advance', name)
                  for name, (tail, dtype) in outputs(limit, ids, np.float32).items())
    batch = inputs(seed)
    yield dict(name='two_sliders', capability=capability, source=XML, nenv=len(batch['qpos']), inputs=batch,
               read_inputs=ENTRY, frames=[{} for _ in range(5)], segments=[BINDING.segment], models={},
               extensions=(StepExtension(BINDING, 'advance', state),), outputs=FIELDS, reference=reference,
               specialty={MATCH: CONTACT, SOLVER: SOLVE}, score=score)
