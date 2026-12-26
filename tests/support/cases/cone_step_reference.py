"""Continuous sliding steps and a same-input C force ledger."""

import mujoco
import numpy as np

from neuron_sim.runtime import flags, launcher, loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.contact.core.contact_assemble.static import BINDING
from neuron_sim.contact.core.contact_params import make_contact_params
from neuron_sim.contact.core.contact_force import contact_force

from tests.support.mujoco_reference import metrics
from tests.support.mujoco_reference import mjref
TABLE = metrics.Tolerances.load()


def cone_trace(dtype, dim=3, capped=False, offset=1e-10):
    bodies = ''.join(f'''<body pos="{index} 0 0">
        <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/>
        <joint type="slide" axis="0 0 1"/>
        <geom size=".125" mass="{mass}" contype="0" conaffinity="1"/>
        </body>''' for index, mass in enumerate((1, 2)))
    cap = '<custom><numeric name="max_contact_points" data="1"/></custom>' if capped else ''
    model = mujoco.MjModel.from_xml_string(f'''<mujoco>{cap}
      <option timestep=".00390625" gravity="0 0 -32" solver="Newton" cone="elliptic" jacobian="dense">
        <flag island="disable"/>
      </option>
      <default><geom condim="{dim}" friction=".0625 .005 .0001"/></default>
      <worldbody><geom type="plane" size="4 4 .1"/>{bodies}</worldbody></mujoco>''')
    if dtype == np.float32:
        model = mjref.round_model_f32(model)
    engine = loader.put_model(model).cast(dtype)
    data = loader.make_data(engine, 1, dtype)
    data.qpos[0, 2::3] = .123046875, .123046875 - offset if capped else .1220703125
    data.qvel[0] = .75, -.375, 0, -.5, .25, 0
    for step in range(1 if capped else 14):
        applied = np.zeros_like(data.qvel)
        if step in (1, 3):
            applied[0, :2] = np.array([-384, 192]) * (1 if step == 1 else -1)
        for body, start in enumerate((5, 6)):
            if start <= step < start + 5:
                applied[0, 3 * body + 2] = (body + 1) * (256 if step == start else -128)
        entry = data.replace(qfrc_applied=applied)
        with mjref.blocked() as blocked:
            data = launcher.run_plan(engine, entry, device='reference')
        assert not blocked
        yield model, engine, entry, data


def _source(model, entry, data):
    source = mujoco.MjData(model)
    for name in ('qpos', 'qvel', 'qacc_warmstart', 'qfrc_applied', 'time'):
        setattr(source, name, getattr(entry, name)[0])
    mujoco.mj_fwdPosition(model, source)
    if data.dtype == np.float32:
        source.geom_xpos[:] = source.geom_xpos.astype(np.float32)
        source.geom_xmat[:] = source.geom_xmat.astype(np.float32)
        mujoco.mj_collision(model, source)
    records = mjref.contacts(model, source)
    replay = metrics.replay32_source(model, source.geom_xpos, source.geom_xmat, records)
    fields = {name: getattr(data, name) for name in BINDING.writes}
    match = metrics.match_contacts(model, [records], fields, 'contact_assemble', TABLE, data.dtype.name,
                                    data.dtype, params=True, pointwise=data.dtype == np.float64, replay=[replay])
    for report in match.results:
        assert report.ok, report.line()
    mapping = match.slot_to_mj[0]
    slots = np.flatnonzero(data.contact_cand[0] >= 0)
    assert set(mapping) == set(slots) and len(slots) == data.ncon[0]
    assert len(set(mapping.values())) == len(slots) == source.ncon - match.dropped
    if match.dropped:
        assert source.ncon == 2 and len(slots) == 1
        assert data.overflow_count[0, flags.counter_index('contact_overflow')] == 1
        assert data.flags[0] == 1 << flags.bit('CONTACT_OVERFLOW')
        kept = mapping[slots[0]]
        depths = source.contact.dist
        assert depths[kept] == depths.min(), 'not deepest'
        if data.dtype == np.float64:
            assert kept == depths.argmin(), 'C tie order'
        dropped = source.contact[1 - kept]
        dropped.exclude = 1
        dropped.efc_address = -1
    else:
        assert not data.flags.any() and not data.overflow_count.any()
    mujoco.mj_makeConstraint(model, source)
    mujoco.mj_projectConstraint(model, source)
    mujoco.mj_fwdVelocity(model, source)
    mujoco.mj_fwdActuation(model, source)
    mujoco.mj_fwdAcceleration(model, source)
    if data.dtype == np.float32:
        mjref.round_data_f32(source)
    return source, mapping


def check_cone_step(model, engine, entry, data):
    source, mapping = _source(model, entry, data)
    layout = make_constraint_layout(engine)
    active = data.efc_active[0]
    assert not data.efc_force[0, ~active].any(), 'released row force'
    ordered = np.full(source.nefc, -1, dtype=int)
    local = contact_force(engine, data)[0]
    assert not local[data.contact_cand[0] < 0].any()
    generalized = np.zeros(model.nv)
    ledger = {}
    candidates = make_contact_params(engine).geom
    for slot, index in mapping.items():
        contact = source.contact[index]
        np.testing.assert_array_equal(candidates[data.contact_cand[0, slot]], contact.geom)
        assert contact.efc_address >= 0 and contact.dim == data.contact_dim[0, slot]
        compact = contact.efc_address + np.arange(contact.dim)
        rows = np.flatnonzero(active & (layout.efc_id == slot))
        np.testing.assert_array_equal(rows, layout.contact_efc_address[slot] + np.arange(contact.dim))
        np.testing.assert_array_equal(layout.efc_type[rows], source.efc_type[compact])
        np.testing.assert_array_equal(source.efc_id[compact], index)
        ordered[compact] = rows
        frame = data.contact_frame[0, slot].reshape(3, 3)
        force = data.efc_force[0, rows]
        normal = frame[0] * force[0]
        tangent = frame[1:contact.dim].T @ force[1:]
        jac = np.empty((2, 3, model.nv))
        for body, matrix in zip(model.geom_bodyid[contact.geom], jac, strict=True):
            mujoco.mj_jac(model, source, matrix, None, contact.pos, body)
        relative = jac[1] - jac[0]
        generalized += relative.T @ (normal + tangent)
        ledger[tuple(contact.geom)] = (relative @ source.qvel, normal, tangent)
    np.testing.assert_array_equal(np.sort(ordered), np.flatnonzero(active))
    np.testing.assert_array_equal(data.qfrc_constraint[0], generalized, err_msg='world force')
    testing.assert_fields({'efc_J': data.efc_J[0, ordered]},
                          {'efc_J': source.efc_J.reshape(source.nefc, model.nv)},
                          'constraint_assemble', dtype=data.dtype)
    forces = data.efc_force[0, ordered]
    slots = sorted(mapping, key=mapping.get)
    report = metrics.check_contact_force(model, source, local[slots], data.dtype.name, efc_force=forces)
    assert report.ok, report.line()
    reports = metrics.check_solve(model, source, 'solve_newton@validation', TABLE, data.dtype.name,
                                  qacc=data.qacc[0], efc_force=forces, qfrc_constraint=data.qfrc_constraint[0])
    assert len(reports) == 3
    for report in reports:
        assert report.ok, report.line()
    source.qacc[:] = data.qacc[0]
    mujoco.mj_Euler(model, source)
    fields = ('qpos', 'qvel', 'qacc_warmstart', 'time')
    testing.assert_fields({name: getattr(data, name)[0] for name in fields},
                          {name: getattr(source, name) for name in fields}, 'integrate_euler', dtype=data.dtype)
    return ledger, max(report.err / report.tol for report in reports)
