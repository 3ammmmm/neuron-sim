"""Trace material ownership through compact contact and solver rows."""

import mujoco
import numpy as np

from neuron_sim.runtime import launcher, loader
from tests.support import fixtures as testing
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.contact.core.contact_force import contact_force
from tests.support.cases.cone_step_reference import TABLE, _source, metrics, mjref
from tests.support.cases.material_step_reference import ROWS, STATE


def joint_case(dtype, cone, swapped=False, capped=False):
    materials = ['priority="2" friction=".0625 .01 .002" solref=".016 .35" solimp=".75 .9 .01 .5 2"',
                 'priority="2" friction=".25 .02 .003" solref=".022 .55" solimp=".85 .95 .02 .4 3"']
    if swapped:
        materials.reverse()
    cap = pair = ''
    if capped:
        cap = '<custom><numeric name="max_contact_points" data="1"/></custom>'
    else:
        materials.extend(['friction=".375 .005 .001" solref=".018 .45"', 'priority="3"'])
        pair = '''<contact><pair geom1="floor" geom2="ball3" condim="3" friction=".125 .1875 .01 .003 .002"
                   solref=".019 .4" solreffriction=".025 .8" solimp=".8 .9 .015 .5 2"/></contact>'''
    bodies = ''.join(f'''<body pos="{index} 0 0">
        <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
        <geom name="ball{index}" size=".125" mass="1" contype="0" conaffinity="1" {material}/>
        </body>''' for index, material in enumerate(materials))
    model = mujoco.MjModel.from_xml_string(f'''<mujoco>{cap}
        <option timestep=".0078125" gravity="0 0 0" solver="Newton" cone="{cone}" jacobian="dense">
          <flag island="disable"/>
        </option><worldbody>
        <geom name="floor" type="plane" size="5 5 .1" friction=".03125 .03 .001" solref=".024 .7"/>
        {bodies}</worldbody>{pair}</mujoco>''')
    if dtype == np.float32:
        model = mjref.round_model_f32(model)
    engine = loader.put_model(model).cast(dtype)
    data = loader.make_data(engine, 1, dtype)
    data.qpos[0, 2::3] = .123046875
    data.qvel.reshape(-1, 3)[:] = (.75, -.375, -.375)
    return model, engine, data


def advance(engine, entry):
    with mjref.blocked() as blocked:
        data = launcher.run_plan(engine, entry, device='reference')
    assert not blocked
    return data


def _material(model, pair):
    for index, geoms in enumerate(zip(model.pair_geom1, model.pair_geom2, strict=True)):
        if set(geoms) == set(pair):
            return {field: getattr(model, 'pair_' + field)[index]
                    for field in ('friction', 'solref', 'solreffriction', 'solimp')}
    priority = model.geom_priority[list(pair)]
    owners = np.asarray(pair)[priority == priority.max()]
    assert model.opt.fricmix == model.opt.solmix == 0
    return dict(friction=model.geom_friction[owners].max(axis=0)[[0, 0, 1, 2, 2]],
                solref=model.geom_solref[owners].mean(axis=0), solimp=model.geom_solimp[owners].mean(axis=0),
                solreffriction=np.zeros(2))


def check_joint(model, engine, entry, data):
    source, mapping = _source(model, entry, data)
    layout = make_constraint_layout(engine)
    candidates = make_contact_layout(engine).pair_geom
    active = data.efc_active[0]
    ordered = np.full(source.nefc, -1, dtype=int)
    local = contact_force(engine, data)[0]
    assert not local[data.contact_cand[0] < 0].any() and not data.efc_force[0, ~active].any()
    ledger = {}
    for slot, index in mapping.items():
        contact = source.contact[index]
        pair = tuple(contact.geom)
        assert pair not in ledger and contact.efc_address >= 0
        np.testing.assert_array_equal(candidates[data.contact_cand[0, slot]], pair)
        material = _material(model, pair)
        for field, value in material.items():
            np.testing.assert_array_equal(getattr(data, 'contact_' + field)[0, slot], value.astype(data.dtype),
                                          err_msg=f'{pair} {field}')
        pyramid = model.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
        width = 2 * (contact.dim - 1) if pyramid else contact.dim
        compact = contact.efc_address + np.arange(width)
        rows = np.flatnonzero(active & (layout.efc_id == slot))
        np.testing.assert_array_equal(rows, layout.contact_efc_address[slot] + np.arange(width))
        np.testing.assert_array_equal(source.efc_id[compact], index)
        np.testing.assert_array_equal(layout.efc_type[rows], source.efc_type[compact])
        ordered[compact] = rows
        refs = np.tile(material['solref'], (width, 1))
        if not pyramid and material['solreffriction'].any():
            refs[1:] = material['solreffriction']
        np.testing.assert_array_equal(data.efc_solref[0, rows], refs.astype(data.dtype), err_msg='row solref')
        impedance = np.tile(material['solimp'], (width, 1)).astype(data.dtype)
        np.testing.assert_array_equal(data.efc_solimp[0, rows], impedance, err_msg='row solimp')
        dof = model.body_dofadr[model.geom_bodyid[pair[1]]]
        world = contact.frame.reshape(3, 3).T @ local[slot, :3]
        ledger[pair] = (world, entry.qvel[0, dof:dof + 3], data.qvel[0, dof:dof + 3])
    np.testing.assert_array_equal(np.sort(ordered), np.flatnonzero(active))
    expected = mjref.efc(model, source)
    testing.assert_fields({'efc_' + field: getattr(data, 'efc_' + field)[0, ordered] for field in ROWS},
                          {'efc_' + field: expected[field] for field in ROWS}, 'constraint_assemble', dtype=data.dtype)
    forces = data.efc_force[0, ordered]
    reports = metrics.check_solve(model, source, 'solve_newton@validation', TABLE, data.dtype.name,
                                  qacc=data.qacc[0], efc_force=forces, qfrc_constraint=data.qfrc_constraint[0])
    assert len(reports) == 3
    slots = sorted(mapping, key=mapping.get)
    reports.append(metrics.check_contact_force(model, source, local[slots], data.dtype.name, efc_force=forces))
    for report in reports:
        assert report.ok, report.line()
    mujoco.mj_fwdConstraint(model, source)
    mujoco.mj_Euler(model, source)
    testing.assert_fields({field: getattr(data, field)[0] for field in STATE},
                          {field: getattr(source, field) for field in STATE}, 'integrate_euler', dtype=data.dtype)
    return ledger, max(report.err / report.tol for report in reports)
