from dataclasses import FrozenInstanceError

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout, layout_constraint, loader
from tests.support import fixtures as testing
from neuron_sim.solver.core.solver_row_groups import make_solver_row_groups
from neuron_sim.constraint.core.constraint_assemble.static import BINDING as ASSEMBLY
from neuron_sim.solver.newton.solve_newton.static import BINDING as NEWTON
from neuron_sim.types import ConstraintType as CT


def mixed(cone='elliptic', cap=-1, disabled=None):
    dims = (6, 1, 4, 3, 6, 3)
    spheres = ''.join(f'<geom name="s{slot}" pos="{slot} 0 0" size=".1"/>' for slot in range(len(dims)))
    pairs = ''.join(f'<pair geom1="floor" geom2="s{slot}" condim="{dim}"/>' for slot, dim in enumerate(dims))
    flag = f'<flag {disabled}="disable"/>' if disabled else ''
    return mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option cone="{cone}">{flag}</option>
      <custom><numeric name="max_contact_points" data="{cap}"/></custom>
      <default><geom contype="0" conaffinity="0"/></default>
      <worldbody>
        <geom name="floor" type="plane" size="10 10 .1"/>
        <body name="slider" pos="0 0 .05">
          <joint name="slide" type="slide" range="-1 1" frictionloss=".1"/>{spheres}
        </body>
        <body name="rotor"><joint type="ball" range="0 45"/><geom size=".1"/></body>
      </worldbody>
      <contact>{pairs}</contact>
      <tendon><fixed name="cable" range="-.5 .5" frictionloss=".2"><joint joint="slide" coef="1"/></fixed></tendon>
      <equality>
        <tendon tendon1="cable"/><joint joint1="slide" active="false"/>
        <weld body1="rotor"/><connect body1="slider" anchor="0 0 0"/>
      </equality>
    </mujoco>''')


def expected_rows(cone, cap, disabled):
    specs = [
        ('equality_connect', CT.EQUALITY, 3, 3), ('equality_weld', CT.EQUALITY, 2, 6),
        ('equality_joint', CT.EQUALITY, 1, 1), ('equality_tendon', CT.EQUALITY, 0, 1),
        ('friction_dof', CT.FRICTION_DOF, 0, 1), ('friction_tendon', CT.FRICTION_TENDON, 0, 1),
        ('limit_joint', CT.LIMIT_JOINT, 0, 2), ('limit_joint', CT.LIMIT_JOINT, 1, 1),
        ('limit_tendon', CT.LIMIT_TENDON, 0, 2),
    ]
    if disabled == 'constraint':
        return
    for name, kind, obj, width in specs:
        if disabled != ('frictionloss' if name.startswith('friction') else name.split('_')[0]):
            for offset in range(width):
                yield name, kind, obj, None, width, offset
    if disabled == 'contact' or cap == 0:
        return
    dims = (1, 3, 4, 6) if cap == 1 else (1, 3, 3, 4, 6, 6)
    for slot, dim in enumerate(dims):
        if dim == 1:
            kind, width = CT.CONTACT_FRICTIONLESS, 1
        elif cone == 'pyramidal':
            kind, width = CT.CONTACT_PYRAMIDAL, {3: 4, 4: 6, 6: 10}[dim]
        else:
            kind, width = CT.CONTACT_ELLIPTIC, dim
        for offset in range(width):
            yield kind.name.lower(), kind, slot, dim, width, offset


@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
@pytest.mark.parametrize('cap,disabled', [(-1, None), (0, None), (1, None), (2, None), (1, 'equality'),
                                          (1, 'frictionloss'), (1, 'limit'), (1, 'contact'), (1, 'constraint')])
def test_mixed_rows(cone, cap, disabled):
    model = loader.put_model(mixed(cone, cap, disabled)).cast(np.float32)
    plan = make_solver_row_groups(model)
    expected = list(expected_rows(cone, cap, disabled))
    assert plan.nefc_max == len(expected) == layout.field_shapes(layout.table(model)['efc_active'], model)[0][0]
    actual = []
    for group in plan.groups:
        assert group.start == len(actual)
        assert group.rows() == slice(group.start, group.stop)
        for offset in range(group.width):
            assert group.rows(offset, 1) == slice(len(actual), len(actual) + 1)
            actual.append((group.family, group.efc_type, group.efc_id, group.contact_dim, group.width, offset))
        assert group.stop == len(actual)
    assert actual == expected


@pytest.mark.parametrize('name', ['constraints', 'humanoid', 'pendula', 'quadratic_frictionloss',
                                  'boxstack/boxstack.xml', 'boxstack/boxstack_elliptic.xml'])
def test_formal_layout(name):
    model = loader.put_model(testing.model(name))
    ref = layout_constraint.make_constraint_layout(model)
    plan = make_solver_row_groups(model)
    assert plan.nefc_max == ref.nefc_max
    assert [(row, group.efc_type, group.efc_id) for group in plan.groups for row in range(group.start, group.stop)] == [
        (row, ref.efc_type[row], ref.efc_id[row]) for row in range(ref.nefc_max)]
    assert len(plan.groups) == len(ref.starts)
    for group in plan.groups:
        assert group.start == ref.starts[group.efc_type, group.efc_id]
        if group.contact_dim is not None:
            assert group.start == ref.contact_efc_address[group.efc_id]


@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
def test_parameter_sources_and_ports(cone):
    model = loader.put_model(mixed(cone))
    sources = {
        CT.EQUALITY: ('eq_solref', 'eq_solimp'), CT.LIMIT_JOINT: ('jnt_solref', 'jnt_solimp'),
        CT.LIMIT_TENDON: ('tendon_solref_lim', 'tendon_solimp_lim'),
        CT.FRICTION_DOF: ('dof_solref', 'dof_solimp'), CT.FRICTION_TENDON: ('tendon_solref_fri', 'tendon_solimp_fri'),
    }
    for group in make_solver_row_groups(model).groups:
        kind, params = group.efc_type, group.parameters
        assert (params.solref, params.solimp) == sources.get(kind, ('contact_solref', 'contact_solimp'))
        assert params.frictionloss == {CT.FRICTION_DOF: 'dof_frictionloss',
                                       CT.FRICTION_TENDON: 'tendon_frictionloss'}.get(kind)
        assert params.friction == ('contact_friction' if (group.contact_dim or 0) > 1 else None)
        assert params.solreffriction == ('contact_solreffriction' if kind == CT.CONTACT_ELLIPTIC else None)
        for field in filter(None, vars(params).values()):
            if field.startswith('contact_'):
                assert field in ASSEMBLY.reads
            else:
                assert group.efc_id < len(getattr(model, field))
        assert group.efc_active == 'efc_active'
        fields = {'efc_J', 'efc_D', 'efc_aref', 'efc_active'}
        if params.frictionloss:
            fields.add('efc_frictionloss')
        assert fields <= set(ASSEMBLY.writes)
        if kind == CT.CONTACT_ELLIPTIC:
            fields.add('contact_friction')
        assert set(group.solver_fields) == fields <= set(NEWTON.reads)


@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
def test_read_bounds(cone):
    plan = make_solver_row_groups(loader.put_model(mixed(cone)))
    for group in plan.groups:
        assert group.rows(group.width - 1) == slice(group.stop - 1, group.stop)
        for offset, count in [(-1, 1), (0, 0), (1, -1), (group.width, 1), (group.width - 1, 2), (0, group.width + 1)]:
            with pytest.raises(IndexError):
                group.rows(offset, count)


def test_runtime_activity_does_not_change_spans():
    mjm = mixed()
    model = loader.put_model(mjm)
    plan = make_solver_row_groups(model)
    sources = []
    for height in (0, .6, 1.1):
        source = mujoco.MjData(mjm)
        source.qpos[0] = height
        mujoco.mj_forward(mjm, source)
        sources.append(source)
    data = loader.put_data(mjm, sources, model, np.float32)
    assert data.efc_active.shape == (3, plan.nefc_max)
    for group in plan.groups:
        active = getattr(data, group.efc_active)[:, group.rows()]
        if group.contact_dim is not None:
            assert active[0].all() and not active[1:].any()
        if group.family == 'equality_joint':
            assert not active.any()
        if group.family == 'limit_joint' and group.efc_id == 0:
            np.testing.assert_array_equal(active, [[False, False], [False, False], [False, True]])
    assert make_solver_row_groups(model) is plan
    with pytest.raises(FrozenInstanceError):
        plan.groups[-1].stop = 0


def test_empty_model():
    plan = make_solver_row_groups(loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>')))
    assert plan.nefc_max == 0 and plan.groups == ()
