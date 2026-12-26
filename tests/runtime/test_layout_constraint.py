from dataclasses import FrozenInstanceError

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import flags, layout, layout_constraint, layout_contact, loader
from tests.support import fixtures as testing


@pytest.fixture
def reference():
    from tests.support.mujoco_reference import mjref

    return mjref


def exchange(mjm, sources, model, dtype=np.float64):
    data = loader.put_data(mjm, sources, model, dtype)
    return loader.get_data(model, data)


def assert_rows(reference, mjm, source, model, output, *, overflow=False):
    ref = reference.efc(mjm, source)
    slots = layout_contact.slot_of_contact(mjm, source, model)
    active_contacts = np.flatnonzero(source.contact.efc_address >= 0)
    kept_slots = slots[active_contacts]
    if not overflow:
        assert np.all(kept_slots >= 0)
    assert len(set(kept_slots[kept_slots >= 0])) == np.count_nonzero(kept_slots >= 0)
    contact = ref['type'] >= int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
    ids = ref['id'].copy()
    ids[contact] = slots[ids[contact]]
    expected = np.flatnonzero(ids >= 0)
    expected = expected[np.lexsort((ids[expected], ref['type'][expected]))]
    active = output['efc_active'][0]
    actual = np.flatnonzero(active)
    actual = actual[np.lexsort((output['efc_id'][0, actual], output['efc_type'][0, actual]))]
    np.testing.assert_array_equal(output['efc_type'][0, actual], ref['type'][expected])
    np.testing.assert_array_equal(output['efc_id'][0, actual], ids[expected])
    for field in reference.EFC_FIELDS:
        values = output['efc_' + field][0]
        np.testing.assert_array_equal(values[actual], ref[field][expected], err_msg=field)
        np.testing.assert_array_equal(values[~active], 0, err_msg=field)
    np.testing.assert_array_equal(output['solver_niter'], [source.solver_niter[0]])
    return slots, active_contacts


@pytest.mark.parametrize('name', ['constraints', 'humanoid', 'boxstack', 'boxstack_elliptic',
                                  'quadratic_frictionloss', 'pendula'])
def test_active_rows_200_steps(name, reference):
    mjm = testing.model(f'boxstack/{name}.xml' if name.startswith('boxstack') else name)
    model = loader.put_model(mjm)
    source = mujoco.MjData(mjm)
    for step in range(1, 201):
        mujoco.mj_step(mjm, source)
        mujoco.mj_forward(mjm, source)
        output = exchange(mjm, [source], model)
        slots, active = assert_rows(reference, mjm, source, model, output)
        if step == 13 and name.startswith('boxstack'):
            pair = active[np.all(source.contact.geom[active] == (1, 2), axis=1)]
            assert len(pair) == 5
            width = 4 if name == 'boxstack' else 3
            for contact in pair:
                start = layout_constraint.make_constraint_layout(model).contact_efc_address[slots[contact]]
                source_start = source.contact.efc_address[contact]
                rows = slice(start, start + width)
                assert np.all(output['efc_active'][0, rows])
                np.testing.assert_array_equal(output['efc_id'][0, rows], slots[contact])
                np.testing.assert_array_equal(output['efc_J'][0, rows],
                                              reference.efc_J_dense(mjm, source)[source_start:source_start + width])


@pytest.mark.parametrize('joint', ['slide', 'hinge'])
@pytest.mark.parametrize('jacobian', ['dense', 'sparse'])
@pytest.mark.parametrize('margin', [.02, .005])
def test_limit_sides(joint, jacobian, margin, reference):
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><compiler angle="radian"/><option jacobian="{jacobian}"/>
      <worldbody><body><joint name="first" type="slide"/><geom size=".1"/></body>
      <body><joint type="{joint}" name="joint" range="-.01 .01" margin="{margin}"/>
      <geom size=".1" contype="0" conaffinity="0"/></body></worldbody>
      <tendon><fixed name="tendon" range="-.01 .01" margin="{margin}"><joint joint="joint" coef="-1"/>
      </fixed></tendon></mujoco>''')
    model = loader.put_model(mjm).cast(np.float32)
    sources = []
    for position in (0, -.05, .05):
        source = mujoco.MjData(mjm)
        source.qpos[1] = position
        mujoco.mj_forward(mjm, source)
        sources.append(source)
    output = exchange(mjm, sources, model, np.float32)
    assert output['efc_J'].shape == (3, 4, 2) and output['efc_J'].dtype == np.float32
    assert output['efc_active'].dtype == np.bool_
    for name in ('efc_type', 'efc_id', 'solver_niter'):
        assert output[name].dtype == np.int32
    for env, expected in enumerate(([margin > .01] * 4, [True, False, False, True], [False, True, True, False])):
        active = output['efc_active'][env]
        np.testing.assert_array_equal(active, expected)
        np.testing.assert_array_equal(output['efc_type'][env], [3, 3, 4, 4])
        np.testing.assert_array_equal(output['efc_id'][env], [1, 1, 0, 0])
        np.testing.assert_array_equal(output['efc_J'][env, :, 1], np.array([1, -1, -1, 1]) * expected)
        ref = reference.efc(mjm, sources[env])
        for field in reference.EFC_FIELDS:
            values = output['efc_' + field][env]
            np.testing.assert_array_equal(values[active], ref[field].astype(np.float32))
            np.testing.assert_array_equal(values[~active], 0)
    for name, tail in [('pos_imp', ()), ('invweight', ()), ('solref', (2,)), ('solimp', (5,))]:
        assert output['efc_' + name].shape == (3, 4, *tail)
        np.testing.assert_array_equal(output['efc_' + name], 0)


def test_ball_limit(reference):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body><joint type="ball" range="0 45"/>
      <geom size=".1"/></body></worldbody></mujoco>''')
    model = loader.put_model(mjm)
    source = mujoco.MjData(mjm)
    source.qpos[:] = [0, 0, 0, 1]
    mujoco.mj_forward(mjm, source)
    output = exchange(mjm, [source], model)
    np.testing.assert_array_equal(output['efc_active'], [[True]])
    assert_rows(reference, mjm, source, model, output)


def test_read_only_exchange_after_scrub(reference):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
      <joint type="slide" range="-.01 .01" margin=".02"/><geom size=".1"/></body></worldbody></mujoco>''')
    model = loader.put_model(mjm)
    source = mujoco.MjData(mjm)
    for position, expected in [(0, [True, True]), (.04, [False, True]), (-.04, [True, False])]:
        source.qpos[0] = position
        mujoco.mj_forward(mjm, source)
        reference.scrub(source, ['efc_J', 'efc_pos'])
        before = reference.efc(mjm, source)
        with reference.blocked() as violations:
            output = exchange(mjm, [source], model)
        assert not violations
        after = reference.efc(mjm, source)
        np.testing.assert_array_equal(output['efc_active'][0], expected)
        for field in before:
            np.testing.assert_array_equal(after[field], before[field])
            np.testing.assert_array_equal(output['efc_' + field][0, expected], before[field])


@pytest.mark.parametrize('cap', [0, 3, 8])
def test_eight_point_overflow(cap, reference):
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><custom><numeric name="max_contact_points" data="{cap}"/>
      </custom><worldbody><geom type="box" size=".2 .2 .1"/><body pos="0 0 .19" euler="0 0 45">
      <joint type="slide" frictionloss=".1"/><geom type="box" size=".2 .2 .1"/></body></worldbody></mujoco>''')
    model = loader.put_model(mjm)
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    assert source.ncon == 8 and source.nefc == 33
    output = exchange(mjm, [source], model)
    assert_rows(reference, mjm, source, model, output, overflow=True)
    assert np.count_nonzero(output['efc_active']) == 1 + 4 * cap


@pytest.mark.parametrize('cone', ['pyramidal', 'elliptic'])
def test_condim_groups(cone, reference):
    dims = (6, 1, 4, 3)
    spheres = ''.join(f'<body pos="{index} 0 0"><freejoint/><geom size=".1" priority="1" condim="{dim}" '
                      'contype="2" conaffinity="1"/></body>'
                      for index, dim in enumerate(dims))
    xml = f'<mujoco><option cone="{cone}"/><worldbody><geom type="plane" size="5 5 .1"/>{spheres}</worldbody></mujoco>'
    mjm = mujoco.MjModel.from_xml_string(xml)
    model = loader.put_model(mjm)
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    assert source.ncon == 4
    info = layout_constraint.make_constraint_layout(model)
    assert info.nc == (21 if cone == 'pyramidal' else 14)
    np.testing.assert_array_equal(info.contact_efc_address, [0, 1, 5, 11] if cone == 'pyramidal' else [0, 1, 4, 8])
    assert_rows(reference, mjm, source, model, exchange(mjm, [source], model))


@pytest.mark.parametrize('disabled', ['none', 'constraint', 'equality', 'frictionloss', 'limit', 'contact'])
def test_layout_and_capacity(disabled, reference):
    mjm = testing.model('constraints')
    if disabled != 'none':
        mjm.opt.disableflags |= int(getattr(mujoco.mjtDisableBit, 'mjDSBL_' + disabled.upper()))
    model = loader.put_model(mjm)
    info = layout_constraint.make_constraint_layout(model)
    assert layout_constraint.make_constraint_layout(model) is info
    with pytest.raises(FrozenInstanceError):
        info.nc = -1
    assert not any(array.flags.writeable for array in (info.efc_type, info.efc_id, info.contact_efc_address))
    groups = [('equality_connect', 6), ('equality_weld', 12), ('equality_joint', 1), ('equality_tendon', 1),
              ('friction_dof', 1), ('friction_tendon', 1), ('limit_joint', 5), ('limit_tendon', 4),
              ('contact_frictionless', 4), ('contact_pyramidal', 176)]
    groups = [(name, size) for name, size in groups if disabled != 'constraint'
              and not name.startswith('friction' if disabled == 'frictionloss' else disabled)]
    head = 0
    assert layout_constraint.families(model) == tuple(name for name, size in groups)
    for fam, (name, size) in zip(info.families, groups, strict=True):
        assert (fam.name, fam.rows) == (name, slice(head, head + size))
        head += size
    assert info.nefc_max == head
    assert (info.ne, info.nf, info.nl, info.nc) == tuple(sum(size for name, size in groups if name.startswith(prefix))
                                                        for prefix in ('equality', 'friction', 'limit', 'contact'))
    spec = layout.table(model)['efc_J']
    assert spec.get is None
    assert layout.tile_shape(spec, model, 4) == (128, 4, head * mjm.nv)
    assert layout.bytes_per_partition(spec, model, 4) == 16 * head * mjm.nv
    expected = 4 * (4 * head * mjm.nv + 88 * head + 16 * mjm.nv**2 + 40 * mjm.nv)
    assert layout_constraint.sbuf_bytes(model, 4) == expected
    assert layout_constraint.check_capacity(model, 4, expected) == expected
    message = rf'nefc_max={head}, nv={mjm.nv}, G=4: {expected}.*{expected-1}.*max_contact_points'
    with pytest.raises(ValueError, match=message):
        layout_constraint.check_capacity(model, 4, expected - 1)
    if expected > 212984:
        with pytest.raises(ValueError, match='212984 available; reduce max_contact_points'):
            layout_constraint.check_capacity(model, 4)
    else:
        assert layout_constraint.check_capacity(model, 4) == expected
    source = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, source)
    assert_rows(reference, mjm, source, model, exchange(mjm, [source], model))


def test_solver_metadata():
    assert flags.bit('SOLVER_NOT_CONVERGED') == 16 and flags.bit('SOLVER_NOT_SPD') == 17
    assert flags.counter_index('solver_not_converged') >= 0
    assert layout.table(None)['solver_niter'].kind == 'int'


@pytest.mark.parametrize('kind', ['FLEX', 'FLEXVERT', 'FLEXSTRAIN', 'DISTANCE'])
def test_reject_equality(kind):
    mjm = testing.model('constraints')
    mjm.eq_type[0] = int(getattr(mujoco.mjtEq, 'mjEQ_' + kind))
    with pytest.raises(NotImplementedError, match=kind):
        loader.put_model(mjm)
