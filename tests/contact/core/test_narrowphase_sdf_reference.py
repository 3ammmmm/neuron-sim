"""Exercise the registered writers, then verify the retained candidate addresses."""

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.runtime import flags, loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST, make_contact_layout
from neuron_sim.contact.core.contact_compact.reference import compact

FIELDS = ('dist', 'pos', 'frame')
CASES = {
    'sphere_ellipsoid': ('ellipsoid', '.5 .3 .2', 'sphere', '.1', [(.43, .18, .05), (.11, -.08, .06)]),
    'sphere_cylinder': ('cylinder', '.25 .5', 'sphere', '.125', [(.31, .08, -.1), (-.06, .02, .56)]),
    'capsule_ellipsoid': ('capsule', '.08 .32', 'ellipsoid', '.15 .10 .06', [(.207, .009, .11)]),
    'capsule_cylinder': ('cylinder', '.3 .4', 'capsule', '.1 .2', [(.38, 0, 0)]),
    'ellipsoid_ellipsoid': ('ellipsoid', '.18 .09 .07', 'ellipsoid', '.08 .14 .06', [(.213, .038, -.014)]),
    'ellipsoid_cylinder': ('cylinder', '.2975 .45', 'ellipsoid', '.238 .22 .16', [(.06, .04, .605)]),
    'cylinder_cylinder': ('cylinder', '.2 .3', 'cylinder', '.2 .3', [(0, 0, .55), (.35, .01, .02)]),
}


def _scene(family, dtype, legacy, multi, capacity):
    fixed, base_size, moving, tip_size, offsets = CASES[family]
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><option><flag nativeccd="{'disable' if legacy else 'enable'}"
      multiccd="{'enable' if multi else 'disable'}"/></option><default><geom contype="0" conaffinity="0"/></default>
      <custom><numeric name="max_contact_points" data="{capacity}"/></custom><worldbody>
      <geom name="plane" type="plane" size="1 1 .1" pos="0 0 -5"/>
      <geom name="base" type="{fixed}" size="{base_size}"/>
      <body><freejoint/><geom name="tip" type="{moving}" size="{tip_size}"/></body></worldbody>
      <contact><pair geom1="plane" geom2="tip"/><pair geom1="base" geom2="tip"/></contact></mujoco>''')
    model.geom_size[:] = model.geom_size.astype(dtype)
    if family == 'cylinder_cylinder':
        model.geom_rbound[1:] = np.linalg.norm(model.geom_size[1:, :2], axis=1)
    model.opt.ccd_tolerance = dtype(model.opt.ccd_tolerance)
    states = []
    for offset in [*offsets, (2, .1, .1)]:
        state = mujoco.MjData(model)
        state.qpos[:3] = offset
        mujoco.mj_kinematics(model, state)
        state.geom_xpos[:] = state.geom_xpos.astype(dtype)
        state.geom_xmat[:] = state.geom_xmat.astype(dtype)
        mujoco.mj_collision(model, state)
        states.append(state)
    assert all(state.ncon for state in states[:-1]) and not states[-1].ncon
    return model, states


def _cap_points(want, actual, radius):
    """Snap to four distinct vertices of the same-area inscribed cap quadrilateral."""
    assert len(actual) == len(want) == 4
    angles = np.arange(16) * np.pi / 8
    vertices = np.column_stack((radius * np.cos(angles), radius * np.sin(angles), np.full(16, want[0, 2])))
    indices = np.argmin(np.linalg.norm(actual[:, None] - vertices, axis=2), axis=1)
    assert len(set(indices)) == 4
    chosen = vertices[np.sort(indices)]

    def twice_area(points):
        return np.linalg.norm(np.cross(points[2] - points[0], points[3] - points[1]))

    np.testing.assert_allclose(twice_area(chosen), twice_area(want), rtol=16 * np.finfo(np.float32).eps, atol=0)
    return chosen


def _compare(mjm, state, got, segment, dtype, cap_tie):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference import segments

    want = mjref.contacts(mjm, state)
    assert np.all(want['active']) and np.all(got['dist'] < got['includemargin'])
    if cap_tie:
        want['pos'] = _cap_points(want['pos'], got['pos'], mjm.geom_size[-1, 0])
    pairs, excused, problems = metrics.boundary_align(mjm, want, got, np.dtype(dtype).name)
    assert not problems
    if dtype == np.float32 and segments.multiccd_path(mjm, segment.removeprefix('narrowphase_').split('_')):
        assert all(reason == 'distinct' for _, _, reason in excused)
        assert (pairs, excused, problems) == metrics.boundary_align(mjm, want, got, 'kernel')
    else:
        assert not excused and len(pairs) == state.ncon == len(got['dist'])
    reference, actual = np.asarray(pairs, dtype=int).reshape(-1, 2).T
    key = segments.tolerance_key(segments.get(segment), mjm=mjm)
    testing.assert_fields({'contact_' + name: got[name][actual] for name in FIELDS},
                          {'contact_' + name: want[name][reference] for name in FIELDS}, key, dtype=dtype)


def _exercise(family, dtype, mjm, states, *, cap_tie=False, aggregate=False):
    model = loader.put_model(mjm)
    layout = make_contact_layout(model)
    group = next(group for group in layout.families if group.name == family)
    segment = 'narrowphase_' + family
    assert ops.locate(segment, 'static').BINDING == ops.locate(segment, 'reference').BINDING
    data = loader.make_data(model, len(states), dtype).replace(
        geom_xpos=np.stack([state.geom_xpos for state in states]).astype(dtype),
        geom_xmat=np.stack([state.geom_xmat for state in states]).reshape(len(states), -1, 3, 3).astype(dtype))
    data.pair_hit[:, group.pairs] = True
    for name in FIELDS:
        array = getattr(data, 'cand_' + name)
        array[:] = 7 + np.arange(array.size).reshape(array.shape)
    result = run_segment(model, data, 'narrowphase_sdf' if aggregate else segment, device='reference')
    slots = np.arange(layout.ncand)[group.slots]
    foreign = np.setdiff1d(np.arange(layout.ncand), slots)
    for name in FIELDS:
        original = getattr(data, 'cand_' + name)
        np.testing.assert_array_equal(original, 7 + np.arange(original.size).reshape(original.shape))
        np.testing.assert_array_equal(getattr(result, 'cand_' + name)[:, foreign], original[:, foreign])

    packed = compact(model.cast(dtype), result)
    for env, state in enumerate(states):
        mask = result.cand_dist[env, slots] != dtype(CONTACT_INACTIVE_DIST)
        active = slots[mask]
        for name in ('pos', 'frame'):
            np.testing.assert_array_equal(getattr(result, 'cand_' + name)[env, slots[~mask]], 0)
        count = len(active)
        got = {name: getattr(result, 'cand_' + name)[env, active] for name in FIELDS}
        got.update(frame=got['frame'].reshape(count, 9), geom=np.tile(layout.pair_geom[group.pairs], (count, 1)),
                   includemargin=np.zeros(count))
        _compare(mjm, state, got, segment, dtype, cap_tie and env == 0)
        expected = active[np.argsort(got['dist'], kind='stable')[:layout.ncon_max]] if (
            layout.ncon_max < layout.ncand) else active
        rows = packed.contact_cand[env] >= 0
        np.testing.assert_array_equal(packed.contact_cand[env, rows], expected)
        assert packed.ncon[env] == len(expected)
        dropped = count - len(expected)
        assert packed.overflow_count[env, flags.counter_index('contact_overflow')] == dropped
        assert bool(packed.flags[env] & (1 << flags.bit('CONTACT_OVERFLOW'))) == bool(dropped)
        np.testing.assert_array_equal(packed.contact_geom[env, rows], np.tile(layout.pair_geom[group.pairs],
                                                                             (len(expected), 1)))
        for name in FIELDS:
            np.testing.assert_array_equal(getattr(packed, 'contact_' + name)[env, rows],
                                          getattr(result, 'cand_' + name)[env, expected])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('family', CASES)
def test_registered_family(dtype, family):
    mjm, states = _scene(family, dtype, False, True, -1)
    _exercise(family, dtype, mjm, states, cap_tie=family == 'cylinder_cylinder' and dtype == np.float32)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('family,multi', [('sphere_ellipsoid', True), ('cylinder_cylinder', True),
                                         ('cylinder_cylinder', False)])
def test_native_disabled(dtype, family, multi):
    _exercise(family, dtype, *_scene(family, dtype, True, multi, -1))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_truncated(dtype):
    family = 'cylinder_cylinder'
    _exercise(family, dtype, *_scene(family, dtype, False, True, 2), cap_tie=dtype == np.float32, aggregate=True)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_legacy_cylinder_pair(dtype):
    from tests.support.mujoco_reference import boundary32

    mjm, states, _ = boundary32.legacy_cylinder_pair_cases(3, 7)
    mjm.geom_size[:] = mjm.geom_size.astype(dtype)
    mjm.geom_rbound[:] = np.linalg.norm(mjm.geom_size[:, :2], axis=1)
    for state in states:
        mujoco.mj_collision(mjm, state)
    _exercise('cylinder_cylinder', dtype, mjm, states)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_seven_family_top_two(dtype):
    from tests.support.mujoco_reference import mjref

    bodies, pairs = [], []
    for index, (fixed, base_size, moving, tip_size, _) in enumerate(CASES.values()):
        bodies.append(f'<geom name="base{index}" type="{fixed}" size="{base_size}"/>'
                      f'<body><freejoint/><geom name="tip{index}" type="{moving}" size="{tip_size}"/></body>')
        pairs.append(f'<pair geom1="base{index}" geom2="tip{index}"/>')
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco><default><geom contype="0" conaffinity="0"/></default>
      <custom><numeric name="max_contact_points" data="2"/></custom><worldbody>{''.join(bodies)}</worldbody>
      <contact>{''.join(pairs)}</contact></mujoco>''')
    mjm.geom_size[:] = mjm.geom_size.astype(dtype)
    mjm.opt.ccd_tolerance = dtype(mjm.opt.ccd_tolerance)
    states = []
    for stride in (1, 2, 3):
        state = mujoco.MjData(mjm)
        for index, (*_, offsets) in enumerate(CASES.values()):
            state.qpos[index * 7:index * 7 + 3] = offsets[-1] if index % stride == 0 else (2, .1, .1)
        mujoco.mj_kinematics(mjm, state)
        state.geom_xpos[:] = state.geom_xpos.astype(dtype)
        state.geom_xmat[:] = state.geom_xmat.astype(dtype)
        mujoco.mj_collision(mjm, state)
        states.append(state)
    model = loader.put_model(mjm)
    data = loader.make_data(model, len(states), dtype).replace(
        geom_xpos=np.stack([state.geom_xpos for state in states]).astype(dtype),
        geom_xmat=np.stack([state.geom_xmat for state in states]).reshape(len(states), -1, 3, 3).astype(dtype))
    data.pair_hit.fill(True)
    grouped = run_segment(model, data, 'narrowphase_sdf', device='reference')
    for family in make_contact_layout(model).families:
        individual = run_segment(model, data, 'narrowphase_' + family.name, device='reference')
        for name in FIELDS:
            np.testing.assert_array_equal(getattr(grouped, 'cand_' + name)[:, family.slots],
                                          getattr(individual, 'cand_' + name)[:, family.slots])
    packed = compact(model.cast(dtype), grouped)
    for env, state in enumerate(states):
        assert state.ncon > 2
        best = np.argsort(state.contact.dist, kind='stable')[:2]
        assert packed.ncon[env] == 2
        np.testing.assert_array_equal(packed.contact_geom[env], state.contact.geom[best])
        assert packed.overflow_count[env, flags.counter_index('contact_overflow')] == state.ncon - 2
        for row, record in enumerate(best):
            segment = 'narrowphase_' + '_'.join(mjref.geom_pair_types(mjm, *state.contact.geom[record]))
            contact = state.contact[record]
            want = dict(contact_dist=contact.dist, contact_pos=contact.pos, contact_frame=contact.frame.reshape(3, 3))
            testing.assert_fields({name: getattr(packed, name)[env, row] for name in want}, want, segment, dtype=dtype)
