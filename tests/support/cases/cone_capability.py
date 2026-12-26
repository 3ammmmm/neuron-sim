"""Six isolated analytic contacts driven by one continuous slide joint."""

from functools import cache, partial

import mujoco
import numpy as np

from neuron_sim.runtime import loader
from neuron_sim.contact.core.cone_geometry.host import Cone, put_model
from neuron_sim.runtime.layout_contact import CONTACT_INACTIVE_DIST
from neuron_sim.contact.core.cone_geometry.static import dispatch
from neuron_sim.contact.core.contact_assemble.static import BINDING
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.rigid.core.kinematics import reference as kinematics
from tests.contact.core.test_cone_geometry import KINDS, PLATE
from tests.support.extension_case_runner import EPS, require
from tests.support.segment_chip_measure import mjref

SEGMENT = 'broadphase+narrowphase_cone+contact_compact'
OUTPUTS = ('geom_xpos', 'geom_xmat', *BINDING.writes)


def _source(count=None):
    partners = ('size="1 1 .1"', 'size=".125" pos=".25 0 -.125"',
                'size=".125 .25" pos=".25 0 -.125" quat="1 1 0 0"',
                'size="1 .75 .125" pos="0 0 -.125"', 'mesh="plate" pos="0 0 -.125"', 'hfield="hill"')
    fixed, moving, cones = [], [], []
    for index, (kind, attrs) in enumerate(zip(KINDS, partners, strict=True)):
        mask = f'contype="{1 << index}" conaffinity="{1 << index}"'
        fixed.append(f'<geom type="{kind}" {attrs} {mask}/>')
        curved = kind in ('sphere', 'capsule')
        pose = '' if curved else 'pos=".15 .1 .425" quat="3 0 1 0"'
        shape = 'type="box" size=".375 .375 .25"'
        if count:
            shape = 'type="mesh" mesh="polygon"'
            if curved:
                pose = 'quat="0 1 0 0"'
        moving.append(f'<geom {shape} {pose} {mask}/>')
        cones.append(Cone(len(KINDS) + index, .375, .5, -3 if curved else 3))
    declarations = ' '.join(f'{cone.geom} {cone.axis}' for cone in cones)
    custom = f'<custom><numeric name="neuron_sim_cones" data="{declarations}"/></custom>'
    polygon = ''
    if count:
        angles = (2 * np.arange(count) + 1) * np.pi / count
        ring = np.column_stack((.375 * np.cos(angles), .375 * np.sin(angles), np.full(count, -.25)))
        vertices = ' '.join(map(str, np.vstack((ring, [0, 0, .25])).ravel()))
        polygon = f'<mesh name="polygon" vertex="{vertices}"/>'
    source = mujoco.MjModel.from_xml_string(f'''<mujoco>
        <option timestep=".0625" gravity="0 0 0" iterations="2" ls_iterations="3" ccd_tolerance="1e-12">
        <flag multiccd="disable"/></option>
        <default><geom condim="1" solref="2 1"/></default>
        {'' if count else custom}
        <asset>{polygon}<mesh name="plate" vertex="{PLATE}"/>
        <hfield name="hill" nrow="17" ncol="19" size="10 10 1 .5"/></asset>
        <worldbody>{''.join(fixed)}<body><joint type="slide" axis="0 0 1"/>
        <inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/>{''.join(moving)}</body></worldbody></mujoco>''')
    return source, cones


def scene():
    source, cones = _source()
    model = put_model(source, cones)
    source.geom_rbound[:] = model.geom_rbound
    return source, model


@cache
def polygon_model(count, dtype):
    source, _ = _source(count)
    return mjref.round_model_f32(source) if dtype == np.float32 else source


def mesh_depths(position, count):
    source = polygon_model(count, position.dtype)
    state = mujoco.MjData(source)
    depths = np.zeros((len(position), len(KINDS)))
    for env, row in enumerate(position):
        state.qpos[:] = row
        mujoco.mj_kinematics(source, state)
        state.geom_xpos[:] = state.geom_xpos.astype(position.dtype)
        state.geom_xmat[:] = state.geom_xmat.astype(position.dtype)
        mujoco.mj_collision(source, state)
        for contact in state.contact:
            first, second = sorted(contact.geom)
            require(second == first + len(KINDS), 'unexpected C pair')
            depths[env, first] = min(depths[env, first], contact.dist)
    return depths


def closed_form(kind, height, radius=.375):
    if kind in ('sphere', 'capsule'):
        length = np.hypot(.5, radius)
        gap = (.125 + radius * (height - .125)) / length - .125
        normal = np.array([-.5, 0, radius]) / length
        point = [.25, 0, -.125] + (.125 + gap[:, None] / 2) * normal
    else:
        gap = height + .425 - .25 * .8 - radius * .6
        normal = np.array([0, 0, -1 if kind == 'mesh' else 1])
        point = np.column_stack((np.full_like(gap, .15 + radius * .8 - .25 * .6), np.full_like(gap, .1), gap / 2))
    return gap, point, np.broadcast_to(normal, point.shape)


def convergence(position):
    height = position[:, 0].astype(float)
    exact = np.column_stack([closed_form(kind, height)[0] for kind in KINDS])
    errors = []
    for count in (8, 32, 128):
        radius = .375 * np.cos(np.pi / count)
        polygon = np.column_stack([closed_form(kind, height, radius)[0] for kind in KINDS])
        measured = mesh_depths(position, count)
        np.testing.assert_allclose(measured, np.minimum(polygon, 0), atol=EPS, rtol=EPS)
        errors.append(measured - np.minimum(exact, 0))
    coarse, medium, fine = np.asarray(errors)[:, exact < 0]
    require(np.all((fine > 0) & (10 * fine < medium) & (10 * medium < coarse)), 'C mesh did not converge')
    return np.max(np.abs(errors), axis=1)


def witnesses(model, position, actual):
    height = position[:, 0].astype(float)
    active = height < 0
    np.testing.assert_array_equal(actual['ncon'], len(KINDS) * active)
    ordinary, pairs = dispatch(model)
    require(not ordinary and len(pairs) == len(KINDS), 'incomplete cone dispatch')
    for pair in pairs:
        kind = KINDS[pair.other]
        require(pair.kind.name.lower() == kind and pair.cone.geom == pair.other + len(KINDS), 'wrong pair')
        slot = pair.slots.start
        gap, point, normal = closed_form(kind, height)
        found = actual['contact_cand'] == slot
        np.testing.assert_array_equal(found.sum(axis=1), active, err_msg=kind)
        identity = [pair.other, pair.cone.geom] if kind != 'mesh' else [pair.cone.geom, pair.other]
        np.testing.assert_array_equal(actual['contact_geom'][found], np.tile(identity, (active.sum(), 1)))
        valid = np.ones(len(height), bool)
        if kind == 'hfield':
            valid = height + .425 <= np.hypot(.375, .25)
            np.testing.assert_array_equal(actual['cand_dist'][~valid, slot], CONTACT_INACTIVE_DIST)
        for field, values in (('dist', gap), ('pos', point), ('frame', normal)):
            candidate = actual['cand_' + field][valid, slot]
            contact = actual['contact_' + field][found]
            if field == 'frame':
                candidate, contact = candidate[:, 0], contact[:, 0]
            np.testing.assert_allclose(candidate, values[valid], atol=EPS, rtol=EPS, err_msg=kind)
            np.testing.assert_allclose(contact, values[active], atol=EPS, rtol=EPS, err_msg=kind)


def reference(model, entry):
    data = loader.make_data(model, len(entry['qpos']), np.float32).replace(qpos=entry['qpos'])
    result = contact_assemble.run(model, kinematics.run(model, data))
    expected = {name: getattr(result, name) for name in OUTPUTS}
    frame = entry['time'] / model.opt.timestep
    np.testing.assert_array_equal(entry['qpos'][:, 0] < 0, np.isin(frame, (1, 2)))
    witnesses(model, entry['qpos'], expected)
    convergence(entry['qpos'])
    rules = {name: dict(kind='float' if value.dtype.kind == 'f' else 'exact') for name, value in expected.items()}
    return expected, rules


def cases(capability, seed):
    require(capability == 'cone', 'wrong capability')
    source, model = scene()
    position = np.random.default_rng(seed).permutation(np.linspace(.02, .04, 7, dtype=np.float32))[:, None]
    inputs = dict(qpos=position, qvel=-np.ones_like(position))
    frames = [dict(qfrc_applied=np.full_like(position, force)) for force in (0, 0, 64, 0)]
    yield dict(capability=capability, name='six_families', nenv=len(position), source=source, inputs=inputs,
               frames=frames, segments=[BINDING.segment, SEGMENT], models={BINDING.segment: 'quadratic_frictionloss'},
               outputs=OUTPUTS, reference=partial(reference, model))
