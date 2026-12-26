"""Independent writer and port expectations for sensor observations."""

from dataclasses import replace

import mujoco
import pytest

from neuron_sim.runtime import loader, plan
from neuron_sim.sensors.core.sensor_input_versions import Call, Version, build

SITE = 'objtype="site" objname="tip"'
MIXED = f'''<accelerometer site="tip"/><jointvel joint="pin"/><contact data="force"/>
    <framepos {SITE}/><actuatorfrc actuator="motor"/><gyro site="tip"/>
    <jointpos joint="pin"/><clock/><contact data="dist"/><contact data="linvel"/>'''
GEOMETRY = ('contact_cand', 'contact_geom', 'contact_dist', 'contact_pos', 'contact_frame')
POSE = ('xquat', 'site_xpos', 'site_xmat')
MOTION = ('cvel', 'subtree_com', 'site_xpos', 'site_xmat')
POST = ('cdof', 'cdof_dot', 'qvel', 'qacc', 'cinert', 'cvel', 'xfrc_applied', 'xipos', 'subtree_com')
LOADS = ('efc_active', 'efc_force', 'contact_cand', 'contact_geom', 'contact_pos', 'contact_frame',
         'contact_friction', 'contact_adhesion')
WRITES = {
    None: ('time', 'qpos', 'qvel', 'xfrc_applied', 'contact_adhesion'),
    'kinematics': (*POSE, 'xipos'),
    'com_pos': ('cdof', 'cinert', 'subtree_com'),
    'contact_assemble': (*GEOMETRY, 'contact_friction'),
    'constraint_assemble': ('efc_active',),
    'transmission': ('actuator_length',),
    'velocity': ('actuator_velocity',),
    'com_vel': ('cvel', 'cdof_dot'),
    'subtree_vel': ('subtree_angmom',),
    'actuation': ('actuator_force', 'qfrc_actuator'),
    'newton_islands': ('qacc', 'efc_force'),
    'qacc <- qacc_smooth': ('qacc',),
    'rne_postconstraint': ('cacc', 'cfrc_int'),
}


def _model(sensors, *, floor=False, disabled=False, integrator='Euler'):
    ground = '<geom type="plane" size="1 1 .1"/>' if floor else ''
    flag = '<flag sensor="disable"/>' if disabled else ''
    raw = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option integrator="{integrator}">{flag}</option>
      <worldbody>{ground}<site name="fixed"/>
        <body name="arm"><joint name="pin"/><geom size=".1"/><site name="tip" pos=".2 0 0"/></body>
      </worldbody><actuator><motor name="motor" joint="pin"/></actuator>
      <sensor>{sensors}</sensor></mujoco>''')
    return loader.put_model(raw)


def _calls(model):
    return [Call(index, step.stage, step.name) for index, step in enumerate(plan.build_plan(model).steps)]


def _check(model, expected):
    calls = _calls(model)
    writers = {call.segment: call for call in calls if call.segment in WRITES}
    writers[None] = None
    sources = {field: writers[name] for name, fields in WRITES.items() if name in writers for field in fields}
    tags = {Version(17, source, field): f'{source.segment if source else "entry"}:{field}'
            for field, source in sources.items()}
    result = build(model, 17)
    assert all(version.generation == 17 for read in result.reads for version in read.inputs)
    required = {sources[field] for _, _, fields in expected for field in fields}
    assert result.producers == tuple(call for call in calls if call in required)
    assert [(read.consumer.stage, read.consumer.segment) for read in result.reads] == [
        (stage, name) for stage, name, _ in expected]
    assert [read.consumer for read in result.reads] == [call for call in calls if call.segment.startswith('sensor_')
                                                       or call.segment == 'rne_postconstraint']
    assert result.resolve(tags) == tuple(tuple(f'{sources[field].segment if sources[field] else "entry"}:{field}'
                                               for field in fields) for _, _, fields in expected)
    return result


@pytest.mark.simulator
@pytest.mark.parametrize('xml,stage,segment,fields', [
    ('<clock/>', 'position', 'sensor_pos_scalar', ('time',)),
    ('<actuatorpos actuator="motor"/>', 'position', 'sensor_pos_scalar', ('actuator_length',)),
    (f'<framepos {SITE}/>', 'position', 'sensor_pos_frame', POSE),
    ('<jointvel joint="pin"/>', 'velocity', 'sensor_vel_scalar', ('qvel',)),
    ('<actuatorvel actuator="motor"/>', 'velocity', 'sensor_vel_scalar', ('actuator_velocity',)),
    ('<subtreeangmom body="arm"/>', 'velocity', 'sensor_vel_scalar', ('subtree_angmom',)),
    ('<gyro site="tip"/>', 'velocity', 'sensor_vel_frame', MOTION),
    ('<gyro site="fixed"/>', 'velocity', 'sensor_vel_frame', ('site_xmat',)),
    ('<jointactuatorfrc joint="pin"/>', 'acceleration', 'sensor_acc_scalar', ('qfrc_actuator',)),
    ('<actuatorfrc actuator="motor"/>', 'acceleration', 'sensor_acc_scalar', ('actuator_force',)),
    ('<contact data="force"/>', 'acceleration', 'sensor_contact', ()),
])
def test_pruned_ports(xml, stage, segment, fields):
    _check(_model(xml), [(stage, segment, fields)])


@pytest.mark.simulator
@pytest.mark.parametrize('floor', [False, True])
def test_force_after_constraint_or_copy(floor):
    _check(_model('<force site="tip"/>', floor=floor), [
        ('acceleration', 'rne_postconstraint', POST + (LOADS if floor else ())),
        ('acceleration', 'sensor_acc_frame', ('cfrc_int', 'site_xmat')),
    ])


@pytest.mark.simulator
@pytest.mark.parametrize('integrator', ['Euler', 'RK4', 'implicitfast'])
def test_mixed_same_site_and_contact_stages(integrator):
    result = _check(_model(MIXED, floor=True, integrator=integrator), [
        ('position', 'sensor_pos_scalar', ('qpos', 'time')),
        ('position', 'sensor_pos_frame', POSE),
        ('position', 'sensor_contact', GEOMETRY),
        ('velocity', 'sensor_vel_scalar', ('qvel',)),
        ('velocity', 'sensor_vel_frame', MOTION),
        ('velocity', 'sensor_contact', (*GEOMETRY, 'cvel', 'subtree_com')),
        ('acceleration', 'rne_postconstraint', POST + LOADS),
        ('acceleration', 'sensor_acc_scalar', ('actuator_force',)),
        ('acceleration', 'sensor_acc_frame', ('cacc', *MOTION)),
        ('acceleration', 'sensor_contact', (*GEOMETRY, 'contact_friction', 'efc_active', 'efc_force')),
    ])
    assert [tuple(sensor.sensor_id for sensor in read.sensors) for read in result.reads] == [
        (6, 7), (3,), (8,), (1,), (5,), (9,), (), (4,), (0,), (2,)]
    assert len({result.reads[index].sensors[0].objid for index in (1, 4, 8)}) == 1


@pytest.mark.parametrize('xml,disabled', [('', False), (MIXED, True)])
def test_empty(xml, disabled):
    result = build(_model(xml, disabled=disabled))
    assert result.producers == result.reads == result.resolve({}) == ()


@pytest.mark.simulator
def test_repeated_velocity_writer_is_scoped_to_each_read(monkeypatch):
    model = _model('<gyro site="tip"/><accelerometer site="tip"/>')
    schedule = plan.build_plan(model)
    first = next(index for index, step in enumerate(schedule.steps) if step.name == 'com_vel')
    second = next(index for index, step in enumerate(schedule.steps) if step.name == 'sensor_vel_frame') + 1
    schedule.steps.insert(second, schedule.steps[first])
    monkeypatch.setattr(plan, 'build_plan', lambda model: schedule)
    result = build(model)
    assert [call.index for call in result.producers if call.segment == 'com_vel'] == [first, second]
    assert [version.producer.index for read in result.reads for version in read.inputs
            if version.field == 'cvel'] == [first, second, second]


@pytest.mark.simulator
@pytest.mark.parametrize('field,wrong', [
    ('qpos', 'integrate_euler'), ('qvel', 'integrate_euler'), ('cvel', 'previous'),
    ('qacc', 'acceleration'), ('cacc', 'rne'), ('efc_force', 'previous'),
])
def test_wrong_generation_is_not_a_fallback(field, wrong):
    model = _model(MIXED, floor=True)
    result = build(model, 17)
    tags = {version: 'valid' for read in result.reads for version in read.inputs}
    current, = [version for version in tags if version.field == field]
    if wrong == 'previous':
        substitute = replace(current, generation=16)
    else:
        substitute = replace(current, producer=next(call for call in _calls(model) if call.segment == wrong))
        if field == 'qacc':
            tags[replace(substitute, field='qacc_smooth')] = 'smooth'
    tags[substitute] = 'wrong'
    assert all(tag == 'valid' for group in result.resolve(tags) for tag in group)
    del tags[current]
    with pytest.raises(KeyError, match=field):
        result.resolve(tags)
