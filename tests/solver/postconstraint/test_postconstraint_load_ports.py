from dataclasses import replace
from itertools import groupby

import mujoco
import numpy as np
import pytest

from neuron_sim.constraint.core.constraint_assemble.static import BINDING as ASSEMBLY
from neuron_sim.runtime import loader
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.solver.postconstraint.postconstraint_load_ports import (
    Body,
    Endpoint,
    LoadPort,
    Read,
    make_postconstraint_load_ports,
    validate_postconstraint_load_ports,
)
from neuron_sim.solver.postconstraint.rne_postconstraint.static import BINDING as POST


def mixed(cone='pyramidal', dim=3, flags=''):
    return mujoco.MjModel.from_xml_string(f'''
    <mujoco><option cone="{cone}"><flag {flags}/></option>
      <default><geom condim="{dim}" size=".1"/></default>
      <worldbody>
        <geom type="plane" size="2 2 .1"/><site name="origin"/>
        <body name="base"><geom pos="1 0 0"/><site name="pin" pos="1 .1 0"/></body>
        <body name="arm" pos="0 0 .09"><freejoint/><geom/><site name="tip" pos=".1 0 0"/>
          <body name="child" pos=".3 0 0"><joint name="hinge" range="-20 20" frictionloss="1"/>
            <geom/><site name="end" pos=".2 .3 .4"/></body>
        </body>
      </worldbody>
      <equality>
        <weld body1="child" body2="base" anchor=".2 .1 0" torquescale="2"/>
        <connect site1="pin" site2="tip"/>
        <joint joint1="hinge"/>
        <connect body1="arm" body2="child" anchor="0 .4 0" active="false"/>
        <weld site1="end" site2="origin"/>
        <connect body1="arm" anchor=".2 0 0"/>
      </equality>
    </mujoco>''')


def body_ref(mjm, body):
    if not body:
        return Body(0, 'world', None)
    root = mjm.body_rootid[body]
    return Body(body, 'fixed' if body == mjm.body('base').id else 'dynamic',
                Read('subtree_com', root, root + 1, 0, 3))


def source_table(mjm, model):
    rows = make_constraint_layout(model)
    kinds = mujoco.mjtConstraint
    equality = {int(mujoco.mjtEq.mjEQ_CONNECT): 'connect', int(mujoco.mjtEq.mjEQ_WELD): 'weld'}
    expected = {}
    start = 0
    for (kind, index), group in groupby(zip(rows.efc_type, rows.efc_id, strict=True)):
        stop = start + len(list(group))
        if kind == int(kinds.mjCNSTR_EQUALITY) and mjm.eq_type[index] in equality:
            expected[equality[mjm.eq_type[index]], index] = Read('efc_force', start, stop, 0, 1)
        elif kind >= int(kinds.mjCNSTR_CONTACT_FRICTIONLESS):
            expected['contact', index] = Read('efc_force', start, stop, 0, 1)
        start = stop
    for body in range(1, mjm.nbody):
        expected['user', body] = Read('xfrc_applied', body, body + 1, 0, 6)
    return expected


@pytest.mark.parametrize('cone', ['elliptic', 'pyramidal'])
@pytest.mark.parametrize('dim', [1, 3, 4, 6])
def test_assembly_sources_and_contact_reads(cone, dim):
    mjm = mixed(cone, dim)
    model = loader.put_model(mjm).cast(np.float32)
    expected = source_table(mjm, model)
    ports = make_postconstraint_load_ports(model)
    assert 'efc_active' in ASSEMBLY.writes and 'efc_force' not in ASSEMBLY.writes
    assert ports.geom_bodies == tuple(body_ref(mjm, body) for body in mjm.geom_bodyid)
    assert any(kind == 'contact' for kind, index in expected)
    for port in ports.sources:
        assert port.force == expected.pop((port.kind, port.index))
        assert {port.force.field, *(item.field for item in port.reads)} <= set(POST.reads)
        if port.kind != 'contact':
            continue
        slot = port.index
        assert port.contact_dim == dim
        assert port.ends == (Endpoint(-1, Read('contact_geom', slot, slot + 1, 0, 1)),
                             Endpoint(1, Read('contact_geom', slot, slot + 1, 1, 2)))
        shared = {'contact_cand': 1, 'contact_pos': 3, 'contact_frame': 9, 'contact_adhesion': 1}
        if cone == 'pyramidal' and dim > 1:
            shared['contact_friction'] = dim - 1
        reads = [Read(name, slot, slot + 1, 0, width) for name, width in shared.items()]
        reads.append(Read('efc_active', port.force.start, port.force.start + 1, 0, 1))
        assert len(port.reads) == len(reads) and set(port.reads) == set(reads)
    assert not expected


@pytest.mark.parametrize('index,kind,first,second,anchors', [
    (0, 'weld', 'child', 'base', (3, 0)),
    (1, 'connect', 'base', 'arm', ('pin', 'tip')),
    (3, 'connect', 'arm', 'child', (0, 3)),
    (4, 'weld', 'child', 'world', ('end', 'origin')),
    (5, 'connect', 'arm', 'world', (0, 3)),
])
def test_ordered_equality_endpoints(index, kind, first, second, anchors):
    mjm = mixed()
    model = loader.put_model(mjm)
    ports = make_postconstraint_load_ports(model)
    force = source_table(mjm, model)[kind, index]
    expected = []
    for name, anchor, sign in zip((first, second), anchors, (1, -1), strict=True):
        body = mjm.body(name).id
        pose, constants = [], []
        if body:
            pose = [Read('xpos', body, body + 1, 0, 3), Read('xmat', body, body + 1, 0, 9)]
            if isinstance(anchor, str):
                site = mjm.site(anchor).id
                constants.append(Read('site_pos', site, site + 1, 0, 3))
            else:
                constants.append(Read('eq_data', index, index + 1, anchor, anchor + 3))
        if kind == 'weld':
            pose.append(Read('xquat', body, body + 1, 0, 4))
            if isinstance(anchor, str):
                site = mjm.site(anchor).id
                constants.append(Read('site_quat', site, site + 1, 0, 4))
            elif sign == 1:
                constants.append(Read('eq_data', index, index + 1, 6, 10))
        expected.append(Endpoint(sign, body_ref(mjm, body), tuple(pose), tuple(constants)))
    scale = (Read('eq_data', index, index + 1, 10, 11),) if kind == 'weld' else ()
    active = Read('efc_active', force.start, force.stop, 0, 1)
    assert LoadPort(kind, index, force, tuple(expected), (active,), model_reads=scale) in ports.sources


@pytest.mark.parametrize('flags', ['constraint="disable"', 'contact="disable"', 'equality="disable"'])
def test_disabled_families_and_user_loads(flags):
    mjm = mixed(flags=flags)
    model = loader.put_model(mjm)
    ports = make_postconstraint_load_ports(model)
    expected = source_table(mjm, model)
    for port in ports.sources:
        assert port.force == expected.pop((port.kind, port.index))
        if port.kind == 'user':
            body = port.index
            point = Read('xipos', body, body + 1, 0, 3)
            assert port.ends == (Endpoint(1, body_ref(mjm, body), (point,)),)
            assert not port.reads
    assert not expected


def test_world_only():
    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    ports = make_postconstraint_load_ports(model)
    assert ports.sources == ports.geom_bodies == ()
    validate_postconstraint_load_ports(model, ports)


def test_user_only_with_rigid_child():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body><freejoint/><geom size=".1"/><body><geom size=".1"/></body></body>
    </worldbody></mujoco>''')
    model = loader.put_model(mjm)
    assert make_constraint_layout(model).nefc_max == 0
    ports = make_postconstraint_load_ports(model)
    assert len(ports.sources) == 2
    for body, source in enumerate(ports.sources, 1):
        target = Body(body, 'dynamic', Read('subtree_com', 1, 2, 0, 3))
        end = Endpoint(1, target, (Read('xipos', body, body + 1, 0, 3),))
        assert source == LoadPort('user', body, Read('xfrc_applied', body, body + 1, 0, 6), (end,))


def test_mixed_contact_intervals():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <default><geom contype="0" conaffinity="0"/></default>
      <worldbody><geom name="floor" type="plane" size="2 2 .1"/>
        <body><freejoint/><geom name="a" size=".1"/><geom name="b" size=".1"/></body>
      </worldbody><contact>
        <pair geom1="floor" geom2="a" condim="6"/><pair geom1="floor" geom2="b" condim="1"/>
      </contact></mujoco>''')
    ports = make_postconstraint_load_ports(loader.put_model(mjm))
    contacts = [port for port in ports.sources if port.kind == 'contact']
    assert [(port.index, port.contact_dim, port.force) for port in contacts] == [
        (0, 1, Read('efc_force', 0, 1, 0, 1)), (1, 6, Read('efc_force', 1, 11, 0, 1))]


def test_compacted_slot_changes_body_between_environments():
    mjm = mujoco.MjModel.from_xml_string('''<mujoco>
      <custom><numeric name="max_contact_points" data="1"/></custom>
      <worldbody><geom type="plane" size="2 2 .1"/>
        <body name="left" pos="-1 0 0"><joint type="slide"/><geom size=".1"/></body>
        <body name="right" pos="1 0 0"><joint type="slide"/><geom size=".1"/></body>
      </worldbody></mujoco>''')
    model = loader.put_model(mjm)
    ports = make_postconstraint_load_ports(model)
    contact, = (port for port in ports.sources if port.kind == 'contact')
    snapshots = []
    for height in ((.09, 1), (1, .09), (1, 1)):
        snapshot = mujoco.MjData(mjm)
        snapshot.qpos[:] = height
        mujoco.mj_forward(mjm, snapshot)
        snapshots.append(snapshot)
    data = loader.put_data(mjm, snapshots, model, np.float32)
    candidate = next(item for item in contact.reads if item.field == 'contact_cand')
    ids = getattr(data, candidate.field)[:, candidate.start]
    assert ids[0] != ids[1] and min(ids[:2]) >= 0 and ids[2] == -1
    for env, name in enumerate(('left', 'right')):
        targets = [ports.geom_bodies[getattr(data, end.target.field)[env, end.target.start, end.target.first]]
                   for end in contact.ends]
        assert [target.body_id for target in targets] == [0, mjm.body(name).id]
        assert [target.kind for target in targets] == ['world', 'dynamic']


@pytest.mark.parametrize('error', ['swap', 'point', 'duplicate', 'missing', 'overlap', 'geom', 'anchor'])
def test_reject_corrupt_binding(error):
    model = loader.put_model(mixed())
    ports = make_postconstraint_load_ports(model)
    validate_postconstraint_load_ports(model, ports)
    sources = list(ports.sources)
    index = next(pos for pos, port in enumerate(sources) if port.kind == 'contact')
    contact = sources[index]
    if error == 'swap':
        sources[index] = replace(contact, ends=contact.ends[::-1])
    elif error == 'point':
        sources[index] = replace(contact, reads=tuple(item for item in contact.reads if item.field != 'contact_pos'))
    elif error == 'duplicate':
        sources.append(contact)
    elif error == 'missing':
        sources.pop()
    elif error == 'overlap':
        sources[index] = replace(contact, force=sources[index + 1].force)
    elif error == 'geom':
        ports = replace(ports, geom_bodies=ports.geom_bodies[::-1])
    else:
        first, second = sources[0].ends
        sources[0] = replace(sources[0], ends=(replace(first, model_reads=()), second))
    with pytest.raises(ValueError):
        validate_postconstraint_load_ports(model, replace(ports, sources=tuple(sources)))
