"""Check a pure couple across two resident postconstraint launches on trn2."""

import hashlib

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.loader import put_data, put_model

pytestmark = pytest.mark.chip

CASES = ('couple', 'coincident', 'no_contact', 'no_connect')
PARTS = {'moment': slice(0, 3), 'force': slice(3, 6)}
TIP, PARENT = 2, 1
XML = '''<mujoco><option cone="elliptic" gravity="0 0 0"/>
  <default><geom contype="0" conaffinity="0" mass="1"/></default>
  <worldbody><geom name="floor" type="plane" size="2 2 .125"/>
    <body pos="-.5 0 .1875"><freejoint/><geom size=".125"/>
      <body name="tip" pos=".5 0 0"><joint/><geom name="ball" size=".25"/></body>
    </body>
  </worldbody><contact><pair geom1="floor" geom2="ball" condim="6"/></contact>
  <equality><connect body1="tip" anchor=".25 .125 0"/></equality></mujoco>'''


def inputs():
    from neuron_sim.solver.postconstraint import postconstraint_contact_equality as _postconstraint_contact_equality

    scene = mujoco.MjModel.from_xml_string(XML)
    model = put_model(scene).cast(np.float32)
    state = mujoco.MjData(scene)
    mujoco.mj_forward(scene, state)
    data = put_data(scene, [state], model, np.float32)
    assert state.ncon == 1 and state.ne == 3 and state.nefc == 9
    np.testing.assert_array_equal(make_constraint_layout(model).contact_efc_address, [3])
    np.testing.assert_array_equal(model.geom_bodyid[data.contact_geom[0, 0]], [0, TIP])
    assert model.eq_obj1id[0] == TIP and model.eq_obj2id[0] == 0
    assert model.body_parentid[TIP] == model.body_rootid[TIP] == PARENT
    assert not data.cvel.any() and not data.cacc.any()
    anchor = state.xpos[TIP] + state.xmat[TIP].reshape(3, 3) @ scene.eq_data[0, :3]
    lanes = np.arange(129)
    mode = lanes % len(CASES)
    scale = (1 + lanes // len(CASES)).astype(np.float32)
    fields = {name: np.repeat(getattr(data, name), len(lanes), axis=0)
              for name in _postconstraint_contact_equality.BINDING.reads + ('cinert', 'cvel', 'cacc')
              if name != 'local_force'}
    fields['contact_pos'][mode == 1, 0] = anchor
    fields['local_force'] = scale[:, None, None] * np.array([8, -2, 3, 0, 0, 0], np.float32)
    fields['efc_force'].fill(0)
    fields['efc_force'][:, :3] = scale[:, None] * [3, 2, -8]
    fields['efc_active'][mode == 2, 3:] = False
    fields['efc_active'][mode == 3, :3] = False
    fields['efc_force'][mode == 3, :3] = 0
    return model, fields, anchor


def reference(fields, anchor):
    center = fields['subtree_com'][:, PARENT].astype(np.float64)
    local = fields['local_force'][:, 0].astype(np.float64)
    np.testing.assert_array_equal(local[:, 3:], 0)
    frame = fields['contact_frame'][:, 0]
    contact = np.einsum('ni,nij->nj', local[:, :3], frame)
    contact[~fields['efc_active'][:, 3]] = 0
    connect = fields['efc_force'][:, :3].astype(np.float64)
    moment = np.cross(fields['contact_pos'][:, 0] - center, contact) + np.cross(anchor - center, connect)
    external = np.zeros_like(fields['cvel'])
    external[:, TIP] = np.column_stack((moment, contact + connect))
    internal = np.broadcast_to(-external[:, TIP:TIP + 1], external.shape).copy()
    return {'cfrc_ext': external, 'cfrc_int': internal}


def chip(model, kernels, fields, size):
    from neuron_sim.runtime import conv as _conv, device as _device

    state = _device.DeviceData(size, np.float32, {}, {}, {})
    rows = [min(128, size - start) for start in range(0, size, 128)]
    for name, values in fields.items():
        state.tensors[name] = []
        for start in range(0, size, 128):
            indices = np.arange(start, start + 128)
            indices[indices >= size] = 0
            state.tensors[name].append(_device._upload_batch(values[indices], name, None))
    for kernel in kernels:
        name, = kernel.writes
        state.fields[name] = ((model.nbody, 6), np.dtype(np.float32))
        state.tensors[name] = [None] * len(rows)
    launches = []
    transfers = {'uploads': 0, 'bytes_in': 0}
    for kernel in kernels:
        assert kernel.sbuf_peak <= _conv.CAPACITY
        _device._launch(model, state, kernel, launches, transfers)
    assert not any(transfers.values())
    assert [(item['executed'], item['kernel'], item['nenv']) for item in launches] == [
        ('chip', kernel.segment, count) for kernel in kernels for count in rows]
    return {name: _device.read_field(state, name) for name in state.fields}, launches


def check(name, actual, expected):
    from tests.support import kernel_contract_checks as _testing

    errors = {}
    for part, cols in PARTS.items():
        got, want = actual[..., cols], expected[..., cols]
        assert np.isfinite(got).all()
        _testing.assert_kernel_fields('rne_postconstraint', '*', {name: got}, {name: want})
        np.testing.assert_array_equal(got, want, err_msg=f'{name} {part}')
        errors[part] = float(np.abs(got - want).max())
    return errors


def replay():
    from neuron_sim.solver.postconstraint import (
        postconstraint_contact_equality as _postconstraint_contact_equality,
        postconstraint_internal_tree as _postconstraint_internal_tree,
    )

    model, fields, anchor = inputs()
    kernels = _postconstraint_contact_equality.build(model), _postconstraint_internal_tree.build(model)
    expected = reference(fields, anchor)
    runs = {}
    for size in (1, 7, 129):
        actual, launches = chip(model, kernels, fields, size)
        errors = {name: check(name, actual[name], want[:size]) for name, want in expected.items()}
        runs[str(size)] = dict(executed=launches[0]['executed'], launches=len(launches),
                               batch_rows=[item['nenv'] for item in launches if item['kernel'] == kernels[0].segment],
                               max_abs=errors)
    report = dict(source='MuJoCo mj_forward + put_data; fixed pose, prescribed loads, zero cvel/cacc',
                  xml_sha256=hashlib.sha256(XML.encode()).hexdigest(),
                  lane_rule='case = lane % 4; load scale = 1 + lane // 4', cases=list(CASES),
                  contact_pos=fields['contact_pos'][0, 0].tolist(), connect_anchor=anchor.tolist(),
                  local_force=fields['local_force'][0, 0].tolist(), connect_rows=fields['efc_force'][0, :3].tolist(),
                  root_com=fields['subtree_com'][0, PARENT].tolist(), frame=fields['contact_frame'][0, 0].tolist(),
                  kernels={kernel.segment: dict(sbuf_peak=kernel.sbuf_peak, instructions=kernel.instructions)
                           for kernel in kernels}, runs=runs,
                  tip_external={case: actual['cfrc_ext'][index, TIP].tolist() for index, case in enumerate(CASES)})
    return actual, expected, report


@pytest.fixture(scope='module')
def results():
    return replay()


@pytest.mark.parametrize('case', CASES)
def test_workpoint(results, case):
    actual, _, _ = results
    lanes = slice(CASES.index(case), None, len(CASES))
    tip = actual['cfrc_ext'][lanes, TIP]
    if case in ('couple', 'coincident'):
        np.testing.assert_array_equal(tip[:, 3:], 0)
    else:
        assert np.all(np.any(tip[:, 3:], axis=1))
    if case == 'coincident':
        np.testing.assert_array_equal(tip[:, :3], 0)
    else:
        assert np.all(np.any(tip[:, :3], axis=1))
    for body in (TIP, PARENT, 0):
        np.testing.assert_array_equal(actual['cfrc_int'][lanes, body], -tip)


def test_superposition(results):
    actual, _, _ = results
    for values in actual.values():
        np.testing.assert_array_equal(values[:-1:4], values[2::4] + values[3::4])
        np.testing.assert_array_equal(values[-1], 33 * values[0])


@pytest.mark.parametrize(('name', 'body'), [('cfrc_ext', TIP), ('cfrc_int', TIP), ('cfrc_int', PARENT)])
def test_reject_dropped_couple(results, name, body):
    actual, expected, _ = results
    faulty = actual[name].copy()
    zero_force = np.all(faulty[:, body, 3:] == 0, axis=1)
    faulty[zero_force, body, :3] = 0
    np.testing.assert_array_equal(faulty[..., 3:], expected[name][..., 3:])
    with pytest.raises(AssertionError, match=f'{name} moment'):
        check(name, faulty, expected[name])
