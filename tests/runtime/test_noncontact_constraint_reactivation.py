"""Compare reused non-contact assembly buffers with independent MuJoCo frames."""

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import layout, loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.runtime.layout_constraint import make_constraint_layout

XML = '''<mujoco>
  <option jacobian="dense"/>
  <default><geom size=".25" mass="2" contype="0" conaffinity="0"/></default>
  <worldbody>
    <body name="link"><freejoint/><geom/></body>
    <body>
      <joint name="pull" type="slide" axis="1 0 0"/>
      <joint name="stop" type="slide" axis="0 1 0" range="-.5 .5" margin=".0625"
             solreflimit="-96 -8" solimplimit=".625 .875 1"/><geom/>
    </body>
  </worldbody>
  <tendon>
    <fixed name="return"><joint joint="stop" coef=".5"/></fixed>
    <fixed name="cable" range="-1 1" margin=".125" solreflimit="-80 -12" solimplimit=".5 .875 1">
      <joint joint="pull" coef="-2"/>
    </fixed>
  </tendon>
  <equality>
    <tendon name="t" tendon1="cable" tendon2="return" polycoef=".25 -1 .5 0 0" solref="-32 -4"/>
    <connect name="c" body1="link" anchor=".125 .25 0" solref="-48 -3"/>
    <joint name="j" joint1="stop" joint2="pull" polycoef="-.5 .75 -.25 0 0" solref="-16 -2"/>
    <weld name="w" body1="link" torquescale=".75" solref="-64 -5"/>
  </equality>
</mujoco>'''

INPUTS = ('qpos', 'qvel', 'eq_active', 'xpos', 'xmat', 'xquat', 'cdof', 'subtree_com', 'ten_length', 'ten_J')
FIELDS = ('efc_type', 'efc_id', 'efc_J', 'efc_pos', 'efc_margin', 'efc_frictionloss', 'efc_D', 'efc_aref')


@pytest.fixture(scope='module', params=(np.float64, np.float32))
def assembly(request):
    mjm = mujoco.MjModel.from_xml_string(XML)
    model = loader.put_model(mjm).cast(request.param)
    return mjm, model, request.param


def _source(mjm, frame, role, switches):
    equalities, joint, tendon = switches
    state = mujoco.MjData(mjm)
    state.eq_active[:] = [mjm.equality(index).name in equalities for index in range(mjm.neq)]
    state.qpos[:3] = (.125 + frame / 16, -.25, .375 + role / 8)
    if frame == 2:
        state.qpos[3:7] = (.5, -.5, .5, .5)
    state.qpos[-2:] = (.75 * tendon if tendon else .125, .625 * joint if joint else -.25)
    state.qvel[:] = (np.arange(mjm.nv) + 1 + role) * (1, 2, -1)[frame] / 16
    return state


def _update_inputs(mjm, model, data, prepared):
    specs = layout.table(model)
    for name in INPUTS:
        read = specs[name].put
        for env, source in enumerate(prepared):
            getattr(data, name)[env] = read(mjm, source, model) if callable(read) else getattr(source, read)


def _check(mjm, model, result, env, ref):
    assert ref.ncon == ref.nf == 0
    active = layout.table(model)['efc_active'].put(mjm, ref, model)
    np.testing.assert_array_equal(result.efc_active[env], active)
    assert active.sum() == ref.nefc
    if not ref.nefc:
        return

    fixed = make_constraint_layout(model)
    slots = np.flatnonzero(active)
    rows = np.argsort([fixed.starts[key] for key in zip(ref.efc_type, ref.efc_id, strict=True)], kind='stable')
    got = {name: getattr(result, name)[env, slots] for name in FIELDS}
    got['efc_vel'] = got['efc_J'] @ result.qvel[env]
    want = {name: getattr(ref, name)[rows] for name in (*FIELDS, 'efc_vel') if name != 'efc_J'}
    want['efc_J'] = ref.efc_J.reshape(ref.nefc, mjm.nv)[rows]
    testing.assert_fields(got, want, 'constraint_assemble', 'constraints', result.dtype)


@pytest.mark.parametrize('target', [0, 1], ids=['first', 'second'])
@pytest.mark.parametrize('restore', [
    ('ct', 0, 0), ('', -1, 0), ('', 0, -1), ('', -1, -1), ('wj', -1, 0), ('tc', 0, -1), ('j', 1, 1),
], ids=['equalities', 'joint', 'tendon', 'limits', 'weld-joint', 'connect-tendon', 'mixed'])
def test_reactivation(assembly, target, restore):
    mjm, model, dtype = assembly
    sequence = [('cwjt', 1, 1), ('', 0, 0), restore]
    companion = [('w', 0, -1), ('cj', -1, 1), ('t', 0, 0)]
    for frame, pair in enumerate(zip(sequence, companion, strict=True)):
        sources = [_source(mjm, frame, role, switches) for role, switches in enumerate(pair)]
        if target:
            sources.reverse()
        prepared = testing.staged(mjm, sources, 'mj_fwdKinematics', 'mj_makeM', 'mj_factorM', 'mj_collision')
        assert all(state.nefc == state.ncon == 0 for state in prepared)
        refs = testing.staged(mjm, sources, 'mj_fwdPosition', 'mj_referenceConstraint')
        assert refs[1 - target].nefc > 0
        equalities, joint, tendon = sequence[frame]
        widths = {'c': 3, 'w': 6, 'j': 1, 't': 1}
        assert refs[target].ne == sum(widths[name] for name in equalities)
        assert refs[target].nefc == refs[target].ne + bool(joint) + bool(tendon)
        if frame == 0:
            data = loader.put_data(mjm, prepared, model, dtype)
        else:
            _update_inputs(mjm, model, data, prepared)
        data = run_segment(model, data, 'constraint_assemble', device='reference')
        assert data.dtype == dtype
        if frame == 2:
            fresh = loader.put_data(mjm, prepared, model, dtype)
            clean = run_segment(model, fresh, 'constraint_assemble', device='reference')
            assert clean.dtype == dtype
            for env, ref in enumerate(refs):
                _check(mjm, model, clean, env, ref)
        for env, ref in enumerate(refs):
            _check(mjm, model, data, env, ref)
