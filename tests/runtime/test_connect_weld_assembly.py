"""Compare disjoint connect and weld rows from one assembly call with MuJoCo C."""

import copy

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment


def _model():
    bodies = ''.join(f'<body name="{name}" pos="{index} 0 0"><freejoint name="{name}"/>'
                     '<inertial pos="0 0 0" mass="2" diaginertia=".5 .75 1"/></body>'
                     for index, name in enumerate(('link1', 'link2', 'weld1', 'weld2')))
    return mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody>{bodies}</worldbody><equality>
      <connect name="link" body1="link1" body2="link2" anchor=".25 .125 0"/>
      <weld name="seam" body1="weld1" body2="weld2" torquescale=".75" solref="-64 -4"/>
    </equality></mujoco>''')


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('connect,weld,perturb', [(True, False, False), (False, True, False),
                                                 (True, True, False), (True, True, True)],
                         ids=['connect', 'weld', 'both', 'weld-perturbed'])
def test_assembly(monkeypatch, dtype, connect, weld, perturb):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm = _model()
    model = loader.put_model(mjm).cast(dtype)
    source = mujoco.MjData(mjm)
    source.eq_active[:] = [connect, weld]
    source.joint('link1').qpos[:3] += [.125, -.25, .0625]
    source.joint('weld2').qpos[3:] = [.8, 0, .6, 0]
    source.qvel[:] = np.arange(mjm.nv) / 16
    sources = [source]
    if perturb:
        changed = copy.copy(source)
        changed.joint('weld2').qpos[3:] = [.8, .6, 0, 0]
        sources.append(changed)

    prepared = testing.staged(mjm, sources, 'mj_fwdKinematics', 'mj_makeM', 'mj_factorM')
    assert all(state.ncon == state.nefc == 0 for state in prepared)
    data = loader.put_data(mjm, prepared, model, dtype)
    assert not data.efc_active.any()
    segment = 'constraint_assemble'
    result = run_segment(model, data, segment, device='reference')

    solved = testing.staged(mjm, prepared, 'mj_makeConstraint', 'mj_projectConstraint', 'mj_referenceConstraint')
    reference = [mjref.efc(mjm, state) for state in solved]
    link_id, seam_id = mjm.equality('link').id, mjm.equality('seam').id
    for rows in reference:
        np.testing.assert_array_equal(rows['id'], [link_id] * (3 * connect) + [seam_id] * (6 * weld))
    checks = metrics.match_rows(mjm, reference, [()] * len(solved), loader.get_data(model, result), None,
                                segment, metrics.Tolerances.load(), np.dtype(dtype).name, dtype,
                                fields=('J', 'pos', 'D', 'aref'))
    for check in checks:
        assert check.ok, check.line()
    if perturb:
        link = result.efc_active[0] & (result.efc_id[0] == link_id)
        for field in ('efc_J', 'efc_pos', 'efc_D', 'efc_aref'):
            values = getattr(result, field)
            np.testing.assert_array_equal(values[0, link], values[1, link])
        angular = np.flatnonzero(result.efc_active[0] & (result.efc_id[0] == seam_id))[3:]
        assert np.any(result.efc_J[0, angular] != result.efc_J[1, angular])
        assert np.any(result.efc_aref[0, angular] != result.efc_aref[1, angular])
