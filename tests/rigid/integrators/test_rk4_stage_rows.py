import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.rigid.integrators.rk4_stage_state import reference as _rk4_stage_state


def _geometry(model, state):
    state = run_segment(model, state, 'kinematics', device='reference')
    return run_segment(model, state, 'com_pos', device='reference')


def _rows(model, geometry):
    contacts = run_segment(model, geometry, 'contact_assemble', device='reference')
    return run_segment(model, contacts, 'constraint_assemble', device='reference')


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('height', 'speed', 'initial_count'), [(.31, -1, 0), (.19, 1, 1)],
                         ids=['enter', 'leave'])
def test_stage_contact_rows(dtype, height, speed, initial_count):
    from tests.support.mujoco_reference import metrics
    from tests.support.mujoco_reference import mjref

    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option timestep=".25" cone="pyramidal"/>
      <worldbody><geom type="plane" size="1 1 .125" quat=".5 .5 .5 .5"/>
        <body><freejoint/><geom type="sphere" size=".25"/></body>
      </worldbody></mujoco>''')
    model = loader.put_model(mjm).cast(dtype)
    source = mujoco.MjData(mjm)
    source.qpos[0] = dtype(height)
    source.qvel[0] = speed
    initial = loader.put_data(mjm, [source], model, dtype)
    first = _rows(model, _geometry(model, initial))
    assert first.ncon[0] == initial_count
    derivatives = [(first.qvel, np.zeros_like(first.qacc), np.zeros_like(first.act_dot))]
    stage = _rk4_stage_state.run(model, first, derivatives, stage=1)
    geometry = _geometry(model, stage)
    rows = _rows(model, geometry)

    reference = mujoco.MjData(mjm)
    reference.qpos[:] = stage.qpos[0]
    reference.qvel[:] = stage.qvel[0]
    mujoco.mj_fwdPosition(mjm, reference)
    assert reference.ncon == 1 - initial_count
    assert (reference.nefc > 0) == bool(reference.ncon)
    assert np.count_nonzero(rows.efc_active) == reference.nefc

    contacts = [mjref.contacts(mjm, reference)]
    got = loader.get_data(model, rows)
    tolerances = metrics.Tolerances.load()
    level = np.dtype(dtype).name
    matched = metrics.match_contacts(mjm, contacts, got, 'contact_assemble', tolerances, level, dtype)
    checks = metrics.match_rows(mjm, [mjref.efc(mjm, reference)], contacts, got, matched,
                                'constraint_assemble', tolerances, level, dtype, fields=('J',))
    for check in [*matched.results, *checks]:
        assert check.ok, check.line()

    stale = run_segment(model, geometry, 'constraint_assemble', device='reference')
    assert np.count_nonzero(stale.efc_active) != reference.nefc
