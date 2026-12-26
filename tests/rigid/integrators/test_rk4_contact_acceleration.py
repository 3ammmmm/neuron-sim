import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from tests.support import fixtures as testing
from neuron_sim.runtime.launcher import run_segment
from neuron_sim.rigid.integrators.rk4_stage_state import reference as _rk4_stage_state
from tests.rigid.integrators.test_rk4_stage_rows import _geometry, _rows


def _assembled(model, state):
    state = _geometry(model, state)
    for segment in ('crb', 'factor_m', 'com_vel', 'passive', 'rne', 'acceleration'):
        state = run_segment(model, state, segment, device='reference')
    return _rows(model, state)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('mode', ['training', 'validation'])
@pytest.mark.parametrize(('height', 'speed', 'initial_count'), [(.31, -1, 0), (.19, 1, 1)], ids=['enter', 'leave'])
def test_stage_contact_acceleration(monkeypatch, dtype, mode, height, speed, initial_count):
    from tests.support.mujoco_reference import mjref
    from tests.support.mujoco_reference import segments

    cg = segments.get('solve_cg')
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><option timestep=".25" gravity="-8 0 0" cone="pyramidal"/>
      <worldbody><geom type="plane" size="1 1 .125" quat=".5 .5 .5 .5"/>
        <body><joint type="free" damping="1"/><geom type="sphere" size=".25" mass="1"/></body>
      </worldbody></mujoco>''')
    mjm = mjref.with_options(mjm, {**cg.opt, **cg.variants[mode]})
    model = loader.put_model(mjm).cast(dtype)
    source = mujoco.MjData(mjm)
    source.qpos[0] = dtype(height)
    source.qvel[0] = speed
    first = _assembled(model, loader.put_data(mjm, [source], model, dtype))
    assert first.ncon[0] == initial_count
    stage = _rk4_stage_state.run(model, first, [(first.qvel, first.qacc_smooth, first.act_dot)], stage=1)
    current = _assembled(model, stage)
    assert np.any(current.qfrc_smooth != first.qfrc_smooth)

    reference = mujoco.MjData(mjm)
    reference.qpos[:] = stage.qpos[0]
    reference.qvel[:] = stage.qvel[0]
    mujoco.mj_forward(mjm, reference)
    assert current.ncon[0] == reference.ncon == 1 - initial_count
    assert np.count_nonzero(current.efc_active) == reference.nefc
    assert bool(np.any(reference.qfrc_constraint)) == bool(reference.ncon)
    expected = {name: getattr(reference, name)[None, :] for name in cg.writes}

    def check(result):
        testing.assert_fields(vars(result), expected, f'{cg.name}@{mode}', dtype=dtype)
        assert np.any(result.qfrc_constraint) == np.any(reference.qfrc_constraint), 'contact force activity'

    check(run_segment(model, current, cg.name, device='reference'))
    previous_rows = {name: value for name, value in vars(first).items() if name.startswith('efc_')}
    stale = run_segment(model, current.replace(**previous_rows), cg.name, device='reference')
    with pytest.raises(AssertionError, match=r'^(qacc:|qfrc_constraint:|contact force activity)'):
        check(stale)
