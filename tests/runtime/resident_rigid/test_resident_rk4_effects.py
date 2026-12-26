"""F0 sensor ownership and local derivative writes in the formal RK4 schedule."""

from dataclasses import replace
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import launcher, layout, loader, plan, step_extension
from neuron_sim.runtime.resident_rigid import resident_rk4_effects as effects
from neuron_sim.types import Binding, DisableBit

SUBTREE = {'subtree_linvel', 'subtree_angmom'}
POST = {'cacc', 'cfrc_int', 'cfrc_ext'}
PROTECTED = SUBTREE | POST | {'sensordata'}
FILTER = '<general joint="j" dyntype="filter" dynprm=".1" gainprm="3" biastype="affine" biasprm="0 -3 0"/>'
MIXED = '<clock/><subtreelinvel body="arm"/><accelerometer site="tip"/>'


def _model(sensors='', *, flags='', actuator='', joint='hinge', solver='Newton', limit='', floor=''):
    source = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option integrator="RK4" solver="{solver}" timestep=".125"><flag {flags}/></option>
      <worldbody>{floor}<body name="arm">
        <joint name="j" type="{joint}" {limit}/><geom size=".1" mass="1"/><site name="tip" pos="1 0 0"/>
      </body></worldbody>
      <actuator>{actuator}</actuator><sensor>{sensors}</sensor>
    </mujoco>''')
    return loader.put_model(source).cast(np.float32)


@pytest.mark.simulator
@pytest.mark.parametrize('sensors,flags,support', [
    ('', '', set()),
    ('<clock/>', '', set()),
    ('<framepos objtype="site" objname="tip"/><gyro site="tip"/>', '', set()),
    ('<subtreeangmom body="arm"/>', '', SUBTREE),
    ('<accelerometer site="tip"/>', '', POST),
    (MIXED, '', SUBTREE | POST),
    (MIXED, 'sensor="disable"', set()),
])
def test_sensor_sources(sensors, flags, support):
    model = _model(sensors, flags=flags)
    before = model.opt.disableflags
    result = effects.build(model)
    effects.validate(model, result)
    assert model.opt.disableflags == before
    assert [stage.index for stage in result.stages] == [0, 1, 2, 3]
    public = {'sensordata'} if sensors and not flags else set()
    assert result.initial == support | public
    assert result.stages[0].publish == public
    assert result.stages[0].observations == result.initial
    assert result.commit == {'qpos', 'qvel', 'time', 'act', 'qacc', 'qacc_warmstart'}
    assert {'site_xpos', 'site_xmat', 'cvel', 'qacc_smooth', 'flags'} <= result.last
    assert not result.last & (PROTECTED | result.commit)
    for stage in result.stages:
        assert stage.forbidden == layout.table(model).keys() - stage.publish
        assert not stage.required & (PROTECTED | stage.diagnostics)
        if stage.index or not public:
            assert not (stage.reads | stage.writes) & PROTECTED
            assert not stage.publish and not stage.observations
            assert all(step.group != 'sensors' for step in stage.steps)


@pytest.mark.simulator
def test_contact_sensor_occurrences():
    model = _model('<contact data="found"/><contact data="linvel"/><contact data="force"/>',
                   floor='<geom type="plane" size="1 1 .1"/>')
    for stage in effects.build(model).stages:
        phases = [step.stage for step in stage.steps if step.name == 'sensor_contact']
        assert phases == ([] if stage.index else ['position', 'velocity', 'acceleration'])
        assert {'contact_dist', 'contact_geom', 'efc_J', 'qacc'} <= stage.required
        assert {'flags', 'overflow_count', 'solver_niter'} == stage.diagnostics
        assert stage.diagnostics <= stage.forbidden


@pytest.mark.simulator
@pytest.mark.parametrize('solver,flags,solve', [
    ('Newton', '', 'newton_islands'),
    ('Newton', 'island="disable" warmstart="disable"', 'solve_newton'),
    ('CG', 'island="disable"', 'solve_cg'),
    ('CG', 'constraint="disable"', None),
    ('CG', 'limit="disable"', None),
])
def test_derivative_chain(solver, flags, solve):
    model = _model('<clock/>', solver=solver, flags=flags, limit='range="-30 30"', actuator=FILTER)
    result = effects.build(model)
    assert result.external == {'ctrl', 'mocap_pos', 'mocap_quat', 'eq_active', 'qfrc_applied', 'xfrc_applied',
                               'qacc_warmstart'}
    assert {'act_dot', 'actuator_length', 'actuator_force'} <= result.last
    for stage in result.stages:
        assert {'qpos', 'qvel', 'act', 'ctrl', 'qfrc_applied', 'xfrc_applied', 'flags'} <= stage.inputs
        assert not stage.inputs & {'qacc', 'qacc_smooth', 'M', 'qLD', 'actuator_length'}
        assert {'qacc', 'qacc_smooth', 'qLD', 'qLDiagInv', 'qfrc_bias', 'qfrc_passive', 'qfrc_actuator',
                'act_dot', 'actuator_moment', 'actuator_length', 'actuator_velocity', 'M'} <= stage.required
        assert stage.required <= stage.writes
        assert not (result.external | result.commit - {'qacc'}) & stage.writes
        assert stage.bindings[-1].segment == 'check_state'
        if solve:
            assert stage.bindings[-2].segment == solve
            assert {'efc_J', 'efc_D', 'efc_aref', 'efc_active', 'qfrc_smooth'} <= stage.required
            assert 'qacc_warmstart' in stage.inputs
        else:
            copy, zero = stage.bindings[-3:-1]
            assert (copy.reads, copy.writes) == (('qacc_smooth',), ('qacc',))
            assert (zero.reads, zero.writes) == ((), ('qfrc_constraint',))
            assert 'qfrc_constraint' in stage.writes - stage.required
            assert stage.diagnostics == {'flags'}


@pytest.mark.simulator
@pytest.mark.parametrize('flags,project', [('', True), ('actuation="disable"', False)])
def test_projection_restores_only_initial_length(flags, project):
    result = effects.build(_model(joint='ball', actuator=FILTER, flags=flags))
    assert result.initial == ({'actuator_length'} if project else set())
    assert ('actuator_length' in result.last) != project
    for stage in result.stages:
        assert {'actuator_length', 'act_dot', 'qfrc_actuator'} <= stage.writes
        assert 'act_dot' in stage.required
        assert not stage.publish


@pytest.mark.simulator
def test_advance_state_is_not_forward_storage():
    spec = layout.FieldSpec('counter', (), 'int', 'advance', 'counter')
    item = plan.StepExtension(Binding('count_step', ('counter',), ('counter',)), 'advance', (spec,))
    result = effects.build(step_extension.with_extensions(_model(), item))
    assert 'counter' in result.external
    for stage in result.stages:
        assert 'counter' in stage.forbidden - stage.writes - stage.reads
        assert all(step.stage != 'integrate' for step in stage.steps)


@pytest.mark.simulator
@pytest.mark.parametrize('index', [1, 2, 3])
@pytest.mark.parametrize('attribute,field', [('publish', 'sensordata'), ('writes', 'cacc'), ('writes', 'ctrl'),
                                             ('writes', 'qacc_smooth'), ('required', 'act_dot'), ('reads', 'qvel')])
def test_reject_wrong_permissions(index, attribute, field):
    model = _model(MIXED, actuator=FILTER)
    result = effects.build(model)
    stages = list(result.stages)
    stage = stages[index]
    stages[index] = replace(stage, **{attribute: getattr(stage, attribute) ^ {field}})
    with pytest.raises(ValueError, match=f'F{index}: invalid {attribute}: .*{field}'):
        effects.validate(model, replace(result, stages=tuple(stages)))


@pytest.mark.simulator
def test_reject_wrong_exit_and_stage_count():
    model = _model('<clock/>')
    result = effects.build(model)
    with pytest.raises(ValueError, match='last'):
        effects.validate(model, replace(result, last=result.last | {'sensordata'}))
    with pytest.raises(ValueError, match='four'):
        effects.validate(model, replace(result, stages=result.stages[:-1]))
    with pytest.raises(ValueError, match='RK4'):
        effects.build(loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>')))


@pytest.mark.simulator
@pytest.mark.parametrize('nenv,disabled', [(1, True), (129, False)])
def test_real_forward_trace(nenv, disabled):
    from neuron_sim.rigid.integrators import rk4_plan as _rk4_plan
    from tests.support import kernel_contract_checks as _testing
    flags = 'constraint="disable"' + (' sensor="disable"' if disabled else '')
    model = _model('<clock/><jointvel joint="j"/>', flags=flags, solver='CG')
    result = effects.build(model)
    data = loader.make_data(model, nenv, np.float32)
    data.time[:] = np.arange(nenv, dtype=np.float32) + .25
    data.qvel[:] = .5
    data.sensordata[:] = -1
    trace, snapshots = [], []
    dispatch, bind = launcher.run_segment, _rk4_plan._bind

    def outer(current, batch, segment, *, device):
        if segment != 'integrate_rk4':
            trace.append(segment)
        return dispatch(current, batch, segment, device=device)

    def inner(leaf, batch, launch, **ports):
        if not leaf.segment.startswith('rk4_'):
            trace.append(leaf.segment)
        if leaf.segment == 'check_state':
            snapshots.append(batch)
        return bind(leaf, batch, launch, **ports)

    with (_testing.simulator_only(), patch.object(launcher, 'run_segment', outer),
          patch.object(_rk4_plan, '_bind', inner)):
        final = launcher.run_plan(model, data, device='sim')
    assert trace == [step.name for stage in result.stages for step in stage.steps if step.kind == 'segment']
    assert len(snapshots) == 3
    assert bool(model.opt.disableflags & DisableBit.SENSOR) == disabled
    for batch in (*snapshots, final):
        if disabled:
            np.testing.assert_array_equal(batch.sensordata, -1)
        else:
            np.testing.assert_array_equal(batch.sensordata[:, 0], data.time)
            np.testing.assert_array_equal(batch.sensordata[:, 1], data.qvel[:, 0])
    np.testing.assert_array_equal(final.site_xpos, snapshots[-1].site_xpos)
    np.testing.assert_array_equal(final.time, data.time + .125)


@pytest.mark.simulator
def test_render_chain_declares_no_state():
    """A declared render chain has no ``state``: it adds no RK4 state and its passes (whole-step outputs at the
    integrate stage) stay outside the forward stages, so the description equals the one without it."""
    from neuron_sim.render.core.raster import static as raster
    from neuron_sim.runtime.render_chain import RenderChain

    model = _model()
    plain = effects.build(model)
    chain = RenderChain((raster.BINDING,))
    with patch.object(plan, 'declarations', lambda m: (chain,)):
        described = effects.build(model)
    assert described == plain
