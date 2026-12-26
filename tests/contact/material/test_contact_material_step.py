"""Material selection and normal restitution for assembled contacts: the kernel on synthetic slots without
collision detection, and the reference against independent C contact records, point Jacobians and scalar bounce laws.
"""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from neuron_sim import ops
from neuron_sim.contact.core.contact_assemble import reference as contact_assemble
from neuron_sim.contact.material.contact_material_step import reference
from neuron_sim.contact.material.contact_material_step import reference as contact_material_step
from neuron_sim.contact.material.contact_material_step import static as contract
from neuron_sim.runtime import launcher, loader
from neuron_sim.runtime.layout_contact import make_contact_layout
from tests.support import fixtures as testing

KERNEL_RULES = ('min', 'max', 'product', 'mean')
DTYPES = pytest.mark.parametrize('dtype', [np.float32, np.float64])
FIELDS = ('dim', 'includemargin', 'friction', 'solref', 'solreffriction', 'solimp')
REFERENCE_RULES = {'min': min, 'max': max, 'mean': lambda left, right: (left + right) / 2,
                   'product': lambda left, right: left * right}


def _model(explicit=True, capped=False):
    limit = '<custom><numeric name="max_contact_points" data="3"/></custom>' if capped else ''
    pairs = '''<contact><pair geom1="first" geom2="third"/>
        <pair geom1="second" geom2="fourth"/></contact>''' if explicit else ''
    xml = f'''<mujoco>{limit}<default><geom size=".1"/></default><worldbody>
        <body><freejoint/><geom name="first" priority="2"/></body>
        <body><freejoint/><geom name="second" priority="2"/></body>
        <body><freejoint/><geom name="third" priority="3"/></body>
        <body><freejoint/><inertial mass="1" pos="0 0 0" diaginertia="1 1 1"/>
          <body><joint/><geom name="fourth" priority="1"/></body></body>
        </worldbody>{pairs}</mujoco>'''
    return loader.put_model(mujoco.MjModel.from_xml_string(xml))


def _inputs(model, count, override, seed):
    layout = make_contact_layout(model)
    data = loader.make_data(model, count, np.float32)
    rng = np.random.default_rng(seed)
    env, slot = np.indices(data.contact_cand.shape)
    candidate = (env + slot) % layout.ncand
    pairs = contract.candidate_pairs(model)[candidate]
    data.contact_cand[:] = candidate
    data.contact_geom[:] = layout.pair_geom[pairs]
    reverse = (env + 2 * slot) % 3 == 1
    data.contact_geom[reverse] = data.contact_geom[reverse][:, ::-1]
    data.contact_dim[:] = layout.pair_dim[pairs]
    for name in ('contact_pos', 'cvel', 'subtree_com', *contract.PARAMS[1:]):
        values = getattr(data, name)
        values[:] = rng.uniform(-1, 1, values.shape)
    data.contact_frame[..., 0, :] = [.6, 0., .8]
    data.contact_frame[reverse] *= -1
    data.contact_dist[:] = data.contact_includemargin - .125
    absent = (env % 7 == 3) | ((env % 4 == 2) & (slot == 0))
    excluded = (env % 5 == 1) & (slot == 1)
    data.contact_dist[excluded] = data.contact_includemargin[excluded]
    data.contact_cand[absent] = -1
    data.contact_geom[absent | excluded] = [999, -37]
    for name in ('contact_pos', 'contact_frame', *contract.PARAMS[2:]):
        getattr(data, name)[absent | excluded] = np.nan
    materials = rng.uniform(.02, .85, (count, model.ngeom, 2)).astype(np.float32)
    overrides = rng.uniform(.05, .95, (count, model.npair, 2)).astype(np.float32) if override else None
    if override:
        overrides[0, 0] = [0., 0.]
        overrides[0, 1] = [1., .125]
    return data, dict(geom_material=materials, pair_override=overrides, enabled=(env + slot) % 4 != 2)


def _compare(actual, expected):
    assert tuple(actual) == tuple(expected) == contract.BINDING.writes
    for name, value in expected.items():
        result = actual[name]
        assert result.shape == value.shape and result.dtype == value.dtype
        if name not in ('normal_velocity', 'restitution_target'):
            np.testing.assert_array_equal(result, value, err_msg=name)
            continue
        error = np.abs(result.astype(float) - value)
        bound = 16 * np.finfo(np.float32).eps * (1 + np.abs(value.astype(float)))
        assert (error <= bound).all(), name
        assert (result[value == 0] == 0).all()


def _execute(model, data, options, rule, group, compiled, tmp_path, monkeypatch):
    from neuron_sim.contact.material.contact_material_step import kernel as device
    from neuron_sim.runtime import conv as _conv
    from tests.support import kernel_contract_checks as _testing

    expected = reference.run(model, data, restitution_rule=rule, **options)
    assert device.BINDING is contract.BINDING
    if not compiled:
        with _testing.simulator_only():
            actual = device.run(model, data, restitution_rule=rule, G=group, **options)
    else:
        from tests.support.compiled import compile_trn2

        program = device.build(model, group, restitution_rule=rule)
        assert isinstance(program, _conv.Kernel) and program.sbuf_peak <= _conv.CAPACITY
        bound = device.bind(model, data, **options)
        chunks = {name: [] for name in program.writes}
        for batch, inputs in enumerate(program.batches(bound)):
            folder = tmp_path / str(batch)
            folder.mkdir()
            neff, outputs = compile_trn2(program.function, *inputs, artifacts_dir=str(folder), simulate_compiled=True)
            size = Path(neff).stat().st_size
            assert size > 0
            for name, value in zip(program.writes, outputs, strict=True):
                host = getattr(bound, name)
                assert value.dtype == (np.int32 if host.dtype == np.bool_ else host.dtype)
                if name == 'active':
                    assert ((value == 0) | (value == 1)).all()
                chunks[name].append(value.reshape(128 * group, *host.shape[1:]).astype(host.dtype, copy=False))
        actual = {name: np.concatenate(parts)[:data.nenv] for name, parts in chunks.items()}
    _compare(actual, expected)
    return actual


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
@pytest.mark.parametrize('rule', KERNEL_RULES)
@pytest.mark.parametrize('count,group,explicit,override', [(1, 1, False, False), (7, 2, True, False),
                                                          (129, 1, True, True)])
def test_mixed_slots(count, group, explicit, override, rule, compiled, tmp_path, monkeypatch):
    model = _model(explicit, capped=override)
    data, options = _inputs(model, count, override, 103 + count)
    result = _execute(model, data, options, rule, group, compiled, tmp_path, monkeypatch)
    assert result['active'][0].all()
    if count > 1:
        assert not result['active'][3].any()
        assert (result['restitution_target'] > 0).any()
        assert (result['restitution_target'][~options['enabled']] == 0).all()
    if override:
        assert result['pair_id'][0, 1] == result['pair_id'][1, 0] == 1
        assert result['restitution'][0, 1] != result['restitution'][1, 0]
        assert result['active'][128].any()


@pytest.mark.parametrize('compiled', [pytest.param(False, marks=pytest.mark.simulator),
                                      pytest.param(True, marks=pytest.mark.compiled)], ids=['nki', 'trn2'])
def test_closing_to_separating(compiled, tmp_path, monkeypatch):
    model = _model()
    data = loader.make_data(model, 131, np.float32)
    layout = make_contact_layout(model)
    index = next(index for index, pair in enumerate(layout.pair_geom) if set(pair) == {0, 1})
    data.contact_cand[:, 0] = np.flatnonzero(contract.candidate_pairs(model) == index)[0]
    data.contact_geom[:, 0] = [0, 1]
    data.contact_frame[:, 0, 0, 0] = 1
    data.contact_dist[:, 0] = -.25
    data.contact_pos[:, 0, 1] = 2
    data.contact_dim[:, 0] = 3
    first, second = model.geom_bodyid[:2]
    data.cvel[:, first, 3] = 1
    data.cvel[:, second, 2] = .5
    data.cvel[:, second, 3] = np.arange(131) / 64
    data.subtree_com[:, second, 1] = .0625
    options = dict(geom_material=[[.25, .125], [.75, .25], [0, 0], [0, 0]], enabled=True)
    result = _execute(model, data, options, 'mean', 1, compiled, tmp_path, monkeypatch)
    speed = np.arange(131) / 64 - 1.96875
    np.testing.assert_array_equal(result['normal_velocity'][:, 0], speed)
    np.testing.assert_array_equal(result['restitution_target'][:, 0], np.where(speed < -.25, -.5 * speed, 0.))


@pytest.mark.simulator
def test_nki_identity_and_binding():
    from neuron_sim.contact.material.contact_material_step import kernel as device

    model = _model()
    data, options = _inputs(model, 7, True, 43)
    with pytest.raises(ValueError, match='contact_geom'):
        device.run(model, data.replace(contact_geom=data.contact_geom[:, ::-1]), restitution_rule='min', **options)
    with pytest.raises(ValueError, match='material table'):
        device.bind(model, data, geom_material=np.zeros((3, 2)))
    with pytest.raises(ValueError, match='threshold'):
        device.bind(model, data, geom_material=np.full((4, 2), np.nan))
    assert device.build(model) is device.build(model)
    assert device.build(model, restitution_rule='max') is not device.build(model)


@pytest.mark.simulator
def test_nki_reused_launcher():
    from neuron_sim.contact.material.contact_material_step import kernel as device
    from tests.support import kernel_contract_checks as _testing

    model = _model(capped=True)
    for seed, override in ((12, True), (95, False)):
        data, options = _inputs(model, 129, override, seed)
        expected = reference.run(model, data, restitution_rule='mean', **options)
        with _testing.simulator_only():
            result = launcher.run_segment(model, device.bind(model, data, **options),
                                          contract.BINDING.segment, device='sim')
        info = launcher.last_run()
        assert info['kernel_module'] == ops.label('contact_material_step', 'kernel') and info['executed'] == 'simulator'
        assert info['instructions'] == {name: count * 2 for name, count in device.build(model).instructions.items()}
        _compare({name: getattr(result, name) for name in contract.BINDING.writes}, expected)


@pytest.mark.simulator
def test_nki_empty_layout():
    from neuron_sim.contact.material.contact_material_step import kernel as device

    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    data = loader.make_data(model, 7, np.float32)
    options = dict(geom_material=np.empty((0, 2)), restitution_rule='product')
    _compare(device.run(model, data, **options), reference.run(model, data, **options))
    assert device.build(model).steps == ()


def _scene(dtype, cap=0, explicit=True):
    limit = f'<custom><numeric name="max_contact_points" data="{cap}"/></custom>' if cap else ''
    pairs = '''<contact><pair geom1="floor" geom2="ball3" friction=".6 .4 .2 .1 .05"
               solref=".025 .7" solreffriction=".04 .5" solimp=".6 .9 .01 .4 3" margin=".01"/>
               <pair geom1="ball4" geom2="floor" friction=".8 .7 .3 .2 .1"/></contact>''' if explicit else ''
    bodies = ''.join(f'''<body pos="{index} 0 .1"><freejoint/>
        <inertial pos=".0625 0 0" mass="1" diaginertia="1 1 1"/>
        <geom name="ball{index}" size=".125" contype="2" conaffinity="1" priority="{priority}"
              friction=".{index} .03 .006" solref=".015 .8" solimp=".5 .8 .004 .6 2"/></body>'''
                     for index, priority in enumerate((1, 0, 2, 1, 0), 1))
    mjm = mujoco.MjModel.from_xml_string(f'''<mujoco>{limit}<option fricmix="geometric" solmix="series"/>
        <worldbody><geom type="plane" name="floor" size="8 8 .1" priority="1" contype="1" conaffinity="2"
        friction=".9 .05 .002" margin=".005"/>{bodies}</worldbody>{pairs}</mujoco>''')
    for prefix in ('geom', 'pair'):
        for field in ('margin', 'friction', 'solref', 'solimp', 'size', 'solreffriction'):
            values = getattr(mjm, f'{prefix}_{field}', None)
            if values is not None:
                values[:] = values.astype(dtype)
    return mjm


def _frame(mjm, dtype, heights, speed=-1.3):
    states = []
    for row in heights:
        state = mujoco.MjData(mjm)
        state.qpos[2::7] = np.asarray(row, dtype)
        state.qvel[2::6] = dtype(speed)
        state.qvel[4::6] = dtype(.75)
        mujoco.mj_forward(mjm, state)
        states.append(state)
    model = loader.put_model(mjm)
    data = loader.put_data(mjm, states, model, dtype)
    return model, contact_assemble.run(model, data), states


def _normal(mjm, state, contact):
    jacobian = np.empty((3, mjm.nv))
    speeds = []
    for geom in contact.geom:
        mujoco.mj_jac(mjm, state, jacobian, None, contact.pos, mjm.geom_bodyid[geom])
        speeds.append(contact.frame[:3] @ jacobian @ state.qvel)
    return speeds[1] - speeds[0]


def _check_float(actual, expected, dtype):
    assert actual.dtype == dtype
    bound = 16 * np.finfo(dtype).eps * (1 + np.abs(expected))
    ratio = np.max(np.abs(actual - expected) / bound, initial=0.)
    assert ratio <= 1


def _materials(dtype):
    return np.array([[.3, .2], [.8, .6], [.2, .1], [.9, .4], [.5, .1], [.7, .3]], dtype)


@DTYPES
@pytest.mark.parametrize('rule', REFERENCE_RULES)
@pytest.mark.parametrize('reverse', [False, True])
def test_materials(dtype, rule, reverse):
    mjm = _scene(dtype)
    model, data, states = _frame(mjm, dtype, [[.09]*5, [.6, .09, .6, .09, .09], [.6]*5])
    if reverse:
        data = data.replace(contact_geom=data.contact_geom[..., ::-1], contact_frame=-data.contact_frame)
    geom = np.stack([_materials(dtype)]*3)
    geom[1, :, 0] *= dtype(.5)
    override = np.array([[[.95, .3], [.1, 2]], [[.45, .2], [.65, .3]], [[0, 0], [0, 0]]], dtype)
    out = contact_material_step.run(model, data, geom_material=geom, pair_override=override, restitution_rule=rule)
    assert contact_material_step.BINDING is contract.BINDING
    assert tuple(out) == contract.BINDING.writes
    assert set(contract.BINDING.reads) == {'contact_cand', 'contact_geom', 'contact_dist', 'contact_pos',
                                          'contact_frame', 'cvel', 'subtree_com', 'geom_material', 'pair_override',
                                          'enabled', *('contact_' + name for name in FIELDS)}
    np.testing.assert_array_equal(out['active'].sum(axis=1), [5, 3, 0])
    np.testing.assert_array_equal(out['contact_cand'], data.contact_cand)
    for name, values in out.items():
        assert values.shape[:2] == data.contact_cand.shape
        np.testing.assert_array_equal(values[~out['active']], -1 if name in ('contact_geom', 'contact_cand',
                                                                           'pair_id') else 0)
    explicit = {frozenset(pair): index for index, pair in enumerate(zip(mjm.pair_geom1, mjm.pair_geom2, strict=True))}
    for env, state in enumerate(states):
        records = {frozenset(contact.geom): contact for contact in state.contact}
        for slot in np.flatnonzero(out['active'][env]):
            key = frozenset(out['contact_geom'][env, slot])
            contact = records.pop(key)
            expected_geom = contact.geom[::-1] if reverse else contact.geom
            np.testing.assert_array_equal(out['contact_geom'][env, slot], expected_geom)
            testing.assert_fields({name: value[env, slot] for name, value in out.items()},
                                  {'contact_' + name: getattr(contact, name) for name in FIELDS},
                                  'contact_assemble', dtype=dtype)
            first, second = contact.geom
            pair = explicit.get(key, -1)
            assert out['pair_id'][env, slot] == pair
            if pair >= 0:
                coefficient, threshold = override[env, pair].astype(float)
            elif mjm.geom_priority[first] != mjm.geom_priority[second]:
                coefficient, threshold = geom[env, max(key, key=mjm.geom_priority.__getitem__)].astype(float)
            else:
                left, right = geom[env, contact.geom].astype(float)
                coefficient, threshold = REFERENCE_RULES[rule](left[0], right[0]), max(left[1], right[1])
            speed = _normal(mjm, state, contact)
            target = -speed * coefficient if speed < -threshold else 0.
            for name, value in zip(('restitution', 'threshold', 'normal_velocity', 'restitution_target'),
                                   (coefficient, threshold, speed, target), strict=True):
                _check_float(out[name][env, slot], value, dtype)
            if not target:
                assert out['restitution_target'][env, slot] == 0
        assert not records


@DTYPES
def test_continuous_contact(dtype):
    mjm = _scene(dtype, cap=2, explicit=False)
    model = loader.put_model(mjm)
    state = mujoco.MjData(mjm)
    for speed, heights, ids in [(-2, [.11, .08, .09, .12, .1], [2, 3]),
                                (1, [.11, .09, .08, .12, .1], [3, 2]),
                                (-.3, [.07, .11, .08, .12, .1], [1, 3]),
                                (-2, [.07, .11, .08, .12, .1], [1, 3])]:
        state.qpos[2::7] = np.array(heights, dtype)
        state.qvel[2::6] = dtype(speed)
        mujoco.mj_forward(mjm, state)
        data = contact_assemble.run(model, loader.put_data(mjm, [state], model, dtype))
        out = contact_material_step.run(model, data, geom_material=_materials(dtype), restitution_rule='max')
        np.testing.assert_array_equal(out['contact_geom'][0, :, 1], ids)
        expected = np.array([.8, .3, .9])[np.array(ids)-1] * 2 if speed == -2 else np.zeros(2)
        _check_float(out['restitution_target'][0], expected, dtype)
        if speed != -2:
            np.testing.assert_array_equal(out['restitution_target'], 0)


@DTYPES
def test_disabled_and_margin(dtype):
    mjm = _scene(dtype, explicit=False)
    model, data, _ = _frame(mjm, dtype, [[.09]*5]*2)
    dist = data.contact_dist.copy()
    dist[:, 1] = data.contact_includemargin[:, 1] + dtype(.01)
    friction = data.contact_friction.copy()
    friction[:, 0, 0] = .123
    data = data.replace(contact_dist=dist, contact_friction=friction)
    out = contact_material_step.run(model, data, geom_material=_materials(dtype), restitution_rule='mean',
                                    enabled=np.array([[False], [True]]))
    np.testing.assert_array_equal(out['restitution_target'][0], 0)
    np.testing.assert_array_equal(out['active'][:, 1], False)
    np.testing.assert_array_equal(out['contact_friction'][:, 0], friction[:, 0])
    assert np.all(out['restitution_target'][1, [0, 2, 3, 4]] > 0)
    assert np.all(out['normal_velocity'][:, 0] < 0)


@DTYPES
def test_empty(dtype):
    model = loader.put_model(mujoco.MjModel.from_xml_string('<mujoco/>'))
    data = contact_assemble.run(model, loader.make_data(model, 7, dtype))
    out = contact_material_step.run(model, data, geom_material=np.empty((0, 2)), restitution_rule='product')
    assert out['contact_geom'].shape == (7, 0, 2)
    assert out['restitution_target'].shape == (7, 0)


@DTYPES
def test_mismatched_identity(dtype):
    model, data, _ = _frame(_scene(dtype), dtype, [[.1]*5])
    with pytest.raises(ValueError, match='contact_geom'):
        contact_material_step.run(model, data.replace(contact_cand=data.contact_cand[:, ::-1]),
                                  geom_material=_materials(dtype), restitution_rule='min')


@DTYPES
def test_tied_depth(dtype):
    mjm = _scene(dtype, cap=1, explicit=False)
    model, data, states = _frame(mjm, dtype, [[.08, .08, .12, .12, .12]])
    out = contact_material_step.run(model, data, geom_material=_materials(dtype), restitution_rule='min')
    contacts = states[0].contact
    tied = np.flatnonzero(contacts.dist == contacts.dist.min())
    assert len(tied) == 2
    legal = tied if dtype == np.float32 else tied[:1]
    identity = tuple(out['contact_geom'][0, 0])
    assert identity in [tuple(contacts.geom[index]) for index in legal]
    np.testing.assert_array_equal(out['contact_geom'], data.contact_geom)
    assert out['threshold'][0, 0] == dtype(.6 if identity[1] == 1 else .2)


@DTYPES
def test_compacted_overrides(dtype):
    mjm = _scene(dtype, cap=2)
    model, data, states = _frame(mjm, dtype, [[.11, .1, .07, .08, .09], [.11, .1, .08, .07, .09],
                                             [.08, .1, .11, .07, .09]])
    out = contact_material_step.run(model, data, geom_material=_materials(dtype), restitution_rule='max',
                                    pair_override=[[0, 0], [1, 0]])
    np.testing.assert_array_equal(out['pair_id'], [[0, 1], [1, 0], [1, -1]])
    np.testing.assert_array_equal(out['restitution'], np.array([[0, 1], [1, 0], [1, .8]], dtype))
    for env, state in enumerate(states):
        selected = np.argsort(state.contact.dist)[:2]
        np.testing.assert_array_equal(out['contact_geom'][env], state.contact.geom[selected])
        testing.assert_fields({'contact_friction': out['contact_friction'][env]},
                              {'contact_friction': state.contact.friction[selected]}, 'contact_assemble', dtype=dtype)
    assert out['restitution_target'][0, 0] == out['restitution_target'][1, 1] == 0


@DTYPES
def test_manifold(dtype):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom name="floor" type="plane" size="2 2 .125"/>
      <body pos="0 0 .0625"><freejoint/>
        <geom name="rod" type="capsule" size=".125" fromto="-.5 0 0 .5 0 0"/>
      </body></worldbody><contact><pair geom1="floor" geom2="rod"/></contact></mujoco>''')
    model, data, states = _frame(mjm, dtype, [[.0625]], speed=-.125)
    out = contact_material_step.run(model, data, geom_material=_materials(dtype)[:2], restitution_rule='max',
                                    pair_override=[[.75, .0625]])
    np.testing.assert_array_equal(out['pair_id'], [[0, 0]])
    assert states[0].ncon == 2
    for contact in states[0].contact:
        slot = np.argmin(np.linalg.norm(data.contact_pos[0] - contact.pos, axis=1))
        speed = _normal(mjm, states[0], contact)
        _check_float(out['normal_velocity'][0, slot], speed, dtype)
        _check_float(out['restitution_target'][0, slot], .75 * max(-speed, 0), dtype)
    assert np.count_nonzero(out['restitution_target']) == 1


@DTYPES
def test_two_moving_bodies(dtype):
    mjm = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body><freejoint/><geom size=".25"/></body>
      <body pos=".25 .25 0"><freejoint/><geom size=".25"/></body></worldbody></mujoco>''')
    state = mujoco.MjData(mjm)
    state.qvel[:2] = np.array([.8, .3], dtype)
    state.qvel[6:8] = np.array([-.3, .1], dtype)
    mujoco.mj_forward(mjm, state)
    model = loader.put_model(mjm)
    data = contact_assemble.run(model, loader.put_data(mjm, [state], model, dtype))
    out = contact_material_step.run(model, data, geom_material=[[.75, 0], [1, 0]], restitution_rule='product')
    speed = _normal(mjm, state, state.contact[0])
    _check_float(out['normal_velocity'][0, 0], speed, dtype)
    _check_float(out['restitution_target'][0, 0], -.75 * speed, dtype)
