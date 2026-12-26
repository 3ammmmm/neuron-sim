"""``Options(chambers=...)``: dual-chamber fluid drives of the general drive, one step against the operator."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from neuron_sim import actuation, ops
from neuron_sim.sim import Sim

XML = '''<mujoco><option timestep="0.01" gravity="0 0 0"/><worldbody>
<body><joint type="slide" name="a" axis="1 0 0"/><geom size=".1" mass="2"/>
<body><joint type="slide" name="b" axis="0 1 0"/><geom size=".1" mass="1"/></body></body></worldbody>
<actuator><motor joint="a"/><general joint="b" dyntype="filter" dynprm=".1" gainprm="2"/><motor joint="b"/>
</actuator></mujoco>'''
NENV = 3
TIMESTEP = np.float32(0.01)
IDS = np.array([0, 2])
PARAMS = dict(area=np.array([[1, 2], [2, 1]], np.float32), volume0=np.array([[4, 4], [4, 8]], np.float32),
              bulk_modulus=np.array([4, 8], np.float32), valve_coef=np.array([.25, 1], np.float32),
              leak_coef=np.array([.5, 0], np.float32), forcerange=np.array([[-2, 2], [-8, 8]], np.float32))
SUPPLY, RETURN, SUBSTEPS = np.array([10, 9], np.float32), np.float32(1), 2


def chambers():
    return actuation.Chambers(actuator_id=IDS, supply_pressure=SUPPLY, return_pressure=RETURN, substeps=SUBSTEPS,
                              **PARAMS)


def state():
    rng = np.random.default_rng(7)
    return dict(qpos=rng.uniform(-.2, .2, (NENV, 2)).astype(np.float32),
                qvel=rng.uniform(-1, 1, (NENV, 2)).astype(np.float32),
                ctrl=rng.uniform(-1.5, 1.5, (NENV, 3)).astype(np.float32))


def test_chambers_widen_the_activation_state():
    sim = Sim(XML, NENV, 'reference')
    assert sim.read('act')['act'].shape == (NENV, 1)
    sim.attach(actuation.Options(chambers=chambers()))
    for name in ('act', 'act_dot'):
        values = sim.read(name)[name]
        assert values.shape == (NENV, 5), name
        assert_array_equal(values[:, 1:], 0)
    sim.write(act=np.ones((NENV, 5), np.float32))
    sim.reset()
    assert_array_equal(sim.read('act')['act'], np.zeros((NENV, 5), np.float32))


def test_chambers_step_matches_dual_chamber_drive():
    start = state()
    plain = Sim(XML, NENV, 'reference')
    plain.write(qpos=start['qpos'], qvel=start['qvel'], ctrl=start['ctrl'])
    plain.forward()
    entry = plain.read('actuator_length', 'actuator_velocity', 'actuator_moment')

    sim = Sim(XML, NENV, 'reference')
    sim.attach(actuation.Options(drive='general', chambers=chambers()))
    pressure = np.array([[3, 2, 4, 1.5], [2, 2, 5, 3], [1.5, 4, 2, 2]], np.float32)
    act = np.concatenate([np.full((NENV, 1), .25, np.float32), pressure], axis=1)
    sim.write(act=act, **start)
    sim.step()

    expected = ops.run('dual_chamber_drive', pressure.reshape(NENV, 2, 2), start['ctrl'][:, IDS], SUPPLY, RETURN,
                       entry['actuator_length'][:, IDS], entry['actuator_velocity'][:, IDS],
                       entry['actuator_moment'][:, IDS], PARAMS['area'], PARAMS['volume0'], PARAMS['bulk_modulus'],
                       PARAMS['valve_coef'], PARAMS['leak_coef'], PARAMS['forcerange'], TIMESTEP, SUBSTEPS)
    after = sim.read('act', 'actuator_force')
    assert_allclose(after['act'][:, 1:].reshape(NENV, 2, 2), expected.pressure, rtol=1e-6, atol=1e-6)
    assert_allclose(after['actuator_force'][:, IDS], expected.actuator_force, rtol=1e-6, atol=1e-6)


def test_chambers_refuse_other_drives_and_bad_shapes():
    with pytest.raises(ValueError, match='not with drive'):
        actuation.Options(chambers=chambers(), drive='resident_act_derivative_pack')
    with pytest.raises(ValueError, match='inserts and initial'):
        actuation.Options(chambers=chambers(), inserts='action_interpolation')
    with pytest.raises(ValueError, match=r'Chambers\.area has shape'):
        actuation.Options(chambers=actuation.Chambers(
            actuator_id=IDS, supply_pressure=SUPPLY, return_pressure=RETURN, **{**PARAMS, 'area': np.ones(2)}))
    with pytest.raises(TypeError, match='chambers is a Chambers'):
        actuation.Options(chambers={'actuator_id': IDS})
    bad = {'area': (np.array([[1, 2], [0, 1]], np.float32), r'Chambers\.area must be finite and positive'),
           'bulk_modulus': (np.array([4, -1], np.float32), r'Chambers\.bulk_modulus must be finite and positive'),
           'valve_coef': (np.array([-.25, 1], np.float32), r'Chambers\.valve_coef must be finite and nonnegative'),
           'leak_coef': (np.array([.5, -1], np.float32), r'Chambers\.leak_coef must be finite and nonnegative'),
           'forcerange': (np.array([[2, -2], [-8, 8]], np.float32), r'Chambers\.forcerange rows'),
           'volume0': (np.array([[4, np.nan], [4, 8]], np.float32), r'Chambers\.volume0 must be finite')}
    for name, (value, message) in bad.items():
        with pytest.raises(ValueError, match=message):
            actuation.Options(chambers=actuation.Chambers(
                actuator_id=IDS, supply_pressure=SUPPLY, return_pressure=RETURN, **{**PARAMS, name: value}))
    with pytest.raises(ValueError, match=r'Chambers\.area must be finite'):
        actuation.Options(chambers=actuation.Chambers(
            actuator_id=IDS, supply_pressure=SUPPLY, return_pressure=RETURN,
            **{**PARAMS, 'area': np.array([[1, np.inf], [2, 1]], np.float32)}))
    # Finite and positive in float64 but not in float32, the precision of the model and of the device kernels:
    # refused when the chambers are added, naming the field, not at the first step.
    narrow = {'area': (np.array([[1, 1e39], [2, 1]]), r'Chambers\.area must be finite in float32'),
              'bulk_modulus': (np.array([4, 1e-46]), r'Chambers\.bulk_modulus must be positive in float32'),
              'forcerange': (np.array([[-2, 2], [-8, 1e39]]), r'Chambers\.forcerange must be finite in float32')}
    for name, (value, message) in narrow.items():
        options = actuation.Options(chambers=actuation.Chambers(
            actuator_id=IDS, supply_pressure=SUPPLY, return_pressure=RETURN, **{**PARAMS, name: value}))
        with pytest.raises(ValueError, match=message):
            Sim(XML, NENV, 'reference').attach(options)
    tiny = np.array([[1, 1e-46], [2, 1]])
    options = actuation.Options(chambers=actuation.Chambers(
        actuator_id=IDS, supply_pressure=SUPPLY, return_pressure=RETURN, **{**PARAMS, 'area': tiny}))
    with pytest.raises(ValueError, match=r'Chambers\.area must be positive in float32'):
        Sim(XML, NENV, 'reference').attach(options)
    options = actuation.Options(chambers=actuation.Chambers(
        actuator_id=IDS, supply_pressure=np.array([10, 1e39]), return_pressure=RETURN, **PARAMS))
    with pytest.raises(ValueError, match=r'Chambers\.supply_pressure must be finite in float32'):
        Sim(XML, NENV, 'reference').attach(options)


@pytest.mark.parametrize('name', ['supply_pressure', 'return_pressure'])
@pytest.mark.parametrize('value, message', [
    ('5e5', r"must be numeric, got '5e5'"),
    (None, 'must be numeric, got None'),
    ([1, 'a'], 'must be numeric'),
    (np.nan, 'must be finite, got nan'),
    (np.array([10, np.inf]), r'must be finite, got array\(\[10., +inf\]\)'),
])
def test_chambers_refuse_non_numeric_pressures_by_name(name, value, message):
    """A pressure that is not a finite number is refused when the options are made, naming the field, not with a
    bare NumPy conversion error at attach."""
    pressures = {'supply_pressure': SUPPLY, 'return_pressure': RETURN, name: value}
    with pytest.raises(ValueError, match=rf'actuation Options\.chambers: Chambers\.{name} {message}'):
        actuation.Options(chambers=actuation.Chambers(actuator_id=IDS, **pressures, **PARAMS))


def test_chambers_refuse_a_non_motor():
    sim = Sim(XML, NENV, 'reference')
    with pytest.raises(ValueError, match='stateless unit motors'):
        sim.attach(actuation.Options(chambers=actuation.Chambers(
            actuator_id=np.array([1]), supply_pressure=9, return_pressure=1,
            **{name: value[:1] for name, value in PARAMS.items()})))


def test_chambers_widen_a_resident_batch(monkeypatch):
    """On trainium the batch is resident: finish places act and act_dot again at the new width, values kept."""
    from neuron_sim.actuation.wiring import chambers as wire_chambers
    from neuron_sim.runtime import device as _device

    nenv, rows = 130, 128          # two batches; the last one is padded with the first row
    act = np.arange(nenv, dtype=np.float32)[:, None] + 1
    rate = -act
    tensors = {name: [values[:rows].copy(), np.concatenate((values[rows:], np.repeat(values[:1], rows - 2, 0)))]
               for name, values in (('act', act), ('act_dot', rate))}
    fields = {'act': ((1,), np.dtype(np.float32)), 'act_dot': ((1,), np.dtype(np.float32))}
    data = _device.DeviceData(nenv, np.float32, dict(fields), {name: list(value) for name, value in tensors.items()},
                              {})
    monkeypatch.setattr(_device, 'read_field',
                        lambda state, name: np.concatenate(state.tensors[name])[:state.nenv])
    monkeypatch.setattr(_device, '_upload_local', lambda state, batch, name, transfers: np.array(batch))

    class Model:
        na = 5

    class Resident:
        _adapter, _model, _data = _device, Model(), data

    sim = Resident()
    wire_chambers.finish(sim)
    placed = sim._data
    assert placed is not data and data.fields == fields        # the batch given is not changed
    for name, values in (('act', act), ('act_dot', rate)):
        assert placed.fields[name] == ((5,), np.dtype(np.float32))
        assert [tensor.shape for tensor in placed.tensors[name]] == [(rows, 5), (rows, 5)]
        widened = np.concatenate(placed.tensors[name])
        assert_array_equal(widened[:nenv, :1], values)
        assert_array_equal(widened[:, 1:], 0)
        assert_array_equal(widened[nenv:, :1], np.repeat(values[:1], 2 * rows - nenv, 0))
    wire_chambers.finish(sim)                                  # already wide: nothing changes
    assert sim._data is placed
