import numpy as np
from numpy.testing import assert_array_equal

from neuron_sim.actuation.drives.scene_drive_thermal import DriveThermal, load_drive_thermal
from neuron_sim.sim import Sim
from tests.actuation.wiring.test_implicit_pd_restart import XML


def test_scene_drive_thermal_tool():
    sim = Sim(XML, 3, 'reference')
    records = {'drive1': DriveThermal(lower=-3, upper=7, ambient=15, capacity=10, conductance=0, loss_coeff=0.5,
                                      onset=50, cutoff=90, temperature=[20, 70, 95])}
    table = sim.tool('scene_drive_thermal', records=records)
    expected = load_drive_thermal(('drive0', 'drive1'), records, 3, dtype=np.float32)
    assert table.actuator_names == ('drive0', 'drive1')
    for field, value in expected.inputs._asdict().items():
        assert_array_equal(getattr(table.inputs, field), value, strict=True, err_msg=field)


SCENE_XML = '''<mujoco><worldbody><body><joint name="a" type="hinge"/><geom size=".1" mass="1"/>
<body pos=".2 0 0"><joint name="b" type="hinge"/><geom size=".1" mass="1"/></body></body></worldbody>
<actuator><motor name="arm/elbow" joint="a"/><motor joint="b"/><motor name="arm/wrist" joint="b"/></actuator>
</mujoco>'''
RECORD = DriveThermal(lower=-3, upper=7, ambient=15, capacity=10, conductance=0, loss_coeff=0.5, onset=50,
                      cutoff=90, temperature=20)


def test_scene_drive_thermal_takes_unnamed_actuators_and_short_names():
    sim = Sim(SCENE_XML, 2, 'reference')
    table = sim.tool('scene_drive_thermal', records={'elbow': RECORD, 'arm/wrist': RECORD})
    assert table.actuator_names == ('arm/elbow', 'actuator1', 'arm/wrist')
    expected = load_drive_thermal(('arm/elbow', 'actuator1', 'arm/wrist'),
                                  {'arm/elbow': RECORD, 'arm/wrist': RECORD}, 2, dtype=np.float32)
    for field, value in expected.inputs._asdict().items():
        assert_array_equal(getattr(table.inputs, field), value, strict=True, err_msg=field)
    assert_array_equal(table.inputs.enabled, [[True, False, True]] * 2)


def test_scene_drive_thermal_names_the_problem_with_a_key():
    import pytest

    sim = Sim(SCENE_XML.replace('name="arm/wrist"', 'name="leg/elbow"'), 2, 'reference')
    with pytest.raises(ValueError, match="ambiguous.*'arm/elbow', 'leg/elbow'"):
        sim.tool('scene_drive_thermal', records={'elbow': RECORD})
    with pytest.raises(ValueError, match='arm/elbow'):
        sim.tool('scene_drive_thermal', records={'knee': RECORD})
    # 'elbow' is ambiguous in the scene above, so the full and the short key of one actuator need the scene where
    # exactly one actuator ends with it
    with pytest.raises(ValueError, match='more than one record'):
        Sim(SCENE_XML, 2, 'reference').tool('scene_drive_thermal', records={'arm/elbow': RECORD, 'elbow': RECORD})
    with pytest.raises(ValueError, match="unknown actuator 'actuator1'"):
        sim.tool('scene_drive_thermal', records={'actuator1': RECORD})
