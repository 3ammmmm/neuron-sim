"""The cable options on a core install: without the device toolchain, ``ns.cable.Options`` still imports and
a cpu Sim refuses it with NotImplementedError."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SCRIPT = textwrap.dedent('''
    import sys
    sys.modules['nki'] = None  # the toolchain of the simulator and trainium extras is absent

    import neuron_sim as ns
    from neuron_sim.sim import Sim

    XML = """<mujoco><custom><numeric name="cable_ncable" data="1"/><numeric name="cable_capacity" data="5"/>
    </custom><worldbody><body><joint type="slide"/><geom size="0.1" mass="1"/></body></worldbody></mujoco>"""
    for options in ({}, {'axial': 'thermal'}, {'reel': 'dual'}):
        try:
            Sim(XML).attach(ns.cable.Options({}, {}, **options))
        except NotImplementedError as error:
            assert 'simulator' in str(error), error
        else:
            raise AssertionError('a cpu Sim took the cable options')
    assert 'nki' not in {name.split('.')[0] for name, module in sys.modules.items() if module is not None}
    print('refused')
''')


def test_cpu_refuses_without_toolchain():
    environment = os.environ.copy()
    environment['PYTHONPATH'] = os.pathsep.join([str(ROOT), *sys.path])
    result = subprocess.run([sys.executable, '-B', '-c', SCRIPT], cwd=ROOT, env=environment, capture_output=True,
                            text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'refused'
