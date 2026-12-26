from functools import cache

import mujoco
import numpy as np

from neuron_sim.runtime import loader


@cache
def _model(case):
    plane = '<geom type="plane" size="2 2 .1"/>' if case in ('contact', 'cg', 'islands') else ''
    tendon = '''<tendon><spatial armature=".1" damping=".2">
      <site site="fixed"/><site site="moving"/></spatial></tendon>''' if case == 'tendon' else ''
    drive = ''
    if case in ('drive', 'disabled', 'contact'):
        drive = '<actuator><general joint="hinge" dyntype="filter" dynprm=".1"/></actuator>'
    equality = '<equality><connect body1="link" anchor=".1 0 0"/></equality>' if case == 'connect' else ''
    flags = 'island="disable"' if case != 'islands' else ''
    if case == 'disabled':
        flags += ' actuation="disable"'
    solver = 'CG' if case == 'cg' else 'Newton'
    xml = f'''<mujoco>
      <option integrator="RK4" solver="{solver}" iterations="2" ls_iterations="2"><flag {flags}/></option>
      <worldbody><camera pos="0 0 2"/>{plane}<site name="fixed" pos="1 0 0"/>
        <body name="link"><joint name="hinge" axis="0 1 0" damping=".1"/>
          <geom type="sphere" size=".1" pos=".3 0 .1"/><site name="moving" pos="0 1 .3"/>
        </body></worldbody>{equality}{tendon}{drive}
      <sensor><clock/><subtreelinvel body="link"/><accelerometer site="moving"/></sensor>
    </mujoco>'''
    return loader.put_model(mujoco.MjModel.from_xml_string(xml)).cast(np.float32)

