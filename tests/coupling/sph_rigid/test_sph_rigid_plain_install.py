"""An SPH-rigid link attaches and steps on cpu without the kernel toolchain.

The script runs in a fresh interpreter where every ``nki`` import fails, as on a plain cpu install. It
attaches the public link, ``ns.coupling.Link("sph", "rigid", ...)``, steps once and checks that no
``nki`` module was loaded. It also binds the frame links once directly, as the SPH coupling shard does.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

_BLOCKED = '''
import sys


class Blocked:
    def find_spec(self, name, path=None, target=None):
        if name.partition('.')[0] == 'nki':
            raise ImportError('nki is blocked for this test')
        return None


sys.meta_path.insert(0, Blocked())
for name in list(sys.modules):
    if name.partition('.')[0] == 'nki':
        del sys.modules[name]

import numpy as np

import neuron_sim as ns
from neuron_sim.coupling.sph_rigid import sph_rigid_step as coupled
from neuron_sim.coupling.sph_rigid.sph_rigid_ports import bind_sph_rigid_ports
from tests.sph.core.test_sph_step_state import initial

assert not any(name.partition('.')[0] == 'nki' for name in sys.modules), 'nki loaded at import'

XML = """<mujoco><option gravity="0 0 0" timestep="0.015625"/>
<worldbody><body><freejoint/><inertial pos="0 0 0" mass="2" diaginertia="1 1 1"/>
</body></worldbody></mujoco>"""
NENV = 2
CONFIG = coupled.Config(2, 1, nboundary=1, nwall=1, nboundary_pair=2, viscosity=.125)

ports = bind_sph_rigid_ports(0, boundary_id=np.array([[3]]), body_id=np.array([[7]]),
                             boundary_valid=np.array([[True]]), wall_id=np.array([[0]], np.int32),
                             wall_body_id=np.array([[0]], np.int32))
assert len(ports.routes) == 1 and ports.reaction

sim = ns.Sim(XML, NENV, 'cpu')
data = initial(CONFIG, NENV)
data.dt[:] = .015625
data.pos[..., 0] = [.25, .75]
data.material_params[..., 1] = .5
data.boundary_valid[:] = data.boundary_pair_valid[:] = True
data.boundary_pair[:] = [[0, 0], [1, 0]]
data.boundary_mass[:] = .5
data.wall_id[:] = 0
local = np.zeros_like(data.boundary_pos)
local[..., 1] = .25
owner = np.ones_like(data.wall_id)
speed = np.zeros((NENV, 6), np.float32)
speed[:, 0] = .125
sim.write(qvel=speed)
sim.attach(ns.coupling.Options(ns.coupling.Link('sph', 'rigid', config=CONFIG, initial=data, boundary_local=local,
                                                wall_body_id=owner)))
sim.step()
fields = sim.solver('coupling').read('pos')
assert fields['pos'].shape[0] == NENV and np.isfinite(fields['pos']).all()
assert np.isfinite(sim.read('qpos', 'qvel')['qvel']).all()
assert not any(name.partition('.')[0] == 'nki' for name in sys.modules), 'nki loaded by the attach or the step'
'''


def test_sph_rigid_link_runs_without_nki():
    result = subprocess.run([sys.executable, '-B', '-c', _BLOCKED], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
