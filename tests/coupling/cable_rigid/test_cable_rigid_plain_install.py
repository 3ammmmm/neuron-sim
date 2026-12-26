"""A cable-rigid link attaches and steps on cpu without the kernel toolchain.

The script runs in a fresh interpreter where every ``nki`` import fails, as on a plain cpu install. It
attaches the public link, ``ns.coupling.Link("cable", "rigid", ...)``, steps once and checks that no
``nki`` module was loaded.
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
from neuron_sim.cable.core import cable_step_state as grid
from neuron_sim.cable.core.cable_batch_state import reference as batch
from neuron_sim.coupling.cable_rigid.cable_rigid_step import host as cable_rigid_step
from neuron_sim.runtime import loader
from tests.support.cases import cable_rigid_sequence as sequence

assert not any(name.partition('.')[0] == 'nki' for name in sys.modules), 'nki loaded at import'

XML = """<mujoco><option timestep=".125" gravity="0 0 0"/>
<custom><numeric name="cable_ncable" data="1"/><numeric name="cable_capacity" data="5"/></custom>
<worldbody>
<body pos="-1.95 .04 -.07"><joint axis="0 0 1"/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>
<body pos="2 -.06 .04"><joint axis="0 0 1"/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>
</worldbody></mujoco>"""
MATERIALS = {5: batch.Binding(.0625, .03125, 1.)}
NENV = 2

data = sequence.inputs(NENV, False, 5)
sample = next(sequence.frames(data))
state = batch.empty(NENV, 1, 5, np.float32)
state.cable_id[:] = 5
state.node_id[:] = np.arange(5)
state.arc[:] = sample['arc'][..., ::2]
state.position[:] = sample['position'][:, :, ::2]
state.velocity[:] = sample['velocity'][:, :, ::2]
state.fixed[..., [0, -1]] = True
state.reference_length[:] = [.75, .875, 1., .9375]
state.mass[:] = [.5, .75, 1., .625]
target = grid.pack(loader.put_model(loader.compile_source(XML)), state, length=np.full_like(state.mass, 1.625),
                   moving=np.ones((*state.cable_id.shape, 2), bool))
mounts = tuple(cable_rigid_step.EndpointBinding(int(identity), 5, link + 1, tuple(data['anchor'][0, link]),
                                                coordinate=float(data['coordinate'][0, link]))
               for link, identity in enumerate(data['connection_id'][0]))
sim = ns.Sim(XML, NENV, 'cpu')
sim.attach(ns.coupling.Options(ns.coupling.Link('cable', 'rigid', target=target, bindings=MATERIALS, endpoints=mounts,
                                                link_stiffness=data['stiffness'] / 4, link_damping=data['damping'])))
sim.write(qpos=data['phase'], qvel=data['spin'])
sim.step()
assert np.isfinite(sim.read('qpos', 'qvel')['qvel']).all()
assert sim.solver('coupling').read()
assert not any(name.partition('.')[0] == 'nki' for name in sys.modules), 'nki loaded by the attach or the step'
'''


def test_cable_rigid_link_runs_without_nki():
    result = subprocess.run([sys.executable, '-B', '-c', _BLOCKED], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
