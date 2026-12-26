"""A cloth-rigid link attaches and steps on cpu without the kernel toolchain.

The script runs in a fresh interpreter where every ``nki`` import fails, as on a plain cpu install. It
attaches the public link, ``ns.coupling.Link("cloth", "rigid", ...)``, steps once and checks that no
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
from neuron_sim.cloth.core import cloth_step_state as state
from neuron_sim.cloth.core.cloth_batch_state import reference as cloth
from neuron_sim.coupling import solver
from neuron_sim.coupling.cloth_rigid import cloth_attachment_binding as binding
from neuron_sim.coupling.cloth_rigid import cloth_rigid_step

assert solver.Options is not None and cloth_rigid_step.BINDING.segment == 'cloth_rigid_step'
assert not any(name.partition('.')[0] == 'nki' for name in sys.modules), 'nki loaded at import'

XML = """<mujoco><option timestep="0.03125"><flag contact="disable"/></option>
<worldbody><body pos="0 0 1"><freejoint/><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body>
</worldbody></mujoco>"""
NENV = 2
NBODY = 2  # the world and the free body

points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
material = cloth.bind(points, np.zeros_like(points), np.array([[0, 1, 2]]), 1., 1., 3)
mesh = state.bind(material)
snapshot = state.pack(mesh, cloth.create(material, np.arange(NENV)))
anchor = binding.Anchor(binding.AnchorId(0), binding.BodySlot(1), (0., 0., -1.))
attachment = binding.Attachment(binding.AttachmentId(0), binding.FaceId(0), binding.AnchorId(0), (1., 0., 0.), 2., 0.)
table = binding.bind(mesh, NBODY, [anchor], [attachment])

sim = ns.Sim(XML, NENV, 'cpu')
sim.attach(ns.coupling.Options(ns.coupling.Link('cloth', 'rigid', mesh=mesh, snapshot=snapshot,
                                                attachments=table.links(snapshot.env_id))))
sim.step()
fields = sim.solver('coupling').read()
assert fields['cloth_position'].shape == (NENV, 3, 3)
assert fields['exchange_active'].all()
for name, value in fields.items():
    if value.dtype.kind == 'f':
        assert np.isfinite(value).all(), name
assert not any(name.partition('.')[0] == 'nki' for name in sys.modules), 'nki loaded by the attach or the step'
'''


def test_cloth_rigid_link_runs_without_nki():
    result = subprocess.run([sys.executable, '-B', '-c', _BLOCKED], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
