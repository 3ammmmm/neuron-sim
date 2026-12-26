"""A PBD-rigid link attaches and steps on cpu without the kernel toolchain.

The script runs in a fresh interpreter where every ``nki`` import fails, as on a plain cpu install. It
attaches the public link, ``ns.coupling.Link("pbd", "rigid", ...)``, steps once and checks that no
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
from neuron_sim.pbd.core.pbd_step_state import Plan
from tests.coupling.pbd_rigid.test_pbd_reaction_reference import _scene

assert not any(name.partition('.')[0] == 'nki' for name in sys.modules), 'nki loaded at import'

XML = """<mujoco><option timestep="0.5" gravity="0 0 0"/>
<worldbody><body><freejoint/><geom size=".1" mass="2"/></body></worldbody></mujoco>"""
NENV = 3

state, edges, body = next(_scene(NENV, np.float32, False))
sim = ns.Sim(XML, NENV, 'cpu')
velocity = np.concatenate((state['body_velocity'], state['omega']), axis=-1)[:, 0]
sim.write(qpos=np.concatenate((state['xpos'], state['xquat']), axis=-1)[:, 0], qvel=velocity)
plan = Plan(body['node_id'], edges['endpoints'], mode='frame', iterations=2, warm_start=True)
edges['iterations'] = body['iterations'] = 2
family = tuple(edges[name] for name in ('constraint_id', 'rest_length', 'compliance', 'constraint_valid'))
links = {name: body[name].copy() for name in ('generation', 'weights', 'local_anchor', 'compliance', 'constraint_valid')}
links.update(link_id=body['link_id'] + 2**40, link_nodes=body['node_id'][body['bindings']],
             link_bodies=body['rigid_id'][body['body_id']])
sim.attach(ns.coupling.Options(ns.coupling.Link(
    'pbd', 'rigid', plan=plan, bodies=[1], rigid_id=body['rigid_id'], iterations=2,
    body_inv_mass=body['body_inv_mass'], inv_inertia=body['inv_inertia'], body_valid=body['body_valid'], links=links,
    position=state['position'], velocity=state['velocity'], acceleration=edges['acceleration'],
    inv_mass=edges['inv_mass'], valid=edges['valid'], families={'distance': family})))
sim.forward()
sim.step()
assert np.isfinite(sim.read('qpos', 'qvel')['qvel']).all()
assert sim.solver('coupling').read()
assert not any(name.partition('.')[0] == 'nki' for name in sys.modules), 'nki loaded by the attach or the step'
'''


def test_pbd_rigid_link_runs_without_nki():
    result = subprocess.run([sys.executable, '-B', '-c', _BLOCKED], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
