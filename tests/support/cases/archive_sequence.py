"""Public checkpoint sequences and their single-step projection."""

from copy import copy
from dataclasses import dataclass

import mujoco
import numpy as np

from neuron_sim.io.checkpoint import checkpoint_step_extension as archive
from neuron_sim.sim import Sim
from neuron_sim.io.checkpoint.state_archive import STATE_FIELDS

SOURCE = '''<mujoco>
  <option timestep=".0078125" gravity="0 0 0" solver="CG" integrator="Euler">
    <flag island="disable"/>
  </option>
  <worldbody><body>
    <joint name="slider" type="slide" range="-1 .125" solreflimit=".03125 1"/>
    <geom size=".05" mass="1"/>
  </body></worldbody>
  <actuator><general joint="slider" dyntype="filter" dynprm=".03125"/></actuator>
</mujoco>'''
DERIVED = ('act_dot', 'qfrc_actuator', 'qfrc_smooth', 'qfrc_constraint', 'qacc_smooth', 'qacc')
OUTPUTS = ('qpos', 'qvel', 'time', 'act', 'ctrl', 'qacc_warmstart', *DERIVED)


def _rows(model, inputs):
    for row in range(len(inputs['time'])):
        data = mujoco.MjData(model)
        data.time = inputs['time'][row]
        for name, values in inputs.items():
            if name != 'time':
                getattr(data, name)[:] = values[row]
        yield data


def _advance(model, rows, forward=False, integrate=None):
    for data in rows:
        (mujoco.mj_forward if forward else mujoco.mj_step)(model, data)
        assert not data.warning.number.any()
    if integrate is not None:
        for row, data in enumerate(rows):
            data.qacc[:] = integrate['qacc'][row]
            data.act_dot[:] = integrate['act_dot'][row]
            mujoco.mj_Euler(model, data)
    return {name: np.stack([getattr(data, name) for data in rows]) for name in OUTPUTS}


def reference(inputs):
    model = mujoco.MjModel.from_xml_string(SOURCE)
    result = _advance(model, list(_rows(model, inputs)))
    expected = {name: value.astype(np.float32) for name, value in result.items()}
    rules = {name: dict(kind='exact' if name == 'ctrl' else 'float') for name in expected}
    return expected, rules


def cases(capability, seed):
    rng = np.random.default_rng(seed)
    for nenv in (128, 129):
        for cut in (1, 4):
            lane = rng.permutation(nenv).astype(np.float32)[:, None]
            controls = np.stack([(-1)**tick * (1 + lane / 256 + tick / 8) for tick in range(cut + 2)])
            applied = np.zeros((nenv, 2, 6), np.float32)
            applied[:, 1, 2] = lane[:, 0] / 1024
            inputs = dict(time=.25 + lane[:, 0] / 256, qpos=lane / 1024 - .015625,
                          qvel=.75 + lane / 512, act=.25 + lane / 128, ctrl=controls[0].copy(),
                          qfrc_applied=-lane / 512, xfrc_applied=applied)
            yield dict(name=f'archive_{nenv}_step_{cut}', capability=capability, seed=seed, source=SOURCE,
                       nenv=nenv, inputs=inputs, outputs=OUTPUTS, reference=reference,
                       segments=('actuation', 'integrate_euler'),
                       models={'actuation': 'actuator', 'integrate_euler': 'actuator'},
                       cut=cut, controls=controls, env_ids=17 + 3 * rng.permutation(nenv))


@dataclass
class Frame:
    phase: str
    tick: int
    actual: dict
    continuous: dict
    independent: dict
    replay: dict
    euler: dict | None = None


def sequence(case, path, dtype=np.float32):
    """Yield physical steps and the restore event, all in original environment order."""
    nenv, cut = case['nenv'], case['cut']
    inputs = {name: value.astype(dtype) for name, value in case['inputs'].items()}
    model = mujoco.MjModel.from_xml_string(case['source'])
    rows = list(_rows(model, inputs))
    live = Sim(case['source'], nenv, dtype=dtype)
    branch = Sim(case['source'], nenv, dtype=dtype)
    live.write(**inputs)
    branch.write(**inputs)
    order = np.arange(nenv)
    for tick, control in enumerate(case['controls'].astype(dtype), start=1):
        live.write(ctrl=control)
        branch.write(ctrl=control[order])
        inverse = np.argsort(order)
        entry = branch.read(*STATE_FIELDS, env_ids=inverse)
        for data, action in zip(rows, control, strict=True):
            data.ctrl[:] = action
        live.step()
        branch.step()
        actual = branch.read(*STATE_FIELDS, *DERIVED, env_ids=inverse)
        flags = branch.flags()
        assert not flags['flags'].any() and not flags['overflow_count'].any()
        yield Frame('step', tick, actual, live.read(*STATE_FIELDS), _advance(model, rows),
                    _advance(model, list(_rows(model, entry))),
                    _advance(model, list(_rows(model, entry)), forward=True, integrate=actual))
        if tick == cut:
            archive.save_state(branch, path, env_ids=case['env_ids'])
            order = np.roll(order, 1)
            branch = Sim(case['source'], nenv, dtype=dtype)
            archive.restore_state(branch, path, env_ids=case['env_ids'][order])
            restored = branch.read(*STATE_FIELDS, *DERIVED, env_ids=np.argsort(order))
            state = {name: restored[name] for name in STATE_FIELDS}
            yield Frame('restore', tick, restored, live.read(*STATE_FIELDS),
                        _advance(model, [copy(data) for data in rows], forward=True),
                        _advance(model, list(_rows(model, state)), forward=True))
