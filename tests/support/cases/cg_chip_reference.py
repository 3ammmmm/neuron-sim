"""Float32 CG launch inputs and same-frame MuJoCo exits for chip acceptance."""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from neuron_sim.runtime import layout_constraint, loader
from tests.support import fixtures as testing
from neuron_sim.solver.cg.solve_cg.static import BINDING
from neuron_sim.types import Data, Model
from tests.support.cases.cases import CASES, rebuild
from tests.support.mujoco_reference import metrics
from tests.support.mujoco_reference import mjref
from tests.support.mujoco_reference import runner
from tests.support.mujoco_reference import segments

CG = segments.get('solve_cg')
TOLS = metrics.Tolerances.load()
PHYSICAL = ('qacc', 'qfrc_constraint', 'efc_force')
RECIPES = {Path(case.xml).stem: case for case in CASES if case.solver == mujoco.mjtSolver.mjSOL_CG}


def capture_writes(data):
    return {name: getattr(data, name).copy() for name in BINDING.writes}


@dataclass(frozen=True)
class CGReference:
    name: str
    mode: str
    mjm: mujoco.MjModel
    model: Model
    ids: tuple[str, ...]
    sources: tuple[mujoco.MjData, ...]
    slots: tuple[np.ndarray, ...]
    entry: Data
    inputs: dict[str, np.ndarray]
    expected: dict[str, np.ndarray]

    def check(self, ids, actual):
        """Check unpadded write arrays in the supplied physical environment order."""
        positions = {identity: index for index, identity in enumerate(ids)}
        assert len(ids) == len(self.ids) and positions.keys() == set(self.ids), 'environment IDs'
        for name, snapshot in self.inputs.items():
            np.testing.assert_array_equal(getattr(self.entry, name), snapshot, strict=True, err_msg=name)
        for name, expected in self.expected.items():
            assert name in actual, f'missing {name}'
            assert actual[name].shape == expected.shape and actual[name].dtype == expected.dtype, name

        results = {}
        for env, identity in enumerate(self.ids):
            index = positions[identity]
            values = {name: actual[name][index] for name in PHYSICAL}
            force = values['efc_force']
            inactive = ~self.inputs['efc_active'][env]
            assert not force[inactive].any(), f'{identity}: inactive efc_force'
            values['efc_force'] = force[self.slots[env]]
            checks = metrics.check_solve(self.mjm, self.sources[env], f'solve_cg@{self.mode}', TOLS,
                                         'kernel', model=self.name, **values)
            assert {check.field for check in checks} == {f'solve:{name}' for name in PHYSICAL}
            assert all(check.ok for check in checks), (identity, [check.line() for check in checks if not check.ok])
            results[identity] = checks
        return results


def build_reference(name='boxstack', mode='training', count=7, *, warmstart=True):
    """Start cold, carry C Euler warmstarts, then vary box loads for a mixed tail."""
    if count < 1:
        raise ValueError('empty batch')
    original, initial = rebuild(RECIPES[name])
    mjm = mjref.round_model_f32(mjref.with_options(original, {**CG.opt, **CG.variants[mode]}))
    if not warmstart:
        mjm.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_WARMSTART
    model = loader.put_model(mjm).cast(np.float32)
    state = runner.state_only(mjm, initial)
    state.qacc_warmstart.fill(0)
    sources, exits = [], []
    for env in range(count):
        if name == 'boxstack' and env >= 3:
            state = mujoco.MjData(mjm)
            state.qfrc_applied[2] = -env
            if env == count - 1:
                state.qpos[2] -= 0.002
        mjref.round_data_f32(state)
        source, = testing.staged(mjm, [state], 'mj_fwdPosition', 'mj_fwdVelocity',
                                 'mj_fwdActuation', 'mj_fwdAcceleration')
        mjref.round_data_f32(source)
        mjref.scrub(source, CG.scrub)
        solved, = testing.staged(mjm, [source], 'mj_fwdConstraint')
        assert not solved.warning.number.any(), (name, env, solved.warning.number)
        sources.append(source)
        exits.append(solved)
        if env + 1 < count and (name != 'boxstack' or env < 2):
            advanced, = testing.staged(mjm, [solved], 'mj_Euler')
            state = runner.state_only(mjm, advanced)

    entry = loader.put_data(mjm, sources, model, np.float32)
    inputs = {field: getattr(entry, field).copy() for field in BINDING.reads} | capture_writes(entry)
    expected = capture_writes(loader.put_data(mjm, exits, model, np.float32))
    layout = layout_constraint.make_constraint_layout(model)
    slots = tuple(layout_constraint._destinations(mjm, source, model, layout) for source in sources)
    for env, rows in enumerate(slots):
        np.testing.assert_array_equal(np.sort(rows), np.flatnonzero(entry.efc_active[env]))
    start = 'warm' if warmstart else 'cold'
    ids = tuple(f'{name}:{mode}:{start}:{count}:{env}' for env in range(count))
    return CGReference(name, mode, mjm, model, ids, tuple(sources), slots, entry, inputs, expected)
