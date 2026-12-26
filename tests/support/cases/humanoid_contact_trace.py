"""Two C steps from each humanoid contact input; step numbers include warmup."""

from dataclasses import dataclass

import mujoco
import numpy as np

from tests.support import fixtures as testing
from tests.support.cases.cases import CASES, Recipe, rebuild

HUMANOID = tuple(recipe for recipe in CASES if recipe.xml == 'humanoid/humanoid.xml')
INTEGRATION = mujoco.mjtState.mjSTATE_INTEGRATION


@dataclass(frozen=True)
class TraceInput:
    recipe: Recipe
    state: np.ndarray

    def restore(self):
        model = testing.model(self.recipe.xml)
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
        model.opt.solver = self.recipe.solver
        data = mujoco.MjData(model)
        mujoco.mj_setState(model, data, self.state.astype(np.float64, copy=False), INTEGRATION)
        mujoco.mj_fwdPosition(model, data)
        return model, data


@dataclass(frozen=True)
class Step:
    number: int
    fields: dict


@dataclass(frozen=True)
class Reference:
    active_geom_pairs: tuple
    nefc: int
    steps: tuple[Step, ...]


def record(recipe, dtype=np.float64):
    model, data = rebuild(recipe)
    state = np.empty(mujoco.mj_stateSize(model, INTEGRATION))
    mujoco.mj_getState(model, data, state, INTEGRATION)
    if dtype == np.float32:
        state = state.astype(dtype)
        mujoco.mj_setState(model, data, state.astype(np.float64), INTEGRATION)
        mujoco.mj_fwdPosition(model, data)
    active = data.contact.geom[data.contact.efc_address >= 0]
    pairs = tuple(map(tuple, active.tolist()))
    nefc = data.nefc
    steps = []
    for number in (recipe.warmup + 1, recipe.warmup + 2):
        mujoco.mj_step(model, data)
        assert not data.warning.number.any(), (recipe.label(), number, data.warning.number)
        steps.append(Step(number, {'qpos': data.qpos.copy(), 'qvel': data.qvel.copy(), 'time': data.time}))
    return TraceInput(recipe, state), Reference(pairs, nefc, tuple(steps))
