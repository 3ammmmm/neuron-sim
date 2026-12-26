"""Rebuild one active Euler input; all options other than solver and integrator come from XML."""

from dataclasses import dataclass

import mujoco

from tests.support import fixtures as testing


@dataclass(frozen=True)
class Recipe:
    xml: str
    solver: mujoco.mjtSolver
    seed: int
    warmup: int

    def label(self):
        return f'{self.xml}-Euler-{self.solver.name}-seed{self.seed}-warmup{self.warmup}'


CASES = tuple(
    Recipe(xml, solver, 19, warmup)
    for xml, warmup in [('boxstack/boxstack.xml', 20), ('humanoid/humanoid.xml', 15)]
    for solver in (mujoco.mjtSolver.mjSOL_CG, mujoco.mjtSolver.mjSOL_NEWTON)
)


def rebuild(recipe):
    model = testing.model(recipe.xml)
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    model.opt.solver = recipe.solver
    source, = testing.states(model, 1, seed=recipe.seed)
    for _ in range(recipe.warmup):
        mujoco.mj_step(model, source)
    mujoco.mj_fwdPosition(model, source)
    if source.warning.number.any():
        raise ValueError(f'{recipe.label()}: MuJoCo warnings {source.warning.number}')
    if not (source.ncon and source.nefc and (source.contact.efc_address >= 0).any()):
        raise ValueError(f'{recipe.label()}: no active contact (ncon={source.ncon}, nefc={source.nefc})')
    return model, source
