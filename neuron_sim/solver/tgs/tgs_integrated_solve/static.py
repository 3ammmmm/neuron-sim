"""Standalone solve-and-integrate boundary, not a solve or advance extension."""

import numpy as np

from neuron_sim.solver.core.iterative_step_state import BINDING as ENTRY
from neuron_sim.types import Binding, JointType

# ``cinert`` and ``xpos`` carry per-environment body records (``ns.rigid.Options(body_override=...)``,
# ``ns.randomize``): the solve reads them only when the model declares them. ``qacc_smooth`` gives the free
# velocity the sweeps of a step start from (timestep * qacc_smooth, the smooth forces of the frame). The factored
# mass matrix (``qLD``, ``qLDiagInv``) is read by the resident plan with load steps (``step_tgs.tgs(load_steps=...)``),
# which leaves the xfrc_applied part (timestep * M^-1 J^T xfrc_applied) out of that kick.
BINDING = Binding('tgs_integrated_solve', (*ENTRY.reads, 'qpos', 'time', 'act', 'act_dot', 'cdof', 'xfrc_applied',
                                           'cinert', 'xpos', 'qacc_smooth', 'qLD', 'qLDiagInv'),
                  ('qpos', 'qvel', 'time', 'act', 'qacc_warmstart', 'qacc', 'qfrc_constraint',
                   'efc_force', 'solver_niter'))


def joint_groups(model):
    """One maximal body frame per joint; qpos and dof addresses differ."""
    def build():
        if np.any(model.body_jntnum > 1) or not np.all(np.isin(model.jnt_type, (JointType.FREE, JointType.SLIDE))):
            raise NotImplementedError('TGS requires one free or slide joint per moving body')
        groups = []
        for kind in (JointType.FREE, JointType.SLIDE):
            ids = np.flatnonzero(model.jnt_type == kind)
            groups.append((ids, model.jnt_bodyid[ids], model.jnt_qposadr[ids], model.jnt_dofadr[ids]))
        return tuple(groups)

    return model.cache(('tgs_integrated_solve', 'joints'), build)
