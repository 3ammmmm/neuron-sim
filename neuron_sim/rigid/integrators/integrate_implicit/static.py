# Copyright 2025 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_forward.c (MuJoCo 4.1.0).
# Changes: cached sparse and free-body indices.
"""Shared static tables for the implicitfast integrator and its derivative."""

import numpy as np

from neuron_sim.actuation.core.implicit_muscle_velocity.static import muscle_tables
from neuron_sim.rigid.core.passive.static import cable_mask
from neuron_sim.rigid.integrators.integrate_euler.static import BINDING as EULER_BINDING
from neuron_sim.types import BiasType, Binding, DisableBit, EnableBit, GainType, IntegratorType, JointType, TrnType

STAGES = ("mj_forward",)

BINDING = Binding(
    segment="integrate_implicit",
    reads=EULER_BINDING.reads + (
        "ctrl", "actuator_moment", "actuator_force", "qfrc_actuator", "ten_J",
        "crb", "subtree_com", "xpos", "xmat", "actuator_length", "actuator_velocity",
    ),
    writes=EULER_BINDING.writes,
    calls=("factor_m", "solve_m"),
)


def implicit_muscles(m):
    if not np.any(m.actuator_gaintype == GainType.MUSCLE):
        return ()
    return muscle_tables(m)


def implicit_tables(m):
    """Return D coordinates, diagonal addresses, actuator records and local blocks."""
    def freeze(values):
        array = np.asarray(values, dtype=np.int32)
        array.flags.writeable = False
        return array

    def build():
        if m.opt.enableflags & EnableBit.SLEEP:
            raise NotImplementedError("integrate_implicit: SLEEP")
        for name in ("nplugin", "nflex", "nhistory"):
            if getattr(m, name):
                raise NotImplementedError(f"integrate_implicit: {name}")
        passive = m.opt.disableflags & (DisableBit.DAMPER | DisableBit.SPRING)
        if passive != (DisableBit.DAMPER | DisableBit.SPRING) and (m.opt.viscosity > 0 or m.opt.density > 0):
            raise NotImplementedError("integrate_implicit: fluid drag derivatives")
        if not m.opt.disableflags & DisableBit.DAMPER:
            if (np.any(m.dof_dampingpoly) or np.any(m.tendon_dampingpoly)
                    or np.any(m.jnt_actuatorid >= 0) or np.any(m.tendon_actuatorid >= 0)):
                raise NotImplementedError("integrate_implicit: polynomial or actuator-sourced damping")
            # An undamped cable adds nothing to the damping derivative, so only damped cables are refused.
            damped_cable = cable_mask(m) & (m.tendon_damping != 0)
            refused = np.flatnonzero(damped_cable | (m.tendon_plasticadr >= 0))
            if refused.size:
                raise NotImplementedError(f"integrate_implicit: cable or plastic tendon damping (tendon {refused[0]})")
        rows = freeze(np.repeat(np.arange(m.nv), m.D_rownnz))
        diagonal = freeze(m.D_rowadr + m.D_diag)
        actuators = []
        if not m.opt.disableflags & DisableBit.ACTUATION:
            for actuator in range(m.nactuator):
                group = int(m.actuator_group[actuator])
                if 0 <= group < 31 and m.opt.disableactuator & (1 << group):
                    continue
                gain, bias = m.actuator_gaintype[actuator], m.actuator_biastype[actuator]
                if (gain not in (GainType.FIXED, GainType.AFFINE, GainType.MUSCLE)
                        or bias not in (BiasType.NONE, BiasType.AFFINE, BiasType.MUSCLE)):
                    raise NotImplementedError(f"integrate_implicit: actuator gain/bias {gain}/{bias}")
                if m.actuator_delay[actuator]:
                    raise NotImplementedError("integrate_implicit: delayed actuator input")
                if gain == GainType.MUSCLE:
                    low, high = m.actuator_lengthrange[m.actuator_outadr[actuator]]
                    if high <= low:
                        raise NotImplementedError("integrate_implicit: invalid muscle length range")
                    continue
                joint, tendon = -1, None
                transmission = m.actuator_trntype[actuator]
                target = m.actuator_trnid[actuator, 0]
                if transmission in (TrnType.JOINT, TrnType.JOINTINPARENT) and m.jnt_actfrclimited[target]:
                    joint = int(target)
                if transmission == TrnType.TENDON and m.tendon_actfrclimited[target]:
                    owners = np.flatnonzero((m.actuator_trntype == TrnType.TENDON)
                                            & (m.actuator_trnid[:, 0] == target))
                    tendon = int(target), freeze(m.actuator_outadr[owners])
                start = int(m.actuator_outadr[actuator])
                outputs = freeze(np.arange(start, start + m.actuator_outnum[actuator]))
                actuators.append((actuator, outputs, joint, tendon))
        blocks = []
        for joint in np.flatnonzero(m.jnt_type == JointType.FREE):
            body, adr = int(m.jnt_bodyid[joint]), int(m.jnt_dofadr[joint])
            if m.body_jntnum[body] != 1 or m.tree_dofnum[m.dof_treeid[adr]] != 6:
                continue
            dofs = freeze(np.arange(adr, adr + 6))
            mass_addresses = freeze(np.concatenate([
                np.arange(m.M_rowadr[row], m.M_rowadr[row] + m.M_rownnz[row]) for row in dofs
            ]))
            mass_rows = freeze(np.repeat(np.arange(6), m.M_rownnz[dofs]))
            mass_cols = freeze(m.M_colind[mass_addresses] - adr)
            deriv_addresses = freeze(np.concatenate([
                np.arange(m.D_rowadr[row], m.D_rowadr[row] + m.D_rownnz[row]) for row in dofs
            ]))
            deriv_rows = freeze(rows[deriv_addresses] - adr)
            deriv_cols = freeze(m.D_colind[deriv_addresses] - adr)
            blocks.append((body, dofs, mass_addresses, mass_rows, mass_cols,
                           deriv_addresses, deriv_rows, deriv_cols))
        return rows, diagonal, tuple(actuators), tuple(blocks)

    return m.cache(("integrate_implicit", "tables"), build)


def check_supported(m):
    """Refuse, when the model is loaded, implicitfast models whose derivative the step cannot build.

    This covers damped slack cables, plastic tendons, polynomial or actuator-sourced damping, delayed
    actuator inputs and unsupported actuator gain or bias types. Other integrators are not checked.
    """
    if m.opt.integrator == IntegratorType.IMPLICITFAST:
        implicit_tables(m)
