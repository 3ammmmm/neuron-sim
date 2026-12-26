# Copyright 2022 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: src/engine/engine_derivative.c (MuJoCo 4.1.0).
# Changes: static scalar muscle groups.
"""Standalone muscle derivative inputs and model-only limit indices."""

import numpy as np

from neuron_sim.actuation.core.actuation.static import tables
from neuron_sim.types import DisableBit, GainType, TrnType

READS = ("actuator_length", "actuator_velocity", "actuator_moment", "act", "act_dot",
         "ctrl", "actuator_force", "qfrc_actuator")


def muscle_tables(m):
    def build():
        if m.opt.disableflags & DisableBit.ACTUATION:
            return ()
        groups = tables(m)
        records = []
        for index in np.flatnonzero((m.actuator_gaintype == GainType.MUSCLE) & ~groups["disabled"]):
            transmission = m.actuator_trntype[index]
            target = m.actuator_trnid[index, 0]
            joint = tendon = None
            if transmission in (TrnType.JOINT, TrnType.JOINTINPARENT) and m.jnt_actfrclimited[target]:
                joint = target
            if transmission == TrnType.TENDON and m.tendon_actfrclimited[target]:
                owners = groups["tendon"][groups["tendon_id"] == target]
                outputs = m.actuator_outadr[owners]
                outputs.flags.writeable = False
                tendon = target, outputs
            records.append((index, m.actuator_outadr[index], joint, tendon))
        return tuple(records)

    return m.cache(("implicit_muscle_velocity", "tables"), build)
