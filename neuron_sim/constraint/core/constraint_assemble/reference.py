# Copyright 2023 DeepMind Technologies Limited
# Adapted from https://github.com/google-deepmind/mujoco; upstream terms apply to the original portions.
# Upstream files: mjx/mujoco/mjx/_src/constraint.py (MuJoCo 4.1.0).
# Changes: fixed rows and explicit environment axis.
"""Assemble constraint families and compute row weights and reference accelerations."""

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime import layout_constraint
from neuron_sim.runtime.launcher import MissingSegment
from neuron_sim.constraint.core.constraint_assemble.static import BINDING as BINDING
from neuron_sim.constraint.core import jdotv as _jdotv
from neuron_sim.types import DisableBit

_MINVAL = 1e-15


def kbi(m, solref, solimp, pos_imp):
    """Return stiffness, damping, and impedance; parameter components are last."""
    timeconst, dampratio = np.moveaxis(solref, -1, 0)
    dmin, dmax, width, mid, power = np.moveaxis(solimp, -1, 0)
    dmin, dmax, mid = (np.clip(param, .0001, .9999) for param in (dmin, dmax, mid))
    power = np.maximum(power, 1)
    mixed = (timeconst > 0) != (dampratio > 0)
    timeconst = np.where(mixed, .02, timeconst)
    dampratio = np.where(mixed, 1, dampratio)
    standard = timeconst > 0
    if not m.opt.disableflags & DisableBit.REFSAFE:
        timeconst = np.where(standard, np.maximum(timeconst, solref.dtype.type(2 * m.opt.timestep)), timeconst)
    stiffness = np.where(standard, 1 / np.maximum((dmax * timeconst * dampratio)**2, _MINVAL), -timeconst / dmax**2)
    damping = np.where(standard, 2 / np.maximum(dmax * timeconst, _MINVAL), -dampratio / dmax)

    distance = np.minimum(np.abs(pos_imp), np.maximum(width, 0)) / np.maximum(width, _MINVAL)
    lower = mid * np.minimum(distance / mid, 1)**power
    upper = 1 - (1 - mid) * np.minimum((1 - distance) / (1 - mid), 1)**power
    curve = np.where(distance <= mid, lower, upper)
    impedance = np.where(distance >= 1, dmax, dmin + curve * (dmax - dmin))
    return stiffness, damping, np.where(width <= _MINVAL, .5 * (dmin + dmax), impedance)


def finish(m, d):
    stiffness, damping, imp = kbi(m, d.efc_solref, d.efc_solimp, d.efc_pos_imp)
    resistance = np.maximum(d.efc_invweight * (1 - imp) / imp, _MINVAL)
    velocity = (d.efc_J @ d.qvel[..., None])[..., 0]
    aref = -damping * velocity - stiffness * imp * (d.efc_pos - d.efc_margin)
    _jdotv.subtract(m.cast(d.dtype), d, aref)
    return d.replace(efc_D=1 / resistance, efc_aref=np.where(d.efc_active, aref, 0))


def run(m, d):
    m = m.cast(d.dtype)
    friction_done = False
    for family in layout_constraint.families(m):
        segment = family
        if family in ('friction_dof', 'friction_tendon'):
            if friction_done:
                continue
            segment = 'friction'
            friction_done = True
        module = f'constraint_{segment}'
        try:
            writer = ops.locate(module, 'reference')
        except ops.MissingOperator as error:
            if not error.concerns(module, 'reference'):
                raise
            raise MissingSegment(f'Missing {ops.label(module, "reference")} for constraint family {family}') from error
        d = writer.run(m, d)
    return finish(m, d)
