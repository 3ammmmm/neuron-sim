"""Restore fixed solver order from this frame's assembled rows, then scatter forces back."""

import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.solver.core.cone_step.static import BINDING as BINDING
from neuron_sim.solver.core.cone_step.static import ConeGroups, ConeStep, group_layout
from neuron_sim.solver.core.solver_common import reference as _solver
from neuron_sim.solver.cg.solve_cg import reference as solve_cg
from neuron_sim.solver.newton.solve_newton import reference as solve_newton
from neuron_sim.contact.core.contact_force import contact_force
from neuron_sim.types import SolverType


def _order(model, data, row_index):
    layout = make_constraint_layout(model)
    shape = (data.nenv, layout.nefc_max)
    if data.efc_id.shape != shape or data.efc_type.shape != shape:
        raise ValueError('wrong constraint row count')
    if row_index is None:
        fixed = np.lexsort((layout.efc_id, layout.efc_type))
        order = np.lexsort((data.efc_id, data.efc_type))[:, np.argsort(fixed)]
    else:
        index = np.asarray(row_index)
        if index.shape != shape or index.dtype.kind not in 'iu':
            raise ValueError('expected integer row_index per environment and row')
        order = np.argsort(index, axis=1)
        if not np.all(np.take_along_axis(index, order, axis=1) == np.arange(layout.nefc_max)):
            raise ValueError('row_index must be a permutation')
    if (np.any(np.take_along_axis(data.efc_id, order, axis=1) != layout.efc_id)
            or np.any(np.take_along_axis(data.efc_type, order, axis=1) != layout.efc_type)):
        raise ValueError('constraint type, owner or row count mismatch')
    return order


def _groups(model, data, order):
    contacts = make_contact_layout(model)
    rows, pair = group_layout(model)
    if data.contact_dim.shape != (data.nenv, contacts.ncon_max) or np.any(data.contact_dim != contacts.contact_dim):
        raise ValueError('contact dimension mismatch')
    present = data.contact_cand >= 0
    cand = data.contact_cand[present]
    if np.any(cand >= pair.size):
        raise ValueError('unknown contact candidate')
    ordered = np.sort(data.contact_cand, axis=1)
    if np.any((ordered[:, 1:] >= 0) & (ordered[:, 1:] == ordered[:, :-1])):
        raise ValueError('duplicate contact candidate')
    if (np.any(contacts.pair_dim[pair[cand]] != data.contact_dim[present]) or
            np.any(np.sort(contacts.pair_geom[pair[cand]]) != np.sort(data.contact_geom[present]))):
        raise ValueError('candidate does not match contact identity')
    source = np.pad(order, ((0, 0), (0, 1)), constant_values=-1)[:, rows]
    valid = source >= 0
    enabled = np.pad(data.efc_active, ((0, 0), (0, 1)))[np.arange(data.nenv)[:, None, None], source]
    active = enabled[..., 0]
    if np.any(active & ~present) or np.any(enabled != (active[..., None] & valid)):
        raise ValueError('active rows require a complete contact group')
    friction = np.where(active[..., None] & (np.arange(5) < data.contact_dim[..., None] - 1),
                        data.contact_friction, 0)
    return ConeGroups(data.contact_cand, data.contact_geom, data.contact_dim, friction, source, valid, active)


def cone_step(model, data, *, row_index=None, qacc=None):
    """Solve or evaluate at qacc. Supply input→fixed row_index if reordering within an owner."""
    order = _order(model, data, row_index)
    groups = _groups(model, data, order)
    env = np.arange(data.nenv)[:, None]
    active = data.efc_active[env, order]
    fields = {}
    for name in ('efc_J', 'efc_D', 'efc_aref', 'efc_frictionloss'):
        values = getattr(data, name)[env, order]
        fields[name] = np.where(active[..., None] if values.ndim == 3 else active, values, 0)
    fixed = data.replace(**fields, efc_active=active, contact_friction=groups.contact_friction)
    if qacc is not None:
        context = _solver.init_context(model, fixed, qacc)
        solved = fixed.replace(qacc=qacc, efc_force=context.efc_force, qfrc_constraint=context.qfrc_constraint)
    elif model.opt.solver == SolverType.NEWTON:
        solved = solve_newton.run(model, fixed)
    elif model.opt.solver == SolverType.CG:
        solved = solve_cg.run(model, fixed)
    else:
        raise NotImplementedError(f'cone_step: solver={model.opt.solver}')
    output = {name: getattr(solved, name) for name in BINDING.writes}
    force = np.empty_like(solved.efc_force)
    force[env, order] = solved.efc_force
    output['efc_force'] = force
    return ConeStep(data.replace(**output), groups, contact_force(model, solved))


def run(m, d):
    return cone_step(m, d).data
