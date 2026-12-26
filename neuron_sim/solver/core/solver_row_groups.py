"""Static solver spans. Only device-side efc_active determines row validity."""

from dataclasses import dataclass
from itertools import groupby
from operator import index
from typing import ClassVar

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.types import ConstraintType as CT

OPERATOR = Operator(
    name="solver_row_groups",
    summary="Static solver spans per constraint object or contact slot.",
    reference=(),
    kernel=(),
    static=(),
    host=("Parameters", "RowGroup", "SolverRowGroups", "make_solver_row_groups"),
    device_entry=None,
    status="reference",
    internal=False,
)


@dataclass(frozen=True)
class Parameters:
    """Assembly sources indexed by efc_id (model object or runtime contact slot)."""

    solref: str
    solimp: str
    frictionloss: str | None = None
    friction: str | None = None
    solreffriction: str | None = None


_PARAMETERS = {
    CT.EQUALITY: Parameters('eq_solref', 'eq_solimp'),
    CT.FRICTION_DOF: Parameters('dof_solref', 'dof_solimp', 'dof_frictionloss'),
    CT.FRICTION_TENDON: Parameters('tendon_solref_fri', 'tendon_solimp_fri', 'tendon_frictionloss'),
    CT.LIMIT_JOINT: Parameters('jnt_solref', 'jnt_solimp'),
    CT.LIMIT_TENDON: Parameters('tendon_solref_lim', 'tendon_solimp_lim'),
    CT.CONTACT_FRICTIONLESS: Parameters('contact_solref', 'contact_solimp'),
    CT.CONTACT_PYRAMIDAL: Parameters('contact_solref', 'contact_solimp', friction='contact_friction'),
    CT.CONTACT_ELLIPTIC: Parameters('contact_solref', 'contact_solimp', friction='contact_friction',
                                    solreffriction='contact_solreffriction'),
}


@dataclass(frozen=True)
class RowGroup:
    """One object or contact slot; bounds are absolute, stop is exclusive."""

    family: str
    efc_type: CT
    efc_id: int
    start: int
    stop: int
    contact_dim: int | None
    efc_active: ClassVar[str] = 'efc_active'
    row_fields: ClassVar[tuple[str, ...]] = ('efc_J', 'efc_D', 'efc_aref', efc_active)

    @property
    def width(self):
        return self.stop - self.start

    @property
    def parameters(self):
        return _PARAMETERS[self.efc_type]

    @property
    def solver_fields(self):
        """Row ports, plus slot-indexed friction only for coupled elliptic cones."""
        if self.parameters.frictionloss:
            return (*self.row_fields, 'efc_frictionloss')
        if self.efc_type == CT.CONTACT_ELLIPTIC:
            return (*self.row_fields, 'contact_friction')
        return self.row_fields

    def rows(self, offset=0, count=None):
        """Translate a group-local read without clipping into another group."""
        offset = index(offset)
        count = self.width - offset if count is None else index(count)
        if offset < 0 or count < 1 or offset + count > self.width:
            raise IndexError(f'{self.family}: read outside group width {self.width}')
        return slice(self.start + offset, self.start + offset + count)


@dataclass(frozen=True)
class SolverRowGroups:
    nefc_max: int
    groups: tuple[RowGroup, ...]


def _build(model):
    layout = make_constraint_layout(model)
    dims = make_contact_layout(model).contact_dim
    groups = []
    start = 0
    for family in layout.families:
        kind = CT(layout.efc_type[family.rows.start])
        for obj, rows in groupby(layout.efc_id[family.rows]):
            obj = int(obj)
            stop = start + sum(1 for _ in rows)
            if layout.starts[kind, obj] != start:
                raise ValueError(f'{family.name}: inconsistent start for object {obj}')
            dim = None
            if kind >= CT.CONTACT_FRICTIONLESS:
                dim = int(dims[obj])
                width = 2 * (dim - 1) if kind == CT.CONTACT_PYRAMIDAL else dim
                if layout.contact_efc_address[obj] != start or stop - start != width:
                    raise ValueError(f'{family.name}: inconsistent contact span for slot {obj}')
            groups.append(RowGroup(family.name, kind, obj, start, stop, dim))
            start = stop
    if start != layout.nefc_max:
        raise ValueError('incomplete constraint row coverage')
    return SolverRowGroups(layout.nefc_max, tuple(groups))


def make_solver_row_groups(model):
    """Describe all permitted rows, including currently inactive ones, once per model."""
    return model.cache((__name__, 'groups'), lambda: _build(model))
