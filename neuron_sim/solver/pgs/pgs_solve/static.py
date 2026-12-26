"""Fixed-layout PGS solve and its two replace-on-commit histories."""

from neuron_sim.runtime.layout import FieldSpec
from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.plan import StepExtension
from neuron_sim.types import Binding


def _rows(model):
    layout = make_constraint_layout(model)
    return layout.ne + layout.nf + layout.nl


def _contacts(model):
    return len(make_constraint_layout(model).contact_efc_address)


def _field(name, shape, kind='real'):
    return FieldSpec(name, shape, kind, 'solve', name)


STATE = (
    _field('pgs_type', (_rows,), 'int'),
    _field('pgs_id', (_rows,), 'int'),
    _field('pgs_direction', (_rows,), 'int'),
    _field('pgs_valid', (_rows,), 'bool'),
    _field('pgs_impulse', (_rows,)),
    _field('pgs_timestep', ()),
    _field('pgs_contact_id', (_contacts,), 'int'),
    _field('pgs_contact_valid', (_contacts,), 'bool'),
    _field('pgs_contact_frame', (_contacts, 3, 3)),
    _field('pgs_contact_impulse', (_contacts, 6)),
)
HISTORY = tuple(spec.name for spec in STATE)
# ``cinert`` carries per-environment body records (``ns.rigid.Options(body_override=...)``, ``ns.randomize``):
# the kernel reads it only when the model declares them, and otherwise takes the model's body mass and inertia.
# ``efc_force`` gets the row forces of the step, impulse / dt in the assembled row encoding.
BINDING = Binding('pgs_solve', (
    'qLD', 'qLDiagInv', 'qacc_smooth', 'qvel', 'cdof', 'cvel', 'subtree_com', 'xipos', 'ximat',
    'efc_type', 'efc_id', 'efc_active', 'efc_J', 'efc_aref', 'efc_frictionloss',
    'contact_cand', 'contact_geom', 'contact_dim', 'contact_frame', 'contact_pos', 'contact_friction',
    *HISTORY, 'cinert',
), ('qacc', 'qfrc_constraint', *HISTORY, 'efc_force'))
EXTENSION = StepExtension(BINDING, 'solve', state=STATE)
