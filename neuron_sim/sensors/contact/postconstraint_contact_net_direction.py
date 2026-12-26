"""Body and force-only CONTACT outputs from one resident solver snapshot.

``cfrc_ext`` here is the contact plus applied wrench only: no equality, spatial tendon or
``contact_adhesion`` terms. When the step also runs ``rne_postconstraint`` (a model with an
accelerometer, force, torque or frame acceleration sensor), that segment owns the full ``cfrc_ext``
and this kernel writes only ``sensordata``.
"""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime import conv as _conv
from neuron_sim.runtime.plan import SENSOR_FAMILIES
from neuron_sim.contact.core import fixed_slot_body_contact_force as _fixed_slot_body_contact_force
from neuron_sim.solver.postconstraint import post_user_wrench as _post_user_wrench
from neuron_sim.sensors.contact.contact_netforce_writeback import kernel as contact_netforce_writeback
from neuron_sim.types import Binding, ConeType, DisableBit
from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="postconstraint_contact_net_direction",
    summary="Body contact wrenches and force-only contact sensor outputs from one resident solver snapshot.",
    reference=(),
    kernel=("build", "BINDING", "emit", "sbuf_bytes"),
    static=(),
    host=(),
    device_entry=None,
    status="simulator",
    internal=False,
)

BINDING = Binding('postconstraint_contact_net_direction',
                  ('xfrc_applied', 'xipos', 'subtree_com', 'sensordata', 'contact_cand', 'efc_active',
                   'contact_dim', 'efc_force', 'contact_frame', 'contact_pos', 'contact_geom', 'contact_friction'),
                  ('cfrc_ext', 'sensordata'))


def _postconstraint_in_step(model):
    """True when the step plan runs ``rne_postconstraint``, which then writes the full ``cfrc_ext``."""
    if model.opt.disableflags & DisableBit.SENSOR:
        return False
    kinds = {int(kind) for kind in SENSOR_FAMILIES['sensor_acc_frame'][1]}
    return any(int(kind) in kinds for kind in model.sensor_type)


def emit(cx, model):
    """Borrow fixed rows or caller-provided efc_address; return the owned contact-only wrench.

    Writes ``cfrc_ext`` (contact plus applied wrenches) only when the caller provides that field;
    without it, only the CONTACT sensors are written and the return value is None.
    """
    fields = cx.fields
    if 'cfrc_ext' not in fields:
        if model.nsensordata:
            contact_netforce_writeback.emit(cx, model)
        return None
    starts = make_constraint_layout(model).contact_efc_address
    fixed = 'efc_address' not in fields and any(start >= 0 for start in starts)
    if fixed:
        fields['efc_address'] = contact_netforce_writeback._fixed_addresses(cx, starts)
    inputs = (fields.get(name) for name in _fixed_slot_body_contact_force.BINDING.reads)
    contact = _fixed_slot_body_contact_force.emit(cx, model, *inputs)
    if model.nsensordata:
        contact_netforce_writeback.emit(cx, model)
    if fixed:
        cx.release(fields.pop('efc_address'))
    user = _post_user_wrench.emit(cx, model, fields['xfrc_applied'], fields['xipos'], fields['subtree_com'])
    cx.issue('add', fields['cfrc_ext'], contact, user)
    cx.release(user)
    return contact


def _build(model, group):
    cx = _conv.Context(group)
    layout = make_constraint_layout(model)
    count = len(layout.contact_efc_address)
    bodies = model.nbody
    body = not _postconstraint_in_step(model)
    sizes = {'xfrc_applied': (bodies, 6), 'xipos': (bodies, 3), 'subtree_com': (bodies, 3)} if body else {}
    if model.nsensordata:
        sizes['sensordata'] = (model.nsensordata, 1)
    if any(start >= 0 for start in layout.contact_efc_address):
        sizes.update(contact_cand=(count, 1), efc_active=(layout.nefc_max, 1), contact_dim=(count, 1),
                     efc_force=(layout.nefc_max, 1), contact_frame=(count, 9), contact_geom=(count, 2))
        if body:
            sizes['contact_pos'] = (count, 3)
        if model.opt.cone == ConeType.PYRAMIDAL:
            sizes['contact_friction'] = (count, 5)
    integer = {'contact_cand', 'contact_geom', 'contact_dim', 'efc_active'}
    names = tuple(name for name in BINDING.reads if name in sizes)
    for name in names:
        cx.fields[name] = cx.temp(*sizes[name], nl.int32 if name in integer else nl.float32)
    if body:
        cx.fields['cfrc_ext'] = cx.temp(bodies, 6)
    contact = emit(cx, model)
    if contact is not None:
        cx.release(contact)
    outputs = tuple(name for name in BINDING.writes if name in cx.fields)
    destinations = tuple(cx.fields[name].slot for name in outputs)
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    cx.instructions['DMA'] += len(names) + len(outputs)

    @nki.jit
    def kernel(applied=None, xipos=None, com=None, fourth=None, fifth=None, sixth=None, seventh=None, eighth=None,
               ninth=None, tenth=None, eleventh=None, twelfth=None):
        inputs = (applied, xipos, com, fourth, fifth, sixth, seventh, eighth, ninth, tenth, eleventh, twelfth)
        tiles = [nl.ndarray(shape, dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
        for index in range(len(names)):
            nisa.dma_copy(dst=tiles[index], src=inputs[index])
        contact_netforce_writeback.execute_ops(tiles, ops)
        results = []
        for slot in destinations:
            output = nl.ndarray(shapes[slot], nl.float32, buffer=nl.shared_hbm)
            nisa.dma_copy(dst=output, src=tiles[slot])
            results.append(output)
        return tuple(results)

    types = tuple(np.int32 if name in integer else np.float32 for name in names)
    return _conv.Kernel(BINDING.segment, BINDING.reads, BINDING.writes, group, cx.instructions, cx.peak,
                        kernel, shapes[:len(names)], types, input_names=names, output_names=outputs)


def build(m, G=1):
    return m.cache((__name__, G), lambda: _build(m, G))


def sbuf_bytes(m, G=1):
    return build(m, G).sbuf_peak
