"""TOUCH segment contract and static normal-force row ranges."""

from neuron_sim.runtime.layout_constraint import make_constraint_layout
from neuron_sim.runtime.layout_contact import make_contact_layout
from neuron_sim.types import Binding, ConeType, SensorType

BINDING = Binding('sensor_touch', ('sensordata', 'site_xpos', 'site_xmat', 'contact_cand', 'contact_geom',
                                   'contact_pos', 'contact_frame', 'efc_active', 'efc_force'),
                  ('sensordata',), sensor_types=(SensorType.TOUCH,))


def normal_rows(model):
    addresses = make_constraint_layout(model).contact_efc_address
    dims = make_contact_layout(model).contact_dim
    pyramid = model.opt.cone == ConeType.PYRAMIDAL
    for slot, (start, dim) in enumerate(zip(addresses, dims, strict=True)):
        if start >= 0:
            width = 2 * (int(dim) - 1) if pyramid and dim > 1 else 1
            yield slot, int(start), width
