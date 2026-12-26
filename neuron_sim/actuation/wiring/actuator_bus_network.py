"""Force-stage member ``actuator_bus_network``: DC drives fed by a resistive distribution network.

Drive ``i`` is actuator ``actuators[i]`` (default: actuators ``0 .. len(actuator_node) - 1``) at network
node ``actuator_node[i]``. Its back EMF is ``torque_constant * actuator_velocity`` and its force
``torque_constant * current``; actuators not on the network keep their force. State
``actuator_bus_network_current`` (per drive), ``_node_voltage``, ``_line_current`` and ``_source_power``.
"""

import numpy as np

from neuron_sim import ops

STAGE = 'force'
READS = ()
CONSTANTS = ('nnode', 'source_node', 'source_voltage', 'line_nodes', 'line_resistance', 'actuator_node',
             'actuator_resistance', 'current_limit', 'torque_constant')
OPTIONAL = ('actuators', 'iterations', 'line_enabled')


def state(constants):
    return (('current', (len(np.asarray(constants['actuator_node'])),), 'real'),
            ('node_voltage', (int(constants['nnode']),), 'real'),
            ('line_current', (len(np.asarray(constants['line_nodes'])),), 'real'),
            ('source_power', (len(np.asarray(constants['source_node'])),), 'real'))


def _actuators(actuator_node, optional):
    return np.asarray(optional.get('actuators', np.arange(len(np.asarray(actuator_node)))))


def check(model, constants):
    from neuron_sim.errors import OptionsError

    actuators = _actuators(constants['actuator_node'], constants)
    if (actuators.shape != np.asarray(constants['actuator_node']).shape or actuators.dtype.kind not in 'iu'
            or np.unique(actuators).size != actuators.size or np.any((actuators < 0) | (actuators >= model.nu))):
        raise OptionsError('actuation Options.inserts: actuator_bus_network needs one distinct actuator index per '
                           'drive node')


def apply(m, d, ctrl, force, state, *, nnode, source_node, source_voltage, line_nodes, line_resistance,
          actuator_node, actuator_resistance, current_limit, torque_constant, **optional):
    candidate = force['actuator_force']
    dtype = candidate.dtype
    actuators = _actuators(actuator_node, optional)
    constant = np.asarray(torque_constant, dtype=dtype)
    voltage = np.broadcast_to(np.asarray(source_voltage, dtype=dtype), (d.nenv, len(np.asarray(source_node))))
    extra = {key: optional[key] for key in ('iterations', 'line_enabled') if key in optional}
    result = ops.reference('actuator_bus_network')(
        int(nnode), np.asarray(source_node), voltage, np.asarray(line_nodes), line_resistance,
        np.asarray(actuator_node), constant * d.actuator_velocity[:, actuators], actuator_resistance,
        current_limit, **extra)
    after = candidate.copy()
    after[:, actuators] = constant * result.actuator_current
    return ({'actuator_force': after},
            {'current': result.actuator_current, 'node_voltage': result.node_voltage,
             'line_current': result.line_current, 'source_power': result.source_power})
