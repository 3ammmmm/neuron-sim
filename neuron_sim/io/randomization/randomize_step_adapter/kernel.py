"""Use the randomization step's NKI program with the public signed-word layout."""

import nki.language as nl

from neuron_sim.runtime import conv as _conv
from neuron_sim.io.randomization.randomize_step import kernel as randomize_step
from neuron_sim.io.randomization.randomize_step_adapter.static import BINDING, unpack


class _Adapter(_conv.Kernel):
    def simulate(self, data):
        record = unpack(self.model, data)
        return data.replace(**self.model.stat['randomize_config'].pack(self.program.simulate(record)))


def build(model, G=1):
    config = model.stat['randomize_config']
    if config.dtype != nl.float32:
        raise TypeError('NKI randomization requires float32')
    program = randomize_step.build(config, G)
    adapter = _Adapter(BINDING.segment, BINDING.reads, BINDING.writes, G, program.instructions,
                       program.sbuf_peak, program.function, program.shapes, program.dtypes,
                       program.input_names, program.output_names)
    adapter.model, adapter.program = model, program
    return adapter
