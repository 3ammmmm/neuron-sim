"""CPU-only elastic PIC inputs and per-entry references for the MPM comparison."""

from dataclasses import dataclass

import numpy as np

from neuron_sim.mpm.core import mpm_step_state as state
from tests.mpm.core.test_mpm_step_entry import _reference, _scene


@dataclass(frozen=True)
class Frame:
    number: int
    reset: np.ndarray
    entry: dict
    expected: dict

    @property
    def identities(self):
        """Trace keys in active slot order, independent of physical slot number."""
        rows, slots = np.nonzero(self.entry['particle_valid'])
        return tuple((self.number, int(self.entry['env_id'][row]), int(self.entry['particle_id'][row, slot]))
                     for row, slot in zip(rows, slots, strict=True))


class MpmFrames:
    """Build independent snapshots or drive the same events from actual commits."""

    def __init__(self, nenv=1):
        self.model, self.layout, self.initial = _scene(nenv)
        self.initial.particle_position[:, 1, 0] = .40625
        reverse = slice(1, None, 2)
        position = self.initial.particle_position
        position[reverse, :2, 0] = 1 - position[reverse, :2, 0]
        self.initial.particle_velocity[reverse, :2, 0] *= -1

    def _reset(self, number):
        return (number == 4) & (np.arange(self.initial.nenv) % 2 == 1)

    def incoming(self, number, previous=None):
        """Prepare a complete enable-compatible input, not a physics update."""
        if number not in range(1, 6) or (number == 1) != (previous is None):
            raise ValueError('expected frames 1..5 and a previous commit after frame 1')
        if previous is not None:
            self.layout.validate(previous, self.layout.axes)
        reset = self._reset(number)
        entry = {}
        for name, axes in self.layout.axes.items():
            initial = getattr(self.initial, name)
            if name in state.CLEAR:
                entry[name] = np.zeros_like(initial)
                continue
            value = (initial if previous is None else previous[name]).copy()
            if number == 3 and axes[1:2] == ('particle',):
                value[:, [1, 2]] = value[:, [2, 1]]
            value[reset] = initial[reset]
            entry[name] = value
        return entry

    def replay(self, number, actual):
        """Recompute all stages from the supplied entry, never from a saved target."""
        self.layout.validate(actual, self.layout.axes)
        if not np.array_equal(actual['grid_position'], self.initial.grid_position):
            raise ValueError('expected the fixed scene grid_position')
        entry = {name: value.copy() for name, value in actual.items()}
        result = _reference(self.model, self.layout, self.initial.replace(**entry))
        expected = {name: getattr(result, name).copy() for name in self.layout.shapes}
        return Frame(number, self._reset(number), entry, expected)

    def __iter__(self):
        previous = None
        for number in range(1, 6):
            frame = self.replay(number, self.incoming(number, previous))
            previous = {name: value.copy() for name, value in frame.expected.items()}
            yield frame
