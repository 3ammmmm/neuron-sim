"""Buffers that stay where the path tracer's kernels run, across launches (devices "simulator" and "trainium").

A :class:`Residency` holds named buffers in the layout of ``static.Lanes``: one physical tile per launch, so a
buffer is a list of ``batches`` arrays (simulator) or device tensors (trainium). Kernels read and write buffers by
name with :meth:`Residency.run`; nothing travels between the host and the device unless :meth:`Residency.put` or
:meth:`Residency.get` is called. The resident path tracing loop keeps rays, path throughput, radiance and the film
in one ``Residency`` for all bounces and samples.

- ``'sim'``: every launch goes through ``runtime.executor.launch`` (the NKI simulator). Buffers are host arrays;
  inputs are reshaped to the tile shapes the kernel was built for.
- ``'trn'``: the compiled program of each kernel is launched on core 0 with the device tensors of its input
  buffers; output tensors are allocated once per buffer and launch and reused by later launches into the same
  buffer name (also after :meth:`Residency.swap`). This mirrors the standalone device launch of
  ``runtime.executor`` without its per-launch uploads and downloads.

The transfer counters (``uploads``, ``downloads``, ``bytes_in``, ``bytes_out``) count one copy per launch tile on
both devices; in the simulator they count the copies a trainium run would make, so the transfer behaviour of a
loop can be checked without a device.
"""

from contextlib import nullcontext
from dataclasses import dataclass
from math import prod

import numpy as np

from neuron_sim.runtime import conv
from neuron_sim.runtime import executor
from neuron_sim.runtime.device_names import canonical


@dataclass
class _Buffer:
    """One named buffer: ``parts[b]`` is the tile of launch ``b`` (an array or a device tensor, or None while a
    trainium output tensor is not allocated yet), ``shape`` and ``dtype`` describe every tile."""

    parts: list
    shape: tuple
    dtype: np.dtype

    @property
    def nbytes(self):
        """Bytes of one tile."""
        return prod(self.shape) * self.dtype.itemsize


def _name(value, what):
    if not isinstance(value, str) or not value:
        raise TypeError(f'Residency: {what} must be a non-empty string, got {value!r}')
    return value


def _ports(kernel):
    """The input and output port names of ``kernel``: ``input_names``/``output_names``, else ``reads``/``writes``."""
    reads = kernel.reads if kernel.input_names is None else kernel.input_names
    writes = kernel.writes if kernel.output_names is None else kernel.output_names
    return tuple(reads), tuple(writes)


class Residency:
    """Named buffers that stay on the device that runs the kernels, between launches.

    Parameters
    ----------
    device : str, optional
        ``'sim'`` (``'simulator'``) or ``'trn'`` (``'trainium'``). Default: ``runtime.executor.current()``, the
        device the enclosing ``executor.using`` block selected (``'sim'`` outside any block).

    Raises
    ------
    ValueError
        An unknown device.
    RuntimeError
        ``'trn'`` without a usable Trainium core.

    Notes
    -----
    A buffer has a leading launch axis: ``put`` takes and ``get`` returns ``(batches, ...)`` arrays, for example
    ``Lanes.pack`` results ``(batches, 128, G, 1, width)`` or ``Lanes.tables`` results. Every buffer that one
    :meth:`run` reads has the same number of launches.
    """

    def __init__(self, device=None):
        device = executor.current() if device is None else canonical(device)
        if device not in executor.DEVICES:
            raise ValueError(f'Residency: device must be one of {executor.DEVICES} (or "simulator", "trainium"), '
                             f'got {device!r}')
        self.device = device
        self._buffers = {}
        self._scratch = {}
        self._transfers = {'bytes_in': 0, 'uploads': 0, 'bytes_out': 0, 'downloads': 0}
        self._launches = 0
        if device == 'trn':
            from neuron_sim.runtime import device as adapter
            from neuron_sim.sim import Sim

            self._runtime, self._session = adapter._runtime()
            self._core = adapter._CORE
            self._view = Sim._buffers(self._transfers)

    # -- counters -------------------------------------------------------------------------------------------

    @property
    def launches(self):
        """Kernel launches made by :meth:`run` (one per launch tile)."""
        return self._launches

    @property
    def uploads(self):
        """Host-to-device copies made by :meth:`put` (one per launch tile)."""
        return self._transfers['uploads']

    @property
    def downloads(self):
        """Device-to-host copies made by :meth:`get` (one per launch tile)."""
        return self._transfers['downloads']

    @property
    def bytes_in(self):
        """Bytes copied to the device by :meth:`put`."""
        return self._transfers['bytes_in']

    @property
    def bytes_out(self):
        """Bytes copied from the device by :meth:`get`."""
        return self._transfers['bytes_out']

    # -- buffers --------------------------------------------------------------------------------------------

    def names(self):
        """The buffer names, in the order they were first stored."""
        return tuple(self._buffers)

    def _buffer(self, name):
        try:
            return self._buffers[name]
        except KeyError:
            raise KeyError(f'Residency: no buffer named {name!r}; buffers: {", ".join(self._buffers) or "none"}') \
                from None

    def put(self, name, physical):
        """Store ``physical`` ``(batches, ...)`` under ``name``, replacing any buffer of that name.

        On trainium every launch tile is uploaded (one counted copy each); a buffer of the same name with the same
        number of tiles, tile bytes and dtype keeps its device tensors and is overwritten in place. In the
        simulator the tiles are copied.
        """
        _name(name, 'a buffer name')
        array = np.asarray(physical)
        if array.ndim < 1:
            raise ValueError(f'Residency.put: {name!r} needs a leading launch axis, got a scalar')
        shape, dtype, count = tuple(array.shape[1:]), array.dtype, array.shape[0]
        if self.device == 'sim':
            parts = [np.array(array[batch], order='C', copy=True) for batch in range(count)]
            self._transfers['uploads'] += count
            self._transfers['bytes_in'] += array.nbytes
            self._buffers[name] = _Buffer(parts, shape, dtype)
            return
        old = self._buffers.get(name)
        nbytes = prod(shape) * dtype.itemsize
        reuse = old is not None and len(old.parts) == count and old.nbytes == nbytes and old.dtype == dtype \
            and all(part is not None for part in old.parts)
        parts = []
        for batch in range(count):
            tile = np.ascontiguousarray(array[batch])
            if reuse:
                parts.append(self._view.write(tensor=old.parts[batch], array=tile))
            else:
                parts.append(self._view.write(array=tile, name=name, core=self._core))
        self._buffers[name] = _Buffer(parts, shape, dtype)

    def get(self, name):
        """Return the buffer ``name`` as a host array ``(batches, ...)``.

        On trainium every launch tile is downloaded (one counted copy each). The result is a copy on both devices.
        """
        buffer = self._buffer(name)
        if any(part is None for part in buffer.parts):
            raise RuntimeError(f'Residency.get: buffer {name!r} has launches that never ran')
        if self.device == 'sim':
            parts = [np.asarray(part).reshape(buffer.shape) for part in buffer.parts]
            self._transfers['downloads'] += len(parts)
            self._transfers['bytes_out'] += sum(part.nbytes for part in parts)
        else:
            parts = [np.asarray(self._view.read(part)).reshape(buffer.shape) for part in buffer.parts]
        if not parts:
            return np.empty((0, *buffer.shape), buffer.dtype)
        return np.stack(parts)

    def swap(self, a, b):
        """Exchange the contents of the buffers ``a`` and ``b`` (both must exist); no data moves."""
        first, second = self._buffer(a), self._buffer(b)
        self._buffers[a], self._buffers[b] = second, first

    def drop(self, *names):
        """Release the named buffers; with no names, release every buffer. Device tensors are freed by the runtime
        when their handles are gone."""
        if not names:
            self._buffers.clear()
            self._scratch.clear()
            return
        for name in names:
            self._buffer(name)
        for name in names:
            self._buffers.pop(name, None)

    # -- launches -------------------------------------------------------------------------------------------

    def _plan(self, kernel, inputs, outputs, batches):
        """Check the arguments of one :meth:`run` before anything launches.

        Returns ``(reads, writes, inputs, outputs, count, order)``: the port names, the port maps as dicts, the
        launch count of the input buffers and the launches to run, in order.
        """
        reads, writes = _ports(kernel)
        inputs, outputs = dict(inputs), dict(outputs)
        missing = [port for port in reads if port not in inputs]
        unknown = [port for port in inputs if port not in reads]
        if missing or unknown:
            raise ValueError(f'Residency.run: {kernel.segment} reads {reads}; missing {tuple(missing)}, '
                             f'unknown {tuple(unknown)}')
        unknown = [port for port in outputs if port not in writes]
        if unknown:
            raise ValueError(f'Residency.run: {kernel.segment} writes {writes}; unknown outputs {tuple(unknown)}')
        for port, name in (*inputs.items(), *outputs.items()):
            _name(name, f'the buffer of port {port!r}')
        targets = list(outputs.values())
        if len(set(targets)) != len(targets):
            raise ValueError(f'Residency.run: two outputs of {kernel.segment} write the same buffer: {targets}')
        shared = sorted(set(targets) & set(inputs.values()))
        if shared:
            raise ValueError(f'Residency.run: {kernel.segment} reads and writes the buffers {shared} in one launch; '
                             'write to another buffer and swap')
        if not reads:
            raise ValueError(f'Residency.run: {kernel.segment} has no input port to take the launch count from')
        counts = {name: len(self._buffer(name).parts) for name in inputs.values()}
        count = next(iter(counts.values()))
        if any(value != count for value in counts.values()):
            raise ValueError(f'Residency.run: the input buffers of {kernel.segment} hold different launch counts: '
                             f'{counts}')
        for name in inputs.values():
            if any(part is None for part in self._buffer(name).parts):
                raise RuntimeError(f'Residency.run: input buffer {name!r} has launches that never ran')
        if batches is None:
            order = list(range(count))
        else:
            order = list(dict.fromkeys(int(batch) for batch in batches))
            outside = [batch for batch in order if not 0 <= batch < count]
            if outside:
                raise IndexError(f'Residency.run: launches {outside} outside 0..{count - 1}')
            if len(order) != count:
                for name in targets:
                    old = self._buffers.get(name)
                    if old is None or len(old.parts) != count:
                        raise ValueError(f'Residency.run: running {len(order)} of {count} launches needs an output '
                                         f'buffer {name!r} that already holds {count} launches')
        return reads, writes, inputs, outputs, count, order

    def run(self, kernel, inputs, outputs, *, batches=None):
        """Launch ``kernel`` once per launch tile, reading and writing named buffers.

        Parameters
        ----------
        kernel : runtime.conv.Kernel
            A built kernel. Its input ports are ``kernel.input_names`` (else ``kernel.reads``), its output ports
            ``kernel.output_names`` (else ``kernel.writes``), in the order of its arguments and results.
        inputs : mapping
            Every input port to the name of the buffer it reads.
        outputs : mapping
            Output ports to the names of the buffers they write; ports left out are discarded. An output buffer
            may not be an input of the same call (write to another name and :meth:`swap`).
        batches : iterable of int, optional
            The launch tiles to run, default all. Running some of them needs output buffers that already hold
            every tile; the other tiles keep their values.

        Raises
        ------
        ValueError
            Missing or unknown ports, a shared input and output buffer, input buffers of different launch counts,
            or an input tile whose byte size or dtype differs from the kernel's port (the message names the port).
        KeyError
            An input buffer that does not exist.
        IndexError
            A launch in ``batches`` outside the launch count.

        In the simulator each launch is ``runtime.executor.launch(kernel, *tiles)`` with the tiles reshaped to
        ``kernel.shapes``; on trainium the compiled program runs on the device tensors and nothing is downloaded.
        """
        reads, writes, inputs, outputs, count, order = self._plan(kernel, inputs, outputs, batches)
        if self.device == 'sim':
            self._run_sim(kernel, reads, writes, inputs, outputs, count, order)
        else:
            self._run_trn(kernel, reads, writes, inputs, outputs, count, order)

    def _run_sim(self, kernel, reads, writes, inputs, outputs, count, order):
        shapes, dtypes = kernel.shapes, kernel.dtypes
        if len(shapes) != len(reads):
            raise ValueError(f'Residency.run: {kernel.segment} has {len(reads)} input ports and {len(shapes)} shapes')
        sources = []
        for port, shape, dtype in zip(reads, shapes, dtypes, strict=True):
            buffer = self._buffer(inputs[port])
            dtype = np.dtype(dtype)
            expected = prod(shape) * dtype.itemsize
            if buffer.nbytes != expected or buffer.dtype != dtype:
                raise ValueError(f'Residency.run: input {port} of {kernel.segment} (buffer {inputs[port]!r}) has '
                                 f'{buffer.nbytes} bytes of {buffer.dtype} per launch; the kernel expects '
                                 f'{expected} bytes of {dtype}, shape {tuple(shape)}')
            sources.append((buffer, tuple(shape)))
        results = {port: {} for port in outputs}
        # A simulator Residency inside executor.using('trn') must still launch in the simulator.
        with executor.using('sim') if executor.current() != 'sim' else nullcontext():
            for batch in order:
                args = tuple(buffer.parts[batch].reshape(shape) for buffer, shape in sources)
                values = executor.launch(kernel, *args)
                self._launches += 1
                if not isinstance(values, (tuple, list)):
                    values = (values,)
                if len(values) != len(writes):
                    raise ValueError(f'Residency.run: {kernel.segment} returned {len(values)} outputs for the ports '
                                     f'{writes}')
                for port, value in zip(writes, values, strict=True):
                    if port in results:
                        results[port][batch] = np.asarray(value)
        for port, name in outputs.items():
            tiles = results[port]
            first = next(iter(tiles.values()), None)
            old = self._buffers.get(name)
            if len(order) == count:
                shape = tuple(first.shape) if first is not None else (old.shape if old else ())
                dtype = first.dtype if first is not None else (old.dtype if old else np.dtype(np.float32))
                self._buffers[name] = _Buffer([tiles[batch] for batch in range(count)], shape, dtype)
                continue
            for value in tiles.values():
                if value.nbytes != old.nbytes or value.dtype != old.dtype:
                    raise ValueError(f'Residency.run: output {port} of {kernel.segment} is {value.nbytes} bytes of '
                                     f'{value.dtype}; buffer {name!r} holds {old.nbytes} bytes of {old.dtype}')
            parts = list(old.parts)
            for batch, value in tiles.items():
                parts[batch] = value.reshape(old.shape)
            self._buffers[name] = _Buffer(parts, old.shape, old.dtype)

    def _run_trn(self, kernel, reads, writes, inputs, outputs, count, order):
        executable = executor._compiled(kernel)
        model, sources, targets = executable
        # The program reports merged axes ((1024, 3) for a (128, 8, 1, 3) tile); buffers keep the kernel's shape,
        # the one the simulator returns, so get() gives the Lanes layout on both devices.
        declared = getattr(executable, 'output_shapes', {})
        for key, port in sources.items():
            if key.endswith('.must_alias_input'):
                raise NotImplementedError(f'{kernel.segment}: a kernel with an in-place output cannot run in a '
                                          'Residency')
            info = model.input_tensors_info[key]
            buffer = self._buffer(inputs[port])
            dtype = np.dtype(info.dtype)
            if buffer.nbytes != info.size or buffer.dtype != dtype:
                raise ValueError(f'Residency.run: input {port} of {kernel.segment} (buffer {inputs[port]!r}) has '
                                 f'{buffer.nbytes} bytes of {buffer.dtype} per launch; the compiled kernel expects '
                                 f'{info.size} bytes of {dtype}')
        stores = {}
        for key, port in targets.items():
            info = model.output_tensors_info[key]
            shape, dtype = declared.get(key, tuple(info.shape)), np.dtype(info.dtype)
            if prod(shape) * dtype.itemsize != info.size:
                shape = tuple(info.shape)
            name = outputs.get(port)
            if name is None:
                slot = (port, info.size, dtype)
                stores[key] = self._scratch.get(slot)
                if stores[key] is None or len(stores[key].parts) != count:
                    stores[key] = self._scratch[slot] = _Buffer([None] * count, shape, dtype)
                continue
            old = self._buffers.get(name)
            if old is not None and len(old.parts) == count and old.nbytes == info.size and old.dtype == dtype:
                stores[key] = old
            elif len(order) != count:
                raise ValueError(f'Residency.run: output {port} of {kernel.segment} is {info.size} bytes of {dtype}; '
                                 f'buffer {name!r} holds another layout')
            else:
                stores[key] = _Buffer([None] * count, shape, dtype)
        scope = executor._SCOPE.get()
        for batch in order:
            arguments = {key: self._buffer(inputs[port]).parts[batch].tensor_ref for key, port in sources.items()}
            results = {}
            for key, port in targets.items():
                store = stores[key]
                if store.parts[batch] is None:
                    label = outputs.get(port, port)
                    ref = self._session.allocate_tensor(size=store.nbytes, core_id=self._core, name=label)
                    store.parts[batch] = self._runtime.NrtpyTensor(ref, store.shape, store.dtype, label)
                results[key] = store.parts[batch].tensor_ref
            self._session.execute(model.model_ref, arguments, results)
            self._launches += 1
            if scope is not None:
                scope.launches += 1
        for key, port in targets.items():
            if port in outputs:
                self._buffers[outputs[port]] = stores[key]

    # -- building -------------------------------------------------------------------------------------------

    @staticmethod
    def fit(builders, largest=8):
        """Return the largest power of two ``G <= largest`` for which every ``builder(G)`` builds.

        ``builders`` are callables ``G -> kernel``. A ``runtime.conv.CapacityError`` from any of them halves
        ``G`` and tries again; at ``G = 1`` it propagates. Runs on the host (builders are usually cached).
        """
        builders = tuple(builders)
        if isinstance(largest, bool) or not isinstance(largest, int) or largest < 1:
            raise ValueError(f'Residency.fit: largest must be a positive integer, got {largest!r}')
        G = 1 << (largest.bit_length() - 1)
        while True:
            try:
                for builder in builders:
                    builder(G)
                return G
            except conv.CapacityError:
                if G == 1:
                    raise
                G //= 2
