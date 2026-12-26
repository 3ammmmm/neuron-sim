"""Checkpoint whole simulator plans. Run with python -m tools.trajectory_shards."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from neuron_sim import ops
from neuron_sim.runtime import flags, launcher, loader, plan
from tests.support import fixtures as testing
from neuron_sim.types import IntegratorType, SolverType


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, default=lambda item: item.tolist())


def _arrays(data):
    return {name: value for name, value in vars(data).items() if isinstance(value, np.ndarray)}


def _digest(arrays):
    digest = hashlib.sha256()
    for name, array in sorted(arrays.items()):
        digest.update(_json([name, array.dtype.str, array.shape]).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _check_kernel(record):
    if (record.get('executed') != 'simulator' or not record.get('kernel')
            or not record.get('kernel_module', '').endswith('.kernel')
            or not isinstance(record.get('instructions'), dict) or 'sbuf_peak' not in record):
        raise ValueError('invalid simulator launch')
    for child in record.get('steps', []):
        _check_kernel(child)


class Trajectory:
    """Bind both resume and verification to independently supplied model and initial state."""

    def __init__(self, model, initial, env_ids, total, recipe=None):
        env_ids = list(env_ids)
        if type(total) is not int or total <= 0 or model.dtype != np.float32 or initial.dtype != np.float32:
            raise ValueError('expected positive step count and float32 model/data')
        if not env_ids or len(env_ids) != initial.nenv or len(set(env_ids)) != initial.nenv:
            raise ValueError('expected one unique identity per environment')
        self.model = model
        self.initial = initial
        self.total = total
        self.steps = plan.build_plan(model).steps
        self.identity = _json(dict(version=1, device='sim', dtype='float32', recipe=recipe, total=total,
                                   env_ids=env_ids, sizes=dict(model.sizes), stat=dict(model.stat),
                                   model=_digest(model.arrays), options=asdict(model.opt),
                                   initial=_digest(_arrays(initial)), plan=[asdict(step) for step in self.steps]))

    def _check_trace(self, trace, count):
        if (not trace or trace.get('segment') != 'plan' or trace.get('device') != 'sim'
                or trace.get('execution') != 'simulator' or trace.get('nstep') != count
                or len(trace.get('steps', [])) != count * len(self.steps)):
            raise ValueError('incorrect plan or step count')
        for step, record in zip(self.steps * count, trace['steps'], strict=True):
            if record.get('segment') != step.name or record.get('device') != 'sim':
                raise ValueError(f'unexpected dispatch for {step.name}')
            if step.kind != 'segment':
                if record.get('execution') != 'host' or record.get('kernel') is not None:
                    raise ValueError('incorrect host operation')
                continue
            name = ops.label(step.name, 'kernel')
            if (record.get('execution') != 'simulator' or record.get('kernel') != name
                    or record.get('kernel_module') != name):
                raise ValueError(f'incorrect kernel for {step.name}')
            _check_kernel(record)
            if step.name == 'solve_cg':
                leaves = ['cg_start']
                if self.model.nv and self.initial.efc_active.size:
                    leaves += ['cg_iteration'] * self.model.opt.iterations
                    if self.model.opt.tolerance:
                        leaves.append('cg_diagnostics')
                if [leaf['kernel'] for leaf in record['steps']] != leaves * ((self.initial.nenv + 127) // 128):
                    raise ValueError('CG launch budget mismatch')

    def _check_state(self, data):
        arrays = _arrays(data)
        if (data.flags & (1 << flags.bit('BAD_STATE'))).any():
            raise ValueError('BAD_STATE')
        for name, expected in _arrays(self.initial).items():
            value = arrays[name]
            if value.shape != expected.shape or value.dtype != expected.dtype or not np.isfinite(value).all():
                raise ValueError(f'invalid state field {name}')
        return _digest(arrays)

    def _check_advance(self, previous, data, count, trace):
        self._check_trace(trace, count)
        clock = previous.time.copy()
        for _ in range(count):
            clock += np.float32(self.model.opt.timestep)
        if not np.array_equal(clock, data.time):
            raise ValueError('incorrect elapsed time')
        if self.model.opt.integrator == IntegratorType.EULER and not np.array_equal(data.qacc_warmstart, data.qacc):
            raise ValueError('lost Euler warmstart')

    def _save(self, directory, index, start, stop, previous, data, trace):
        record = dict(identity=json.loads(self.identity), index=index, start=start, stop=stop,
                      before=previous, after=self._check_state(data), trace=trace)
        metadata = _json(record)
        path = directory / f'{index:08d}.npz'
        temporary = path.with_suffix('.partial')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, metadata=metadata, checksum=hashlib.sha256(metadata.encode()).hexdigest(),
                                **_arrays(data))
        temporary.replace(path)

    def _prefix(self, directory):
        paths = sorted(directory.glob('*.npz'))
        state = self.initial
        digest = self._check_state(state)
        if digest != json.loads(self.identity)['initial']:
            raise ValueError('initial state changed')
        position = 0
        for index, path in enumerate(paths):
            if path.name != f'{index:08d}.npz':
                raise ValueError('missing or unordered checkpoint')
            with np.load(path, allow_pickle=False) as saved:
                if set(saved.files) != set(_arrays(state)) | {'metadata', 'checksum'}:
                    raise ValueError('incomplete checkpoint')
                metadata = str(saved['metadata'])
                if hashlib.sha256(metadata.encode()).hexdigest() != str(saved['checksum']):
                    raise ValueError('damaged metadata')
                record = json.loads(metadata)
                if _json(record['identity']) != self.identity:
                    raise ValueError('trajectory identity mismatch')
                stop = record['stop']
                if (record['index'] != index or record['start'] != position or type(stop) is not int
                        or not (position < stop <= self.total if index else stop == 0)):
                    raise ValueError('invalid step interval')
                data = state.replace(**{name: saved[name] for name in _arrays(state)})
            after = self._check_state(data)
            if record['before'] != digest or record['after'] != after:
                raise ValueError('broken state chain')
            if index:
                self._check_advance(state, data, stop - position, record['trace'])
            elif after != digest or record['trace'] is not None:
                raise ValueError('incorrect initial checkpoint')
            state, digest, position = data, after, stop
        return len(paths), position, state

    def verify(self, directory):
        """Read only; require the entire requested interval, not just a valid prefix."""
        _, position, state = self._prefix(Path(directory))
        if position != self.total:
            raise ValueError(f'incomplete trajectory: {position}/{self.total}')
        return state

    def run(self, directory, shard_size=1, *, until=None):
        """Resume a validated prefix and commit half-open intervals atomically."""
        until = self.total if until is None else until
        if type(shard_size) is not int or shard_size <= 0 or type(until) is not int or not 0 < until <= self.total:
            raise ValueError('invalid shard size or endpoint')
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        index, start, state = self._prefix(directory)
        if start > until:
            raise ValueError('endpoint precedes committed steps')
        if not index:
            self._save(directory, 0, 0, 0, self._check_state(state), state, None)
            index = 1
        while start < until:
            stop = min(until, start + shard_size)
            before = self._check_state(state)
            data = launcher.run_plan(self.model, state, device='sim', nstep=stop - start)
            trace = launcher.last_run()
            self._check_advance(state, data, stop - start, trace)
            self._save(directory, index, start, stop, before, data, trace)
            index, start, state = index + 1, stop, data
        return state


def boxstack(nenv):
    from tests.support.mujoco_reference import runner

    original = testing.model('boxstack/boxstack.xml')
    original.opt.integrator = int(IntegratorType.EULER)
    original.opt.solver = int(SolverType.CG)
    sources = testing.staged(original, testing.states(original, nenv, seed=19), *(['mj_step'] * 20), 'mj_fwdPosition')
    if any(source.warning.number.any() for source in sources) or not (sources[0].contact.efc_address >= 0).any():
        raise ValueError('invalid boxstack warmup')
    engine = runner.mjref.with_options(original, runner.seglib.get('step').opt)
    model = loader.put_model(engine).cast(np.float32)
    states = [runner.state_only(engine, source) for source in sources]
    initial = loader.put_data(engine, states, model, dtype=np.float32)
    return Trajectory(model, initial, range(nenv), 20, dict(xml='boxstack/boxstack.xml', seed=19, warmup=20))


def main():
    parser = argparse.ArgumentParser(description='boxstack simulator trajectory')
    parser.add_argument('action', choices=['run', 'verify'])
    parser.add_argument('directory', type=Path)
    parser.add_argument('--nenv', type=int, choices=[1, 129], required=True)
    parser.add_argument('--shard-size', type=int, default=1)
    parser.add_argument('--until', type=int, default=20)
    args = parser.parse_args()
    trajectory = boxstack(args.nenv)
    if args.action == 'run':
        trajectory.run(args.directory, args.shard_size, until=args.until)
        if args.until < trajectory.total:
            print(f'prefix: {args.until}/{trajectory.total}')
            return
    result = trajectory.verify(args.directory)
    print(f'verified {trajectory.total} steps, {result.nenv} environments, final SHA256 {_digest(_arrays(result))}')


if __name__ == '__main__':
    main()
