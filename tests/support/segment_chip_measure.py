"""Collect unsigned Trainium measurements on the MuJoCo reference inputs."""

import argparse
import json
import os
import shutil
import sys
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np

from neuron_sim import ops

ROOT = Path(__file__).resolve().parents[2]


@contextmanager
def harness_path():
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        yield
    finally:
        sys.dont_write_bytecode = previous


with harness_path():
    from tests.support.mujoco_reference import kernel_compare
    from tests.support.mujoco_reference import segments
    from tests.support.mujoco_reference import adapters, metrics, mjref, runner


class ResidentAdapter(adapters.EngineAdapter):
    def get_data(self, model, data):
        from neuron_sim.runtime import layout
        from neuron_sim.runtime import device as _device
        from tests.support import kernel_contract_checks as _testing

        if not isinstance(data, _device.DeviceData):
            return super().get_data(model, data)
        view = _testing.resident_view(model, data)
        table = layout.table(model)
        values = view.read(*self.outputs)
        return {name: table[name].get(model, value) if table[name].get else value
                for name, value in values.items()}


def compare(actual, reference, floor, discrete=False):
    if actual.shape != reference.shape:
        raise ValueError(f'shape mismatch: {actual.shape} vs {reference.shape}')
    if not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise ValueError('NaN or Inf')
    if discrete:
        return {'mismatches': int(np.count_nonzero(actual != reference))}
    if not np.isfinite(floor) or floor <= 0:
        raise ValueError('a floating-point field needs a finite, positive floor')
    delta = np.abs(actual.astype(np.float64) - reference.astype(np.float64))
    scaled = delta / (np.abs(reference.astype(np.float64)) + floor)
    result = {'max_abs': float(delta.max(initial=0)), 'max_rel': float(scaled.max(initial=0)),
              'p99_abs': float(np.percentile(delta, 99)) if delta.size else 0.,
              'p99_rel': float(np.percentile(scaled, 99)) if delta.size else 0.}
    if actual.dtype == reference.dtype:
        bits = np.dtype(f'V{actual.itemsize}')
        result['bit_equal'] = int(np.count_nonzero(actual.view(bits) == reference.view(bits)))
    return result


def run_case(adapter, case):
    seg = case.seg
    undeclared = runner.undeclared_writes(adapter, seg, 'trn')
    fields = kernel_compare.direct_fields(seg, runner.candidate_only(adapter, seg), undeclared)
    for segment in seg.engine_chain():
        writes = adapter.kernel_writes(segment)
        fields.extend(sorted(adapter.binding_writes(segment) or ()) if writes is None else sorted(writes))
    adapter.outputs = list(dict.fromkeys(fields))
    if not adapter.outputs:
        raise ValueError(f'{seg.name}: no output fields')
    outputs = {}
    for device, dtype in [('trn', 'float32'), ('reference', 'float64'), ('reference', 'float32'), ('sim', 'float32')]:
        try:
            got, blocked = runner.execute(adapter, case, dtype, device)
        except (adapters.EngineCrash, adapters.CapacityNA, mjref.MissingPiece) as error:
            detail = str(error).split('Traceback')[0].strip()
            raise RuntimeError(f'{device}/{dtype}: {detail}') from error
        if blocked:
            raise RuntimeError(str(blocked))
        if device in ('trn', 'sim'):
            expected = 'chip' if device == 'trn' else 'simulator'
            if adapter.launcher.last_run()['execution'] != expected:
                raise RuntimeError(f'{device}: unexpected execution backend')
        arrays = {}
        for field in adapter.outputs:
            value = got[field]
            if field in segments.PATH_POINT_FIELDS:
                value = runner.path_view(case, field, value)
            if not np.isfinite(value).all():
                raise ValueError(f'{device}/{dtype}: {field} NaN or Inf')
            arrays[field] = np.asarray(value).copy()
            if outputs and arrays[field].shape != outputs['trn'][field].shape:
                raise ValueError(f'{device}/{dtype}: {field} shape mismatch')
        outputs[dtype if device == 'reference' else device] = arrays
    return [outputs[key] for key in ('float64', 'float32', 'sim', 'trn')]


def review_fields(fields):
    return sorted(name for name, field in fields.items()
                  if field['chip_vs_float32'].get('mismatches', 0) or field['chip_vs_float32'].get('max_rel', 0) >= 1)


def propose(fields):
    hold = bool(review_fields(fields))
    for field in fields.values():
        measured = field['chip_vs_float32']
        multiple = 0 if hold or 'mismatches' in measured else 4
        field.update(multiple=multiple, float32=multiple * measured.get('max_rel', 0.))
    return fields


def summarize(samples, key, model, tolerances):
    fields = {}
    for field in samples[0][-1]:
        double, single, sim, chip = [np.concatenate([sample[index][field].ravel() for sample in samples])
                                     for index in range(4)]
        discrete = field in mjref.INT_FIELDS or single.dtype.kind in 'biu' or field.endswith('_mask')
        floor = 0.
        if not discrete:
            try:
                floor = tolerances.for_model(model).lookup(key, field, 'kernel')[0]
            except mjref.MissingPiece:
                nonzero = np.abs(double[double != 0])
                floor = float(np.median(nonzero)) if nonzero.size else 1.
        fields[field] = {'floor': floor, 'count': int(chip.size),
                         'chip_vs_float32': compare(chip, single, floor, discrete),
                         'sim_vs_chip': compare(sim, chip, floor, discrete),
                         'float32_vs_float64': compare(single, double, floor, discrete)}
    return propose(fields)


def reference_segment(name):
    if name == 'check_state':
        return segments.Segment(name, 'State check', 'reference', '', compute=lambda *_: None)
    if name == 'passive_fluid':
        return replace(segments.get('passive'), name=name, writes=('qfrc_fluid',),
                       opt={'density': 1.2, 'viscosity': .07, 'wind': [.4, -.3, .2]})
    return segments.get(name)


def plans(seg, model, nenv, seed):
    if Path(model).is_file():
        for variant in list(seg.variants) or [None]:
            yield {'xml': str(Path(model).resolve()), 'variant': variant}
    else:
        yield from runner.plan_cases(seg, [model], nenv=nenv, seed=seed, groups=1)


@harness_path()
def measure(name, models, nenv, seed):
    adapters.need_chip()
    if not shutil.which('neuronx-cc'):
        raise RuntimeError('neuronx-cc missing')
    adapter = ResidentAdapter(str(ROOT))
    from neuron_sim.runtime import device as _device
    _device._runtime()
    seg = reference_segment(name)
    tolerances = metrics.Tolerances.load()
    report = {'segment': name, 'chip': {}, 'cases': [], 'nenv': nenv, 'seed': seed}
    if name not in ops.names(internal=True) or not ops.get(name).kernel:
        report['cases'].append({'status': 'no kernel yet'})
        return report
    for source in models:
        model = Path(source).stem if Path(source).is_file() else source
        samples = defaultdict(list)
        for plan in plans(seg, source, nenv, seed):
            row = {'model': model, 'xml': Path(plan['xml']).name, 'variant': plan['variant']}
            report['cases'].append(row)
            try:
                case = runner.build_case(seg, model, plan['xml'], variant=plan['variant'], nenv=nenv, seed=seed)
                if case is None:
                    row['status'] = 'not applicable'
                    continue
                row['key'] = case.key
                samples[case.key].append(run_case(adapter, case))
                row['status'] = 'measured'
            except (RuntimeError, ValueError, mjref.MissingPiece) as error:
                row.update(status='does not run on the chip', reason=f'{type(error).__name__}: {str(error)[:400]}')
        for key, group in samples.items():
            if group:
                report['chip'].setdefault(key, {})[model] = summarize(group, key, model, tolerances)
    return report


def inventory(reports, nenv=128, seed=0):
    kernels = {name for name in ops.names(internal=True) if ops.get(name).kernel}
    public = set(segments.all_public_names())
    rows = {}
    chip = {}
    review = {}
    for report in reports:
        name = report['segment']
        if (report['nenv'], report['seed']) != (nenv, seed):
            raise ValueError(f'{name}: mixed measurement conditions')
        if name in kernels and (not report['cases'] or any(
                case['status'] == 'no kernel yet' for case in report['cases'])):
            raise ValueError(f'{name}: kernel present, fresh measurement required')
        rows.setdefault(name, {'cases': []})['cases'].extend(report['cases'])
        for key, models in report['chip'].items():
            for model, fields in models.items():
                if not fields or model in chip.setdefault(key, {}):
                    raise ValueError(f'{key}/{model}: empty or duplicate measurement')
                chip[key][model] = propose(fields)
                suspect = review_fields(fields)
                if suspect:
                    review.setdefault(key, {})[model] = sorted(suspect)
    for name in sorted(public | kernels):
        if name not in kernels:
            rows[name] = {'status': 'no kernel yet'}
        elif name not in rows:
            if name in public:
                raise ValueError(f'{name}: missing measurement report')
            rows[name] = {'status': 'not a standalone segment',
                          'reason': 'segments.py has no reference-data entry of the same name'}
        else:
            statuses = {case['status'] for case in rows[name]['cases']}
            if 'measured' in statuses:
                status = 'partly measured' if 'does not run on the chip' in statuses else 'measured'
            else:
                status = 'does not run on the chip' if 'does not run on the chip' in statuses else 'not applicable'
            rows[name]['status'] = status
    return {'nenv': nenv, 'seed': seed, 'inventory': rows, 'review': review, 'chip': chip}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--segment', required=True)
    parser.add_argument('--models', nargs='+', required=True)
    parser.add_argument('--nenv', type=int, default=128)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    models = [model for group in args.models for model in group.split(',')]
    if args.nenv < 1 or any(model not in mjref.model_index() and not Path(model).is_file() for model in models):
        parser.error('expected positive nenv and public model names or XML paths')
    with os.fdopen(os.dup(1), 'w') as output:
        os.dup2(2, 1)
        report = measure(args.segment, models, args.nenv, args.seed)
        print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=None if args.json else 2), file=output)
    return 0 if report['chip'] and not any('reason' in row for row in report['cases']) else 1


if __name__ == '__main__':
    sys.exit(main())
