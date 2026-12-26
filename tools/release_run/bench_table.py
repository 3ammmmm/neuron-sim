"""Turn ``tools/bench`` JSON reports into one Markdown table per scene, plus an optional JSON copy.

Run from the repository root:

    python3 -B tools/release_run/bench_table.py --baseline results/cpu.json results/default.json \\
        results/fused.json --output results/table.md --json results/table.json
    python3 -B tools/release_run/bench_table.py fused-g2=results/fused-g2.json --output table.md

Each report argument is a path, or ``label=path``; the default label is the file stem. ``--baseline`` takes
a ``mujoco_cpu`` report of ``tools.bench.mujoco_baseline``; its row is labelled ``MuJoCo CPU`` and comes
first, and every other row gets the ratio of its best rate to the baseline's best rate.

Per scene, the rows are the configurations and the columns are the environment counts found in any report
of that scene. A cell is the recorded rate in environment steps per second, ``-`` when the report has no
such run and ``error`` when the run failed. After the counts come the best rate, the environment count of
the best rate, the ratio to the baseline, the largest position and velocity differences of the check
records with whether every state stayed finite, and the reasons a speed setting was dropped
(``route.settings_ignored``). Under the tables: the environment of each report and every error record.

A file that is missing or unreadable is listed under "Not available" and skipped. The exit status is 0
when at least one report or the baseline was read, and 2 when nothing was read. Standard library only.
"""

import argparse
import json
import math
from pathlib import Path

__all__ = ["BASELINE_LABEL", "build_parser", "collect", "label_of", "load_report", "main", "render"]

BASELINE_LABEL = "MuJoCo CPU"
# Report kinds the table understands, and the schema version it reads.
KINDS = ("neuron_sim", "mujoco_cpu")
SCHEMA = 1
# Keys of a report's environment copied into the table.
ENVIRONMENT_KEYS = ("utc", "host", "cpu_count", "load_average", "packages")
# Command-line arguments of a report that describe its configuration, with the value that means "default".
SETTING_DEFAULTS = (
    ("fused", False), ("substeps", 1), ("steps_per_call", 1), ("cores", None), ("envs_per_partition", 1),
    ("convergence_exit", False), ("balance_engines", False), ("dense_inertia", False),
    ("matrix_engine_hessian", False), ("threads", None), ("chunk_steps", None),
)


def load_report(path):
    """Read one ``tools/bench`` report and return it as a dict.

    Raises OSError when the file cannot be read and ValueError when it is not JSON, not an object, not of
    schema 1, or not of a known kind (``neuron_sim`` or ``mujoco_cpu``).
    """
    text = Path(path).read_text(encoding="utf-8")
    try:
        report = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"not valid JSON: {error}") from None
    if not isinstance(report, dict):
        raise ValueError("not a JSON object")
    if report.get("schema") != SCHEMA:
        raise ValueError(f"schema {report.get('schema')!r}, expected {SCHEMA}")
    if report.get("kind") not in KINDS:
        raise ValueError(f"kind {report.get('kind')!r}, expected one of {', '.join(KINDS)}")
    for key in ("runs", "checks"):
        if not isinstance(report.get(key, []), list):
            raise ValueError(f"{key!r} is not a list")
    return report


def label_of(text):
    """Split a report argument into ``(label, path)``.

    ``"fused=results/fused.json"`` gives ``("fused", "results/fused.json")``. Without a label, or when the
    text before the first ``=`` is empty or holds a path separator, the label is the file stem:
    ``"results/fused.json"`` gives ``("fused", "results/fused.json")``.
    """
    text = str(text)
    label, sep, path = text.partition("=")
    if sep and label.strip() and path and "/" not in label and "\\" not in label:
        return label.strip(), path
    return Path(text).stem, text


def _number(value):
    """``value`` as a float when it is a finite number (not a bool), else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _device(report):
    if report["kind"] == "mujoco_cpu":
        return "cpu"
    arguments = report.get("arguments") or {}
    if arguments.get("device"):
        return arguments["device"]
    for record in report.get("runs", []):
        if isinstance(record, dict) and record.get("device"):
            return record["device"]
    return None


def _settings(report):
    """The settings of a report's command line that differ from the default, as short text."""
    arguments = report.get("arguments") or {}
    parts = []
    for key, default in SETTING_DEFAULTS:
        if key not in arguments or arguments[key] == default:
            continue
        value = arguments[key]
        parts.append(key if value is True else f"{key}={value}")
    return ", ".join(parts)


def _ignored(record):
    """The ``route.settings_ignored`` reasons of a run record, as a list of strings."""
    route = record.get("route")
    if not isinstance(route, dict):
        return []
    reasons = route.get("settings_ignored")
    if reasons is None:
        return []
    if isinstance(reasons, (list, tuple)):
        return [str(reason) for reason in reasons if reason is not None]
    if isinstance(reasons, dict):
        return [f"{key}: {value}" for key, value in reasons.items()]
    return [str(reasons)]


def _nenv(record):
    value = record.get("nenv")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _largest(records, key):
    """The largest ``key`` of the check records; None when a record holds no finite value for it."""
    values = [_number(record.get(key)) for record in records]
    if not values or any(value is None for value in values):
        return None
    return max(values)


def _check(records):
    """Summary of the successful check records of one scene, or None when there are none."""
    if not records:
        return None
    return {
        "steps": max((record.get("steps") or 0) for record in records),
        "qpos_max_abs_error": _largest(records, "qpos_max_abs_error"),
        "qvel_max_abs_error": _largest(records, "qvel_max_abs_error"),
        "finite": all(record.get("finite") is True for record in records),
    }


def _row(label, report, scene, columns):
    """The table row of one report for one scene."""
    runs = [r for r in report.get("runs", []) if isinstance(r, dict) and r.get("scene") == scene]
    checks = [r for r in report.get("checks", []) if isinstance(r, dict) and r.get("scene") == scene]
    rates = {str(nenv): None for nenv in columns}
    errors = []
    ignored = []
    for record in runs:
        nenv = _nenv(record)
        if "error" in record:
            errors.append({"kind": "run", "nenv": nenv, "error": str(record["error"])})
            continue
        for reason in _ignored(record):
            if reason not in ignored:
                ignored.append(reason)
        rate = _number(record.get("env_steps_per_s"))
        if nenv is None or rate is None:
            continue
        previous = rates.get(str(nenv))
        rates[str(nenv)] = rate if previous is None else max(previous, rate)
    for record in checks:
        if "error" in record:
            errors.append({"kind": "check", "nenv": _nenv(record), "error": str(record["error"])})
    measured = [(rate, int(nenv)) for nenv, rate in rates.items() if rate is not None]
    best, best_nenv = max(measured, key=lambda item: (item[0], -item[1])) if measured else (None, None)
    return {
        "label": label,
        "rates": rates,
        "best": best,
        "best_nenv": best_nenv,
        "vs_baseline": None,
        "check": _check([record for record in checks if "error" not in record]),
        "ignored": ignored,
        "errors": errors,
    }


def _scenes(report):
    names = []
    for key in ("runs", "checks"):
        for record in report.get(key, []):
            if isinstance(record, dict) and isinstance(record.get("scene"), str) and record["scene"] not in names:
                names.append(record["scene"])
    return names


def _unique(label, taken):
    if label not in taken:
        return label
    index = 2
    while f"{label} ({index})" in taken:
        index += 1
    return f"{label} ({index})"


def collect(reports, baseline=None):
    """Read the reports and return the table as a dict (the JSON written by ``--json``).

    ``reports`` is a sequence of report arguments (``path`` or ``label=path``); ``baseline`` is the path of a
    ``mujoco_cpu`` report, or None. A file that cannot be read goes into ``missing`` with the reason. Two
    reports with the same label get `` (2)``, `` (3)`` ... appended.

    Keys: ``schema`` (1), ``kind`` (``bench_table``), ``baseline`` (its label, or None), ``configs`` (label,
    path, kind, device, settings, baseline flag, in row order), ``scenes`` (per scene: ``nenv``, the sorted
    environment counts, and ``rows``, each with ``label``, ``rates`` keyed by the count as text, ``best``,
    ``best_nenv``, ``vs_baseline``, ``check``, ``ignored`` and ``errors``), ``environments`` (per label) and
    ``missing`` (label, path, reason).
    """
    loaded = []
    missing = []
    baseline_label = None
    if baseline is not None:
        try:
            report = load_report(baseline)
            if report["kind"] != "mujoco_cpu":
                raise ValueError(f"the baseline must be a mujoco_cpu report, not {report['kind']}")
        except (OSError, ValueError) as error:
            missing.append({"label": BASELINE_LABEL, "path": str(baseline), "reason": _reason(error)})
        else:
            baseline_label = BASELINE_LABEL
            loaded.append((BASELINE_LABEL, str(baseline), report, True))
    taken = {label for label, *_ in loaded}
    for argument in reports:
        label, path = label_of(argument)
        label = _unique(label, taken | {item["label"] for item in missing})
        try:
            report = load_report(path)
        except (OSError, ValueError) as error:
            missing.append({"label": label, "path": path, "reason": _reason(error)})
            continue
        taken.add(label)
        loaded.append((label, path, report, False))

    scene_names = []
    for _, _, report, _ in loaded:
        for name in _scenes(report):
            if name not in scene_names:
                scene_names.append(name)

    scenes = {}
    for name in scene_names:
        columns = set()
        for _, _, report, _ in loaded:
            for record in report.get("runs", []):
                if isinstance(record, dict) and record.get("scene") == name and _nenv(record) is not None:
                    columns.add(_nenv(record))
        columns = sorted(columns)
        rows = [_row(label, report, name, columns) for label, _, report, _ in loaded if name in _scenes(report)]
        base = next((row["best"] for row in rows if row["label"] == baseline_label), None)
        if baseline_label is not None and base is not None and base > 0:
            for row in rows:
                if row["best"] is not None:
                    row["vs_baseline"] = row["best"] / base
        scenes[name] = {"nenv": columns, "rows": rows}

    configs = [{"label": label, "path": path, "kind": report["kind"], "device": _device(report),
                "settings": _settings(report), "baseline": is_baseline}
               for label, path, report, is_baseline in loaded]
    environments = {}
    for label, _, report, _ in loaded:
        environment = report.get("environment") or {}
        environments[label] = {key: environment.get(key) for key in ENVIRONMENT_KEYS}
    return {"schema": 1, "kind": "bench_table", "baseline": baseline_label, "configs": configs, "scenes": scenes,
            "environments": environments, "missing": missing}


def _reason(error):
    if isinstance(error, FileNotFoundError):
        return "file not found"
    if isinstance(error, OSError):
        return f"cannot read: {error.strerror or error}"
    return str(error)


def _cell(text):
    """Text safe inside a Markdown table cell."""
    return str(text).replace("|", "\\|").replace("\n", " ")


def _rate(value):
    if value is None:
        return "-"
    return f"{value:,.0f}" if value >= 10 else f"{value:.2f}"


def _error_value(value):
    return "n/a" if value is None else f"{value:.3g}"


def _table(scene, has_baseline):
    columns = scene["nenv"]
    header = ["Configuration", *(str(nenv) for nenv in columns), "best", "nenv of best"]
    if has_baseline:
        header.append(f"vs {BASELINE_LABEL}")
    header += ["qpos max error", "qvel max error", "finite", "settings ignored"]
    align = ["---"] + ["---:"] * (len(header) - 3) + ["---", "---"]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    for row in scene["rows"]:
        failed = {error["nenv"] for error in row["errors"] if error["kind"] == "run"}
        cells = [_cell(row["label"])]
        for nenv in columns:
            rate = row["rates"].get(str(nenv))
            cells.append("error" if rate is None and nenv in failed else _rate(rate))
        cells += [_rate(row["best"]), "-" if row["best_nenv"] is None else str(row["best_nenv"])]
        if has_baseline:
            cells.append("-" if row["vs_baseline"] is None else f"{row['vs_baseline']:.3g}x")
        check = row["check"]
        if check is None:
            cells += ["-", "-", "-"]
        else:
            cells += [_error_value(check["qpos_max_abs_error"]), _error_value(check["qvel_max_abs_error"]),
                      "yes" if check["finite"] else "no"]
        cells.append(_cell("; ".join(row["ignored"])) if row["ignored"] else "-")
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _environment_lines(label, environment):
    packages = environment.get("packages") or {}
    installed = ", ".join(f"{name} {version}" for name, version in packages.items() if version is not None)
    load = environment.get("load_average")
    load = "-" if not load else ", ".join(f"{value:.2f}" if _number(value) is not None else "-" for value in load)
    return [
        f"### {label}",
        "",
        f"- utc: {environment.get('utc') or '-'}",
        f"- host: {environment.get('host') or '-'}",
        f"- cpu_count: {environment.get('cpu_count') if environment.get('cpu_count') is not None else '-'}",
        f"- load_average: {load}",
        f"- packages: {installed or '-'}",
        "",
    ]


def render(table):
    """Return the Markdown text of a table made by :func:`collect`."""
    has_baseline = table.get("baseline") is not None
    lines = ["# Benchmark table", ""]
    lines.append("Rates are environment steps per second over the recorded window. `-`: no such run; "
                 "`error`: the run failed (see Errors).")
    if has_baseline:
        lines.append(f"The ratio column is the best rate of the row divided by the best rate of {BASELINE_LABEL}.")
    lines.append("")

    lines += ["## Configurations", ""]
    if table["configs"]:
        lines += ["| Configuration | Kind | Device | Settings | Report |", "|---|---|---|---|---|"]
        for config in table["configs"]:
            lines.append(f"| {_cell(config['label'])} | {config['kind']} | {config['device'] or '-'} | "
                         f"{_cell(config['settings'] or 'default')} | {_cell(config['path'])} |")
    else:
        lines.append("No report was read.")
    lines.append("")

    for name, scene in table["scenes"].items():
        lines += [f"## {name}", ""]
        lines += _table(scene, has_baseline)
        lines.append("")

    lines += ["## Environments", ""]
    if table["environments"]:
        for label, environment in table["environments"].items():
            lines += _environment_lines(label, environment)
    else:
        lines += ["None.", ""]

    lines += ["## Errors", ""]
    errors = [(row["label"], name, error) for name, scene in table["scenes"].items()
              for row in scene["rows"] for error in row["errors"]]
    if errors:
        for label, name, error in errors:
            where = "" if error["nenv"] is None else f" nenv {error['nenv']}"
            lines.append(f"- {label}, {name}{where}, {error['kind']}: {error['error']}")
    else:
        lines.append("None.")
    lines.append("")

    lines += ["## Not available", ""]
    if table["missing"]:
        for item in table["missing"]:
            lines.append(f"- {item['label']}: {item['path']} ({item['reason']})")
    else:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def build_parser():
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="python3 -B tools/release_run/bench_table.py",
        description="Make one Markdown table per scene from tools/bench JSON reports.")
    parser.add_argument("reports", nargs="*", metavar="REPORT",
                        help="a tools/bench JSON report, as PATH or LABEL=PATH (default label: the file stem)")
    parser.add_argument("--baseline", metavar="CPU.json", default=None,
                        help=f"a mujoco_cpu report; its row is labelled {BASELINE_LABEL} and comes first")
    parser.add_argument("--output", required=True, metavar="FILE.md", help="where to write the Markdown table")
    parser.add_argument("--json", metavar="FILE.json", default=None, help="also write the table as JSON")
    return parser


def main(argv=None):
    """Write the table; return 0 when anything was read, else 2."""
    args = build_parser().parse_args(argv)
    table = collect(args.reports, args.baseline)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(table), encoding="utf-8")
    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(table, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    read = len(table["configs"])
    print(f"bench table: {read} report(s) read, {len(table['missing'])} not available, "
          f"{len(table['scenes'])} scene(s); wrote {output}")
    return 0 if read else 2


if __name__ == "__main__":
    raise SystemExit(main())
