"""Property checks on the whole step (run_plan).  They need no reference trajectory.

    python -m tests.support.mujoco_reference.props --device reference     (float64; add --dtype float32 for the other)
    python -m tests.support.mujoco_reference.props --device sim           (the kernels in the NKI simulator, float32)
    python -m tests.support.mujoco_reference.props --device reference --only energy,momentum --json

  energy        frictionless model, no contact (props/energy.xml of the shipped models, RK4): total energy drift
                over the run stays inside the bound measured on MuJoCo itself (tolerances.json, section "props")
  momentum      free-floating bodies, no gravity (props/momentum.xml): linear and angular momentum

  --integrator euler|rk4|implicit|implicitfast   run energy / momentum with this integrator instead of the model's
                own (both models say RK4).  The bound is then not read from tolerances.json: it is measured on the
                spot, the same way (MuJoCo itself with that integrator, float64 and float32 state, seeds 0-2,
                the same number of steps, times 8).  For an engine that does not have every integrator.
  determinism   same inputs twice -> bit-identical state
  unbatched     nenv = 4 in one batch equals four runs of nenv = 1
  permutation   shuffling the environments shuffles the outputs and changes nothing else
  split         128 environments equal 127 + 1
  nonan         a long run on humanoid stays finite

Exit code: 0 all pass, 1 something fails, 2 something needed is missing.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys

import numpy as np

from tests.support.mujoco_reference import mjref  # installs the guard

from tests.support.mujoco_reference import adapters
from tests.support.mujoco_reference import metrics
from tests.support.mujoco_reference import runner
from tests.support.mujoco_reference import segments as seglib
from tests.support.mujoco_reference.mjref import MissingPiece, mj

CHECKS = ("energy", "momentum", "determinism", "unbatched", "permutation", "split", "nonan")
LONG = {"reference": 1000, "sim": 100, "trn": 1000}
CHUNK = 50
SHORT_STEPS = 5
STATE = ("qpos", "qvel", "act", "time")


def clean_states(xml, n, seed):
    """Seeded states with no applied forces (conservation checks)."""
    mjm = mjref.load_model(xml)
    out = []
    for i in range(n):
        d = copy.copy(mjref.make_state(mjm, seed, i))
        d.qfrc_applied[:] = 0
        d.xfrc_applied[:] = 0
        if mjm.nu:
            d.ctrl[:] = 0
        out.append(runner.state_only(mjm, d))
    return mjm, out


def rollout(adapter, mjm, states, dtype, device, nstep, chunk=None, order=None):
    """Advance through run_plan in chunks; returns the list of get_data dicts after each chunk."""
    states = states if order is None else [states[i] for i in order]
    with mjref.loader_mode():
        m = adapter.put_model(mjm)
        d = adapter.put_data(mjm, states, m, np.dtype(dtype))
    outs, done = [], 0
    chunk = chunk or nstep
    while done < nstep:
        n = min(chunk, nstep - done)
        with mjref.blocked() as log:
            d = adapter.run_plan(m, d, device=device, nstep=n)
        if log:
            raise mjref.MujocoBlocked("MuJoCo was called while run_plan was running: " + ", ".join(sorted(set(log))))
        with mjref.loader_mode():
            outs.append(adapter.get_data(m, d))
        done += n
    return outs


def _state(got):
    return {k: np.asarray(got[k]) for k in STATE if got.get(k) is not None}


def _finite(got):
    return all(np.isfinite(v).all() for v in _state(got).values())


def invariants(mjm, qpos, qvel):
    """(energy, kinetic+|potential| scale, linear momentum, angular momentum) from MuJoCo for one state."""
    import mujoco

    d = mujoco.MjData(mjm)
    d.qpos[:] = np.asarray(qpos, dtype=np.float64)
    d.qvel[:] = np.asarray(qvel, dtype=np.float64)
    mj.mj_forward(mjm, d)
    mj.mj_subtreeVel(mjm, d)
    mass = float(mjm.body_subtreemass[0])
    return (float(d.energy[0] + d.energy[1]), float(abs(d.energy[0]) + abs(d.energy[1])),
            mass * np.array(d.subtree_linvel[0]), np.array(d.subtree_angmom[0]))


def drift(adapter, which, dtype, device, nstep, seed=0, nenv=4, integrator=None):
    """Largest relative drift of energy, or of momentum, over the run.  Returns (value, finite)."""
    xml = str(mjref.MODELS_DIR / json.loads((mjref.MODELS_DIR / "index.json").read_text())["props"][which.split("_")[0]])
    import mujoco

    mjm, states = clean_states(xml, nenv, seed)
    mjm = copy.copy(mjm)
    mjm.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
    if integrator:
        mjm.opt.integrator = int(getattr(mujoco.mjtIntegrator, "mjINT_" + integrator.upper()))
    start = [invariants(mjm, s.qpos, s.qvel) for s in states]
    worst = 0.0
    for got in rollout(adapter, mjm, states, dtype, device, nstep, chunk=CHUNK):
        if not _finite(got):
            return float("inf"), False
        for e in range(nenv):
            en, scale, lin, ang = invariants(mjm, got["qpos"][e], got["qvel"][e])
            e0, s0, lin0, ang0 = start[e]
            if which == "energy":
                worst = max(worst, abs(en - e0) / (s0 + 1e-12))
            elif which == "momentum_linear":
                worst = max(worst, float(np.linalg.norm(lin - lin0)) / (np.linalg.norm(lin0) + 1e-12))
            else:
                worst = max(worst, float(np.linalg.norm(ang - ang0)) / (np.linalg.norm(ang0) + 1e-12))
    return worst, True


def measure_bounds(nstep=None, integrator=None, whiches=("energy", "momentum_linear", "momentum_angular")):
    """The bounds of the conservation checks: the drift of MuJoCo itself (float64, and with float32 state),
    times the margin."""
    out = {}
    for which in whiches:
        out[which] = {"steps": nstep or LONG["reference"], "margin": 8.0}
        for dtype, mode in (("float64", "exact"), ("float32", "round")):
            vals = [drift(adapters.GoldenAdapter(mode), which, dtype, "reference", nstep or LONG["reference"], seed=s,
                          integrator=integrator)[0]
                    for s in (0, 1, 2)]
            out[which]["measured_" + dtype] = float(f"{max(vals):.2e}")
            out[which][dtype] = float(f"{max(8.0 * max(vals), 1e-9):.2e}")
    return out


def _agree(a, b, tols, dtype, nstep, label, bitwise=False):
    """Two state dicts must agree: bit for bit, or inside the step tolerance at this level."""
    level = "kernel" if np.dtype(dtype) == np.float32 else "float64"
    worst, detail = 0.0, ""
    for k in a:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        if x.shape != y.shape:
            return False, f"{label}: {k} shapes differ {x.shape} / {y.shape}"
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            return False, f"{label}: {k} has NaN or Inf"
        if bitwise:
            if not np.array_equal(x, y):
                i = np.unravel_index(int(np.argmax(x != y)), x.shape)
                return False, f"{label}: {k} at {tuple(int(v) for v in i)} is not bit-identical ({x[i]!r} / {y[i]!r})"
            continue
        floor, tol = tols.lookup("step", k, level, nstep)
        e = metrics.scaled(x, y, floor)
        if e.size and e.max() > worst:
            worst, detail = float(e.max()), f"{k} largest error {e.max():.3e} tolerance {tol:.3e}"
        if e.size and e.max() > tol:
            i = np.unravel_index(int(np.argmax(e)), e.shape)
            return False, f"{label}: {k} at {tuple(int(v) for v in i)} differs by {e[i]:.3e}, tolerance {tol:.3e}"
    return True, f"{label}: {'bit-identical' if bitwise else detail or 'agree'}"


def run_checks(adapter, device="reference", dtype="float64", only=CHECKS, tols=None, long_steps=None, seed=0,
               integrator=None):
    """Returns a list of (name, status, message); status is 'pass', 'fail' or 'missing'."""
    tols = tols or metrics.Tolerances.load()
    bounds = tols.data.get("props") or {}
    long_steps = long_steps or LONG.get(device, 1000)
    out = []

    def record(name, fn):
        try:
            ok, msg = fn()
            out.append((name, "pass" if ok else "fail", msg))
        except MissingPiece as e:
            out.append((name, "missing", str(e)))
        except mjref.MujocoBlocked as e:
            out.append((name, "fail", str(e)))
        except Exception as e:
            out.append((name, "fail", f"engine error: {type(e).__name__}: {e}"))

    def conservation(*whiches):
        def fn():
            msgs, ok = [], True
            for which in whiches:
                if integrator:      # not the model's own integrator: the bound is measured here, the same way
                    b = measure_bounds(long_steps, integrator, (which,))[which]
                else:
                    b = bounds.get(which)
                if not b or dtype not in b:
                    raise MissingPiece(f"The props section of tolerances.json has no bound for {which}/{dtype}.")
                n = min(long_steps, int(b["steps"]))
                val, finite = drift(adapter, which, dtype, device, n, seed=seed, integrator=integrator)
                if not finite:
                    return False, f"{which}: NaN or Inf within {n} steps"
                ok &= val <= b[dtype]
                msgs.append(f"{which} largest relative drift over {n} steps {val:.3e}, bound {b[dtype]:.3e}"
                            + (f" (integrator {integrator}, bound measured on the spot)" if integrator else ""))
            return ok, "; ".join(msgs)
        return fn

    xml = mjref.model_files("humanoid")[0]
    mjm = mjref.with_options(mjref.load_model(xml), seglib.OPERATING_POINTS["validation"])
    states = None

    def get_states(n):
        nonlocal states
        if states is None or len(states) < n:
            states = [runner.state_only(mjm, runner.base_state(xml, mjref.load_model(xml), seed, 5000 + i))
                      for i in range(n)]
        return states[:n]

    def final(st, order=None):
        return _state(rollout(adapter, mjm, st, dtype, device, SHORT_STEPS, order=order)[-1])

    def determinism():
        st = get_states(4)
        return _agree(final(st), final(st), tols.for_model("humanoid"), dtype, SHORT_STEPS,
                      "the same inputs run twice", bitwise=True)

    def unbatched():
        st = get_states(4)
        whole = final(st)
        parts = [final(st, order=[i]) for i in range(4)]
        merged = {k: np.concatenate([p[k] for p in parts], axis=0) for k in whole}
        return _agree(whole, merged, tols.for_model("humanoid"), dtype, SHORT_STEPS, "a batch of 4 against one at a time")

    def permutation():
        st = get_states(4)
        order = [2, 0, 3, 1]
        whole, perm = final(st), final(st, order=order)
        back = {k: v[np.argsort(order)] for k, v in perm.items()}
        return _agree(whole, back, tols.for_model("humanoid"), dtype, SHORT_STEPS, "environments reordered")

    def split():
        st = get_states(128)
        whole = final(st)
        a, b = final(st, order=list(range(127))), final(st, order=[127])
        merged = {k: np.concatenate([a[k], b[k]], axis=0) for k in whole}
        return _agree(whole, merged, tols.for_model("humanoid"), dtype, SHORT_STEPS, "128 against 127+1")

    def nonan():
        st = get_states(4)
        for i, got in enumerate(rollout(adapter, mjm, st, dtype, device, long_steps, chunk=CHUNK)):
            if not _finite(got):
                return False, f"NaN or Inf before step {(i + 1) * CHUNK}"
        return True, f"humanoid: all {long_steps} steps finite"

    table = {"energy": conservation("energy"), "momentum": conservation("momentum_linear", "momentum_angular"), "determinism": determinism,
             "unbatched": unbatched, "permutation": permutation, "split": split, "nonan": nonan}
    for name in only:
        record(name, table[name])
    return out


def main(argv=None):
    """Command line: run the chosen checks on the engine and return the exit code."""
    p = argparse.ArgumentParser(prog="props.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", required=True, choices=("reference", "sim", "trn"))
    p.add_argument("--dtype", choices=("float64", "float32"))
    p.add_argument("--only", default=",".join(CHECKS))
    p.add_argument("--steps", type=int, help="number of steps of the long runs (default: reference 1000, sim 100)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--integrator", choices=("euler", "rk4", "implicit", "implicitfast"),
                   help="run energy / momentum with this integrator instead of the model's own (RK4); the bound "
                        "is measured on the spot")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    dtype = args.dtype or ("float64" if args.device == "reference" else "float32")
    try:
        only = [c for c in args.only.split(",") if c]
        bad = [c for c in only if c not in CHECKS]
        if bad:
            raise MissingPiece(f"There is no check called {', '.join(bad)}. Available: {', '.join(CHECKS)}")
        if args.device != "reference" and dtype != "float32":
            raise MissingPiece("Kernels are float32 only: --device sim / trn cannot be combined with --dtype float64.")
        tols = metrics.Tolerances.load()
        adapter = adapters.EngineAdapter()
        if args.device == "trn":
            adapters.need_chip()
    except MissingPiece as e:
        if args.json:
            print(json.dumps({"tool": "props", "exit": 2, "ok": False, "missing": str(e)}, ensure_ascii=False))
        else:
            print(f"missing (exit code 2): {e}")
        return 2
    res = run_checks(adapter, args.device, dtype, only, tols, args.steps, args.seed, integrator=args.integrator)
    code = 1 if any(s == "fail" for _, s, _ in res) else (2 if any(s == "missing" for _, s, _ in res) else 0)
    if args.json:
        print(json.dumps({"tool": "props", "device": args.device, "dtype": dtype, "exit": code, "ok": code == 0,
                          "checks": [{"name": n, "status": s, "msg": m} for n, s, m in res]}, ensure_ascii=False))
    else:
        for n, s, m in res:
            print(f"[{s}] {n:12s} {m}")
        print(f"props device={args.device} dtype={dtype}: exit code {code}")
    return code


if __name__ == "__main__":
    sys.exit(main())
