#!/usr/bin/env python3
"""Run reference and modified wannier90.x on the same inputs and compare results.
Usage: compare_w90.py REF_EXE NEW_EXE NP DIR:SEED [DIR:SEED ...]
DIR must hold SEED.{win,amn,mmn,eig,nnkp}; write_hr is added if missing."""
import os, re, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "w90viz"))
from w90viz import parsers as P, analysis as A

ref, new, npr = sys.argv[1], sys.argv[2], sys.argv[3]
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
kr = np.random.default_rng(0).random((300, 3))
print(f"{'case':28s} {'ref s':>7s} {'new s':>7s} {'speedup':>7s} {'dOmega':>8s} {'dcentre':>8s} {'dspread':>8s} {'dE meV':>8s}")
for spec in sys.argv[4:]:
    d, s = spec.split(":")
    out = {}
    for tag, exe in (("ref", ref), ("new", new)):
        w = Path(d) / f"cmpw_{tag}"
        shutil.rmtree(w, ignore_errors=True); w.mkdir()
        for ext in ("amn", "mmn", "eig", "nnkp"):
            os.symlink(Path(d).resolve() / f"{s}.{ext}", w / f"{s}.{ext}")
        txt = (Path(d) / f"{s}.win").read_text()
        txt = re.sub(r"(?im)^\s*(write_hr|wannier_plot|bands_plot|restart|timing_level)\b.*$", "", txt)
        (w / f"{s}.win").write_text(txt + "\nwrite_hr = true\ntiming_level = 1\n")
        t0 = time.perf_counter()
        subprocess.run(["mpirun", "--allow-run-as-root", "-np", npr, exe, s], cwd=w, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        dt = time.perf_counter() - t0
        wo = P.parse_wout(w / f"{s}.wout")
        out[tag] = (dt, wo, A.TB(P.parse_hr(w / f"{s}_hr.dat")).bands(kr))
    (t1, w1, e1), (t2, w2, e2) = out["ref"], out["new"]
    print(f"{Path(d).name + ':' + s:28s} {t1:7.2f} {t2:7.2f} {t1/t2:7.2f} "
          f"{abs(w1.final_omega['Omega_total'] - w2.final_omega['Omega_total']):8.1e} "
          f"{np.abs(w1.centres - w2.centres).max():8.1e} {np.abs(w1.spreads - w2.spreads).max():8.1e} "
          f"{np.abs(e1 - e2).max() * 1000:8.1e}")
