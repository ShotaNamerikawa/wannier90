#!/usr/bin/env python3
"""Stage-by-stage timing harness: pw.x scf -> nscf -> pw2wannier90 -> wannier90 (-pp, run) [-> postw90].
Usage: bench.py CASE_DIR SEED PREFIX --nk N --np P [--unk] [--tag T]
CASE_DIR holds SEED.scf SEED.nscf SEED.pw2wan SEED.win (tutorial style)."""
import argparse, json, os, re, shutil, subprocess, time
from pathlib import Path

QE = os.environ.get("QE_BIN", "/home/claude/qe/build/bin")
W90 = os.environ.get("W90_BIN", "/home/claude/wannier90/build")
PSEUDO = os.environ.get("PSEUDO", "/home/claude/wannier90/pseudo")

def kgrid(n):
    return [(i/n, j/n, k/n) for i in range(n) for j in range(n) for k in range(n)]

def set_nscf(txt, n):
    pts = kgrid(n)
    w = 1.0/len(pts)
    block = "K_POINTS crystal\n%d\n" % len(pts) + "".join("%.10f %.10f %.10f %.6e\n" % (*p, w) for p in pts)
    txt = re.sub(r"K_POINTS.*", block, txt, flags=re.S | re.I)
    txt = re.sub(r"pseudo_dir\s*=\s*'[^']*'", "pseudo_dir='%s'" % PSEUDO, txt)
    return txt

def set_scf(txt):
    return re.sub(r"pseudo_dir\s*=\s*'[^']*'", "pseudo_dir='%s'" % PSEUDO, txt)

def set_win(txt, n, extra):
    pts = kgrid(n)
    txt = re.sub(r"(?im)^\s*mp_grid\s*[=:]?.*$", "mp_grid = %d %d %d" % (n, n, n), txt)
    blk = "begin kpoints\n" + "".join("%.10f %.10f %.10f\n" % p for p in pts) + "end kpoints"
    txt = re.sub(r"(?is)begin\s+kpoints.*?end\s+kpoints", blk, txt)
    return txt + "\n" + extra + "\n"

def run(cmd, stdin=None, log=None):
    t0 = time.perf_counter()
    with open(log, "w") as f:
        r = subprocess.run(cmd, stdin=open(stdin) if stdin else None, stdout=f, stderr=subprocess.STDOUT)
    dt = time.perf_counter() - t0
    if r.returncode != 0:
        raise SystemExit("FAILED %s (see %s)" % (cmd, log))
    return dt

def qe_clocks(log):
    """Parse QE 'name : x s CPU y s WALL (n calls)' lines."""
    out = {}
    for m in re.finditer(r"^\s*(\S+)\s*:\s*([\d.]+)s CPU\s+([\d.]+)s WALL\s*\(\s*(\d+) calls\)", open(log).read(), re.M):
        out[m.group(1)] = float(m.group(3))
    return out

def w90_timing(wout):
    txt = open(wout).read()
    out = {}
    for m in re.finditer(r"\|\s*([A-Za-z0-9_: \-]+?)\s*:\s*(\d+)\s+([\d.]+)\s*\|", txt):
        out[m.group(1).strip()] = float(m.group(3))
    m = re.search(r"Total Execution Time\s+([\d.]+)", txt)
    if m: out["total"] = float(m.group(1))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case"); ap.add_argument("seed"); ap.add_argument("--nk", type=int, required=True)
    ap.add_argument("--np", type=int, default=1); ap.add_argument("--unk", action="store_true")
    ap.add_argument("--win-extra", default=""); ap.add_argument("--tag", default="")
    ap.add_argument("--workroot", default="/home/claude/w90bench/runs")
    a = ap.parse_args()
    case = Path(a.case); s = a.seed
    name = "%s_k%d_np%d%s" % (case.name, a.nk, a.np, a.tag)
    wd = Path(a.workroot) / name
    shutil.rmtree(wd, ignore_errors=True); wd.mkdir(parents=True)
    (wd/f"{s}.scf").write_text(set_scf((case/f"{s}.scf").read_text()))
    (wd/f"{s}.nscf").write_text(set_nscf((case/f"{s}.nscf").read_text(), a.nk))
    p2w = (case/f"{s}.pw2wan").read_text()
    p2w = re.sub(r"(?i)write_unk\s*=\s*\.\w+\.", "write_unk = .%s." % ("true" if a.unk else "false"), p2w)
    (wd/f"{s}.pw2wan").write_text(p2w)
    (wd/f"{s}.win").write_text(set_win((case/f"{s}.win").read_text(), a.nk, a.win_extra.replace("\\n", "\n")))
    mpi = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(a.np)]
    os.chdir(wd)
    res = {"case": case.name, "nk": a.nk, "np": a.np, "unk": a.unk, "stages": {}}
    res["stages"]["scf"] = run(mpi + [f"{QE}/pw.x", "-nk", str(a.np)], f"{s}.scf", "scf.out")
    res["stages"]["nscf"] = run(mpi + [f"{QE}/pw.x", "-nk", str(a.np)], f"{s}.nscf", "nscf.out")
    res["stages"]["w90_pp"] = run([f"{W90}/wannier90.x", "-pp", s], None, "w90pp.log")
    res["stages"]["pw2wannier90"] = run(mpi + [os.environ.get("P2W", f"{QE}/pw2wannier90.x"), "-nk", str(a.np)], f"{s}.pw2wan", "pw2wan.out")
    res["stages"]["wannier90"] = run(mpi + [f"{W90}/wannier90.x", s], None, "w90.log")
    res["pw2wan_clocks"] = qe_clocks("pw2wan.out")
    res["nscf_clocks"] = {k: v for k, v in qe_clocks("nscf.out").items() if k in ("PWSCF", "electrons", "c_bands", "init_run")}
    res["w90_timing"] = w90_timing(f"{s}.wout")
    res["files_MB"] = {f.name: round(f.stat().st_size/1e6, 2) for f in wd.iterdir() if f.suffix in (".amn", ".mmn", ".eig", ".chk") or f.name.startswith("UNK")}
    res["files_MB"] = dict(sorted(res["files_MB"].items())[:8])
    json.dump(res, open("result.json", "w"), indent=1)
    print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
